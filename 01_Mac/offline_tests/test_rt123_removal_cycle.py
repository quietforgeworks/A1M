"""Independent closed-loop removal using synthetic images and an in-memory bus.

Drives the workbench's methods, never opens a device or writes a motor. Only
the plant, optical scene, and clocks are replaced. No decisions are mocked.
"""
from __future__ import annotations
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace as NS
import sys
import cv2 as cv
import numpy as np
import pytest
import test_rt123_flow as flow
from test_rt123_flow import SHAPE, SOCKET, SHORT, LONG, MARKS
from r1_control.usbc import tasks, torque
from r1_control.usbc.tracking import Tracker
from r1_control.usbc.geometry_usb import camera, project, profile, tip_pose
from r1_control.usbc.occupied import plugged_face
from r1_control.usbc.grip_pose import observe_grip
from r1_control.controller import ControlMode
from hardware import StopRequest
from transfer import CAM

BASE=Path(__file__).resolve().parents[2]/"验证"
sys.path[:0]=[str(BASE/'拔出'),str(BASE/'夹持'),str(BASE/'视觉')]
from post_trials import draw_post
from render_grip import withdrawal_frame
from render_calibrated import Setup,render as charger
cv.setNumThreads(1)

OBJECT=np.stack((SHORT,LONG,[0.,0.,1.]),axis=1)
TIP=SOCKET-np.array([0.,0.,5.5])
OPEN=.4
CLOSED=.035


def socket_image(q=None,*,seed=511,show_post=True,offset=np.zeros(3)):
    """Before grasp: project sleeve, cable and markers. No exposed metal."""
    world=SOCKET+offset
    if q is None:
        K=CAM.K
        obj=CAM.R
        center=CAM.R@world+CAM.t*1000.
        size=(480,640);model="scene_pinhole";view="scene"
    else:
        C,K=camera(np.degrees(q),SHAPE)
        obj=C[:3,:3].T
        center=obj@(world-C[:3,3])
        size=SHAPE[:2];model="wrist_polynomial";view="wrist"
    scene=Setup(view,'central','blank' if show_post else 'clear',0,1703,True,K,world,obj,
                center,obj@OBJECT,0.,0.,model,size,1.,1.1 if q is not None else .68,.87)
    im=charger(scene)
    if show_post:draw_post(im,scene.project,seed,blur=1.2 if q is not None else .6)
    return im


class CableBus(flow.SimBus):
    def __init__(self,sim,cfg,q):
        sim.plug=profile()
        sim.initial_extension=sim.plug['tip_mm']
        initial=55. if sim.case=="only_insert" else -5.5 if sim.preheld else 39.5
        q=flow.entry_pose(sim.plug,initial,0.,0.)
        super().__init__(sim,cfg,q)
        self.base=cfg.gripper.closed_rad
        self.span=cfg.gripper.open_rad-self.base
        self.held=sim.preheld
        self.jaw=self.base+self.span*(CLOSED if self.held else OPEN)
        self.clamp_at=None
        self.failed_contacts=[]
        self.clamp_pose=None
        self.force_samples=[]

    def snapshot(self):
        snap=super().snapshot()
        if self.sim.case=='stuck' and self.sim.trace.stage=='extract':
            _,j=torque.tool_projection(self.q,np.array([0.,0.,1.]),self.sim.plug)
            load=1.05*j/np.linalg.norm(j)
            snap=replace(snap,arm=tuple(replace(x,tau=x.tau+d) for x,d in zip(snap.arm,load)))
        # Match measured aperture and load, independent of controller state.
        t=-.55 if self.held else 0.
        return replace(snap,gripper=replace(snap.gripper,tau=t))

    def step(self,cmds,gripper_cmd):
        fixed=self.q.copy()
        super().step(cmds,gripper_cmd)
        if self.sim.case=='stuck' and self.sim.trace.stage=='extract':
            self.q=fixed
            self.dq=np.zeros(7)
        if not gripper_cmd.mode:return
        grip=(gripper_cmd.q-self.base)/self.span
        if grip>CLOSED+.002:
            self.held=False
        if grip<=CLOSED+.0001 and self.sim.grasp_enabled and not self.held:
            pos,r=tip_pose(np.degrees(self.q),profile())
            delta=r.T@(TIP-pos)
            # Contact is only possible around the real post. A close command
            # above, beside or below the sleeve does not conjure a grasp.
            if (self.sim.case!="empty_close" and abs(delta[0])<4.5
                and abs(delta[1])<2.5 and abs(delta[2])<3.5 and -r[2,0]>.99):
                self.held=True
                self.clamp_pose=self.q.copy()
                self.clamp_at=(self.sim.monotonic(),pos.copy(),delta.copy())
                for key,value in zip(("tip_mm","tip_side_mm","tip_cross_mm"),delta):
                    self.sim.plug[key]=profile()[key]+value
            elif not self.failed_contacts:
                self.failed_contacts.append((self.sim.monotonic(),pos.tolist(),delta.tolist()))
        if self.held:
            self.jaw=max(self.jaw,self.base+CLOSED*self.span)
            self.force_samples.append((self.sim.monotonic(),self.sim.arm._gripper_force_scale))


class CableCamera(flow.Camera):
    def __init__(self,sim):
        super().__init__(sim)
        self.plugged_rgb=socket_image()
        self.evidence=[]

    def expose(self,stamp,q,gap):
        self.frames+=1
        sim=self.sim
        held=sim.bus.held
        follows=sim.case=="follow" and held
        shift=np.array([0.,0.,max(0.,gap+5.5) if follows else 0.])
        actual_gap=gap-shift[2]
        if held:
            uv=project(np.degrees(q),MARKS+shift,SHAPE)
            # Render only shell, shoulder, visible metal and the projected
            # markers. The grey backing makes the real dark-dot detector work.
            dx=sim.plug["tip_mm"]-profile()["tip_mm"]
            dy=sim.plug["tip_side_mm"]-profile()["tip_side_mm"]
            optical_depth=-actual_gap
            # Negative control with the same final shadow as a valid seat,
            # but without any visible shortening during the actual advance.
            if sim.case=="false_seam" and sim.operation=="insert" and optical_depth<5.30:
                optical_depth=min(0.,optical_depth)
            im=withdrawal_frame(optical_depth,edge=uv,seed=sim.seed,frame=self.frames,
                dx=dx,dy=dy,out=np.full(SHAPE,168,np.uint8))
        else:
            im=socket_image(q,show_post=sim.case!="empty_port")
        global_im=self.plugged_rgb if (actual_gap<0. or not held) and sim.case!="empty_port" else self.global_rgb
        self.scene=NS(image=global_im,ns=stamp,seq=self.frames,age=.01,generation=1)
        self.wrist=NS(image=im,ns=stamp,seq=self.frames,age=.01,generation=1)
        shot=Tracker.step(self,self)
        if shot:
            self.evidence.append((stamp,actual_gap,held,bool(shot.point is not None),
                bool(shot.face is not None and getattr(shot.face,'plugged',False)),
                bool(shot.held is not None),bool(shot.sleeve is not None),
                None if shot.seat is None else shot.seat.visible_metal_px))
            if shot.point is not None:self.points+=1


class Extraction(flow.SimClock):
    def __init__(self,mp,case='preheld',seed=501):
        self.preheld=case in ('only_insert','preheld','follow','pull_pause','pull_fault','held_cycle','stuck')
        self.grasp_enabled=False
        self.seed=seed
        self.operation="remove"
        self.clicks=[]
        self.pause_requested=False
        self._initializing=True
        # Patch only simulation constructor dependencies, then restore them.
        old_bus,old_camera=flow.SimBus,flow.Camera
        try:
            flow.SimBus=CableBus;flow.Camera=CableCamera
            super().__init__(mp,case)
        finally:
            flow.SimBus=old_bus;flow.Camera=old_camera
        self.running=False
        self.arm.set_gripper_opening(0. if self.preheld else OPEN)
        self.sleep(.30)
        self.grip_calls.clear()
        self.grasp_enabled=True
        self.running=True
        self._initializing=False
        self.t0=self.monotonic()
        self.bus.sent.clear()
        self.trajectory.clear()
        if hasattr(tasks,"removal"):
            mp.setattr(tasks.removal,"time",self,raising=False)
        if 'r1_control.usbc.removal' in sys.modules:
            module=sys.modules['r1_control.usbc.removal']
            if hasattr(module,"time"):mp.setattr(module,"time",self)

    def tick(self):
        if not self._initializing and self.operation=="remove":
            if self.case=="pull_pause" and self.gap()>-4.9:
                self.pause_requested=True;self.cancel.set()
            if self.case=="pull_fault" and self.gap()>-4.9:
                self.bus.fault=True
            if self.case in ('follow','empty_close','empty_port') and self.monotonic()-self.t0>8.:
                self.pause_requested=True;self.cancel.set()
            if self.case=="empty_port" and self.monotonic()-self.t0>1.:
                self.pause_requested=True;self.cancel.set()
        if self.case in ("cycle_conflict","false_seam") and self.operation=="insert" and self.press_starts:
            if self.monotonic()-self.press_starts[-1][0]>5.5:
                self.pause_requested=True;self.cancel.set()
        super().tick()

    def click(self,operation):
        self.operation=operation
        self.clicks.append((operation,self.monotonic(),self.gap(),len(self.records)))
        self.trace=torque.EffortTrace(self.arm,'unused-removal.jsonl',lambda:None)
        self.trace.kin=self.kin
        action={"remove":"usbRemove","insert":"usbInsert"}[operation]
        self.job=tasks.JOBS[action](self,self.phase,1.,self.log,100)
        self.job.effort=self.trace
        self.job.run()

    def diagnostic(self):
        return dict(case=self.case,clicks=self.clicks,grips=self.grip_calls,
                    opening=self.arm.state_dict()['gripper']['opening'],steps=self.ticks,
                    gap=self.gap(),held=self.bus.held,miss=self.bus.failed_contacts,
                    clamp=str(self.bus.clamp_at),last_phases=self.phases[-12:],
                    frames=len(self.usb.evidence),posts=sum(x[4] for x in self.usb.evidence),
                    metal=sum(x[5] for x in self.usb.evidence),
                    last=self.usb.evidence[-1] if self.usb.evidence else None,
                    events=[(x['event'],x.get("reason","")) for x in self.records[-14:]])


def test_post_at_height_and_seated_hides_metal():
    from r1_control.usbc.seating import contact
    for h in (39.5,25.,5.,-5.5):
        q=flow.entry_pose(profile(),h,0.,0.)
        face=plugged_face(socket_image(q))
        assert face is not None and face.plugged and not face.slot
        assert np.linalg.norm(face.center-project(np.degrees(q),[SOCKET],SHAPE)[0])<.5
    q=flow.entry_pose(profile(),-5.5,0.,0.)
    dots=project(np.degrees(q),MARKS,SHAPE)
    im=withdrawal_frame(5.5,edge=dots,seed=501,frame=1,out=np.full(SHAPE,168,np.uint8))
    held,sleeve=observe_grip(im)
    seat=contact(im,dots[2:],1,sleeve=sleeve)
    assert held is None and sleeve and seat and seat.hidden and seat.visible_metal_px is None


def test_virtual_grip_matches_sensor_range(monkeypatch):
    sim=Extraction(monkeypatch)
    gripper=sim.arm.state_dict()['gripper']
    assert gripper['mode']==1 and gripper['active']
    assert gripper['opening']==pytest.approx(CLOSED,abs=.0001)
    assert gripper['goal_opening']==0. and gripper['tau_nm']==pytest.approx(-.55)
    assert sim.gap()==pytest.approx(-5.5,abs=.02)


def sequence(sim):
    return [r['event'] for r in sim.records]


def assert_pulled(sim):
    events=sequence(sim)
    for name in ('pull_start','pull_check','unplugged','wait_ready'):
        assert events.count(name)==1
    assert events.index('pull_start')<events.index('pull_check')<events.index('unplugged')<events.index('wait_ready')
    assert sim.bus.held and sim.arm._cartesian_trajectory is None
    assert all(name not in events for name in ('released','lifted','seat_confirmed'))
    assert abs(sim.gap()-55.)<.30
    g=sim.arm.state_dict()['gripper']
    assert g['goal_opening']==0. and g['opening']==pytest.approx(.035,abs=.0001)
    assert g['active'] and g['mode']==1 and g['tau_nm']==pytest.approx(-.55)
    assert g['force_scale']==1. and g['effective_force_scale']==1.
    assert all(value==1. for t,value in sim.bus.force_samples if t>sim.t0)
    start=events.index('pull_start')
    start_stamp=sim.records[start]['time']
    before=[x for x in sim.usb.evidence if x[0]*1.e-9<=start_stamp and x[2]]
    assert len(before)>=3 and all(not x[5] and x[6] and x[7] is None for x in before[-3:])
    assert all(x[5] for x in sim.usb.evidence[-3:])
    check=sim.records[events.index('pull_check')]
    assert check['face_rise']<=.8 and check['face_move_mm']<=2.5
    assert check['gap_mm']>=4. and check['relative_mm']>=6.
    assert check['span_drop']>1. and check['transverse_mm']<=.85
    assert any(x['event']=='dispatch' and x['kind']=='MoveL' and x['withdraw']
               and x['axial_reference'] for x in sim.records)
    sim.assert_rev123()
    height=sim.gap()
    count=len(sim.grip_calls)
    sim.sleep(.4)
    assert abs(sim.gap()-height)<.01 and sim.bus.held
    assert len(sim.grip_calls)==count and not sim.press_starts


def test_preheld_zero_metal_to_high_wait(monkeypatch):
    sim=Extraction(monkeypatch,'preheld')
    sim.click('remove')
    assert sim.grip_calls==[]
    assert_pulled(sim)


def test_from_released_height_regrasp_and_pull_then_wait_for_another_click(monkeypatch):
    sim=Extraction(monkeypatch,'cycle',501)
    sim.click('remove')
    events=sequence(sim)
    assert events.index('grasp_axis')<events.index('grip_confirmed')<events.index('pull_start')
    assert len(sim.grip_calls)==1 and sim.grip_calls[0][1]==0.
    assert abs(sim.grip_calls[0][2]+5.5)<.2
    assert min(x[2] for x in sim.trajectory)>-5.8
    assert sim.bus.clamp_at is not None
    assert_pulled(sim)


@pytest.mark.parametrize('seed',[501,502,507,508,513])
def test_remove_then_reinsert_only_after_second_click(monkeypatch,seed):
    sim=Extraction(monkeypatch,'cycle',seed)
    sim.click('remove')
    assert_pulled(sim)
    sim.click('insert')
    events=sequence(sim)
    assert events.index('wait_ready')<events.index('seat_confirmed')<events.index('released')<events.index('lifted')
    assert len(sim.press_starts)==1 and sim.press_starts[0][0]>sim.clicks[1][1]
    assert events.count('seat_confirmed')==events.count('released')==events.count('lifted')==1
    if seed!=502:assert events.count('projected_seat')==1
    assert [v for _,v,_ in sim.grip_calls]==[0.,.4]
    assert abs(sim.grip_calls[-1][2]+5.5)<.2
    assert sim.gap()-sim.grip_calls[-1][2]==pytest.approx(45.,abs=.3)
    assert not sim.bus.held and sim.arm._cartesian_trajectory is None
    assert sim.arm.state_dict()['gripper']['opening']==pytest.approx(.4,abs=.025)
    sim.assert_rev123()


@pytest.mark.parametrize('seed',[501,502,507,508,513])
def test_reinsert_visual_conflict_must_not_release(monkeypatch,seed):
    sim=Extraction(monkeypatch,'false_seam',seed)
    sim.click('remove')
    assert_pulled(sim)
    with pytest.raises(StopRequest):sim.click('insert')
    assert sim.pause_requested and sim.bus.held and len(sim.press_starts)==1
    assert sim.gap()<-4.85
    assert [v for _,v,_ in sim.grip_calls]==[0.]
    assert not set(sequence(sim))&{'released','lifted','seat_confirmed'}
    assert sim.arm._cartesian_trajectory is None
    contact=[r['contact'] for r in sim.records if r['event']=='near_vision' and r['contact']][-1]
    assert contact['hidden'] and 'release_rejected' in sequence(sim)


def test_failed_close_never_lifts(monkeypatch):
    from r1_control.usbc.removal import PullFault
    sim=Extraction(monkeypatch,'empty_close')
    with pytest.raises(PullFault,match='空夹|夹持负载'):sim.click('remove')
    assert not sim.bus.held and not sim.pause_requested
    assert [v for _,v,_ in sim.grip_calls]==[0.]
    assert not set(sequence(sim))&{'grip_confirmed','pull_start','unplugged','wait_ready'}
    assert sim.gap()<-5.25 and sim.arm._cartesian_trajectory is None


def test_empty_port_does_not_close_or_pull(monkeypatch):
    sim=Extraction(monkeypatch,'empty_port')
    with pytest.raises(StopRequest):sim.click('remove')
    assert sim.pause_requested and not sim.grip_calls
    assert not set(sequence(sim))&{'grasp_axis','grip_confirmed','pull_start','unplugged','wait_ready'}


def test_charger_follows_stops_without_unplugging(monkeypatch):
    from r1_control.usbc.removal import PullFault
    sim=Extraction(monkeypatch,'follow')
    with pytest.raises(PullFault,match='随动|偏移'):sim.click('remove')
    assert 'charger_following' in sequence(sim) and not sim.pause_requested
    assert not set(sequence(sim))&{'unplugged','wait_ready','released'}
    assert sim.bus.held and not sim.grip_calls and sim.arm._cartesian_trajectory is None
    assert -5.5<sim.gap()<-2.5


@pytest.mark.parametrize('case',['pull_pause','pull_fault','stuck'])
def test_pause_fault_and_resistance_stop_extraction(monkeypatch,case):
    sim=Extraction(monkeypatch,case)
    with pytest.raises(StopRequest if case=='pull_pause' else RuntimeError):sim.click('remove')
    assert 'pull_start' in sequence(sim)
    assert not set(sequence(sim))&{'unplugged','wait_ready','released'}
    assert not sim.grip_calls and sim.arm._cartesian_trajectory is None
    assert sim.gap()<-3.
    if case=='pull_fault':
        assert sim.bus.stops and sim.arm.mode==ControlMode.FAULT
    elif case=='pull_pause':
        assert sim.pause_requested and sim.bus.held
    else:
        assert any(r['event']=='pull_interrupted' and '阻力' in r['reason'] for r in sim.records)
