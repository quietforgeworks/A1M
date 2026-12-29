"""R8.11: rolling free approach with an independent near-rim permit.
Virtual time, no devices. Assertions use the synthetic plant, not command logs.
"""
from dataclasses import replace
from collections import deque
from types import SimpleNamespace as NS
import threading
from unittest.mock import Mock
import pytest
import numpy as np
import test_rt123_flow as flow
from r1_control.usbc import insertion_guard as guard
from r1_control.usbc.seating import Contact
from r1_control.usbc.precision import exposed_free_window
from r1_control.usbc.tasks import Insert
from hardware import StopRequest


def sim_at_entry(mp,case='normal',height=5.1):
    pose=flow.entry_pose
    class Camera(flow.Camera):
        def expose(self,stamp,q,gap):
            super().expose(stamp,q,gap)
            if not self.sim.press_starts or self.latest is None:return
            if case=='normal':return
            t=self.sim.monotonic()-self.sim.press_starts[0][0]
            if t>.9:self.sim.cancel.set()
            if t<.08:return
            if case=='missing':self.latest.face=None;self.latest.seat=None
            if case=='stale':self.latest.wrist.age=.28
            if case=='covered' and self.latest.seat:
                self.latest.seat=replace(self.latest.seat,obstructed=True)
            if case=='hidden' and self.latest.seat:
                self.latest.seat=replace(self.latest.seat,hidden=True)
            if case=='offset' and self.latest.face and self.latest.face.edge is not None:
                self.latest.face.edge=self.latest.face.edge+[5.,0.]
            if case=='unpaired':self.sim.trace.pose_at=lambda ns:None
            if case=='loss_after_permit':
                gate=self.sim.job.cfg.get('_rolling_gate')
                if gate is not None and gate.allow_entry and not gate.crossed:
                    self.lost_after=True
                if getattr(self,'lost_after',False):
                    self.latest.seat=None
    mp.setattr(flow,"entry_pose",lambda cfg:pose(cfg,height,0.,0.))
    mp.setattr(flow,"Camera",Camera)
    sim=flow.SimClock(mp,case)
    sim.usb.frames=10
    return sim


@pytest.mark.parametrize("height",[3.85,4.2,4.85,5.1,5.85])
def test_continuous_path_still_checks_real_rim(monkeypatch,height):
    sim=sim_at_entry(monkeypatch,height=height)
    sim.run()
    records=sim.records
    phases=[r['event'] for r in records]
    assert 'locked_approach' not in phases
    assert phases.count('rolling_entry_start')==1
    assert phases.count('rolling_entry_verified')==1
    assert phases.index('rolling_entry_verified')<phases.index('seat_confirmed')
    assert len(sim.press_starts)==1 and sim.press_starts[0][1]==pytest.approx(height,abs=.1)
    assert phases.count('released')==phases.count('lifted')==1
    assert len(sim.grip_calls)==1 and abs(sim.grip_calls[0][2]+5.5)<.2
    verify=next(r for r in records if r['event']=='rolling_entry_verified')
    assert verify['gap']<=3.5 and min(verify['measured_gap'],verify['reference_gap'])>1.5
    assert '_rolling_gate' not in sim.job.cfg
    sim.assert_rev123()


@pytest.mark.parametrize('case',['missing','stale','covered','hidden','offset','unpaired'])
def test_lost_confirmation_cannot_reach_rim(monkeypatch,case):
    sim=sim_at_entry(monkeypatch,case)
    with pytest.raises((StopRequest,RuntimeError)):sim.run()
    events=[x['event'] for x in sim.records]
    assert 'rolling_entry_start' in events
    assert 'rolling_entry_verified' not in events
    assert not sim.grip_calls and not sim.job.opened
    assert min(x[2] for x in sim.trajectory)>1.48
    assert '_rolling_gate' not in sim.job.cfg
    assert sim.arm._cartesian_trajectory is None


def test_permit_can_be_revoked_in_final_clearance(monkeypatch):
    sim=sim_at_entry(monkeypatch,'loss_after_permit')
    with pytest.raises((StopRequest,RuntimeError)):sim.run()
    assert getattr(sim.usb,'lost_after',False)
    events=[x['event'] for x in sim.records]
    assert 'rolling_entry_verified' in events
    assert 'entry_guard_hold' in events or 'rolling_entry_recheck' in events
    assert min(x[2] for x in sim.trajectory)>1.48
    assert '_rolling_gate' not in sim.job.cfg
    sim.assert_held()


def references():
    return [(i*.01,np.full(7,min(i,14)*.0005),np.full(7,.05 if i<14 else 0.)) for i in range(31)]


@pytest.mark.parametrize("kind",["valid","sparse","stale","all_idle","still_moving","new_position","nonfinite","clock_jump"])
def test_stopped_reference_needs_consecutive_real_motor_commands(kind):
    refs=references()
    if kind=="sparse":refs=refs[::6]
    if kind=="stale":refs=refs[:-5]
    if kind=="all_idle":refs=[(t,q,v*0.) for t,q,v in refs]
    if kind=="still_moving":refs[-1][2][2]=.0002
    if kind=="new_position":refs[-1][1][3]+=.002
    if kind=="nonfinite":refs[-1][1][0]=np.nan
    if kind=="clock_jump":refs=refs[:21]+refs[26:]
    assert guard.reference_settled(refs,.0,.30)==(kind=="valid")


@pytest.mark.parametrize("mode",["settled","active","insufficient","near_contact","high","few_samples","expired"])
def test_only_free_measured_motion_may_exit_to_observation(monkeypatch,mode):
    q=np.zeros(7);t0=10.
    samples=deque((t0-i*.01,q,q) for i in range(10,0,-1))
    refs=deque((t+t0,x,v) for t,x,v in references())
    if mode=="active":
        for _,_,v in refs:v[0]=.01
    if mode=="few_samples":refs.clear()
    if mode=="expired":refs=deque(list(refs)[:12])
    trace=NS(samples=samples,lock=threading.Lock(),kin=NS(gravity_torque=lambda q:q*0.),
             error=None,references=refs)
    monitor=guard.StrokeMonitor(trace,[0.,0.,1.],{},t0)
    monitor.endpoint_check=lambda p,t,val:mode!="near_contact"
    monkeypatch.setattr(guard,"tool_projection",
        lambda q,n,cfg:(np.array([0.,0.,q[0]]),np.array([1.,0.,0.,0.,0.,0.,0.])))
    for i in range(31):
        a=q.copy();a[0]=-min(1.,i/4.)*(.5 if mode=="insufficient" else 1.)
        tau=q.copy();tau[0]=-.95 if mode=="high" else -.55
        samples.append((t0+i*.01,a,tau))
    if mode=="settled":
        monitor.check(t0+.30)
        assert monitor.endpoint_observed
    else:
        with pytest.raises(guard.Blocked,match='阻力|无进展'):monitor.check(t0+.30)


def exposed_shots():
    cam=object()
    class Tip:
        confidence=.86
        def __getitem__(self,i):return np.array([932.,516.])
    out=[NS(wrist=NS(ns=10**9-i*40_000_000),cam=cam,face=None,
            held=Tip(),sleeve=NS(shoulder_observed=True,confidence=.89,shoulder=[930.,489.]),
            seat=None) for i in (2,1,0)]
    return cam,out


@pytest.mark.parametrize('cause',["valid","stale","camera","obscured","brief","weak","seated"])
def test_free_reobservation_requires_physical_metal_exposure(cause):
    cam,shots=exposed_shots()
    if cause=="stale":shots[0].wrist.ns-=260_000_000
    if cause=="camera":shots[-1].cam=object()
    if cause=="obscured":shots[1].held=None
    if cause=="brief":shots=shots[:2]
    if cause=="weak":shots[1].sleeve.confidence=.3
    if cause=="seated":shots[1].seat=Contact(960_000_000,928.,471.,170.,0.,.52,.05,True,False)
    assert exposed_free_window(shots,cam,1_070_000_000)==(cause=="valid")


@pytest.mark.parametrize('flag',['engaged','contact_sent','hold_for_contact','baseline','contact_start','finishing','occupied'])
def test_no_normal_reacquisition_after_contact(flag):
    j=Insert.__new__(Insert)
    j.occupied=j.engaged=j.contact_sent=j.hold_for_contact=j.finishing=False
    j.baseline=j.contact_start=None
    setattr(j,flag,True)
    j.reacquire=Mock()
    assert not j.recover_free_view([])
    j.reacquire.assert_not_called()


@pytest.mark.parametrize('mode',['free','low_reference','low_measured','centered','moving','unpaired'])
def test_away_from_socket_only_reacquires_when_visibly_free(monkeypatch,mode):
    j=Insert.__new__(Insert)
    j.occupied=j.engaged=j.contact_sent=j.hold_for_contact=j.finishing=False
    j.baseline=j.contact_start=None
    j.misses=3
    cam,shots=exposed_shots()
    monkeypatch.setattr(flow.tasks,'time',NS(monotonic_ns=lambda:1_070_000_000))
    j.d=NS(cam=cam)
    j.target=NS(points=flow.MARKS,xyz=flow.SOCKET)
    j.cfg=dict(face_z_mm=flow.SOCKET[2])
    p=flow.SOCKET+np.array([0 if mode=='centered' else 35.,0.,4. if mode=='low_measured' else 7.])
    command=p.copy()
    if mode=='low_reference':command[2]-=3.
    j.pose=lambda:(np.zeros(7),p,np.eye(3))
    j.effort=NS(error=None)
    j.exposure_pose=lambda stamp:None if mode=='unpaired' else np.zeros(7)
    j.check_held=Mock()
    j.arm=NS(read=lambda:dict(motion_active=mode=='moving',joints=[dict(dq_rad_s=0.)]*7),
             commanded_tip=lambda:command)
    j.grip_ready=lambda:True
    j.tr=NS(prediction=1)
    j.reacquire=Mock()
    j.log=Mock()
    j.motion_frames=deque(shots)
    j.fit=j.progress=Mock()
    assert j.recover_free_view(shots)==(mode=='free')
    if mode=='free':
        j.reacquire.assert_called_once()
        assert j.target is None and not j.motion_frames and not j.pending_view
    else:
        j.reacquire.assert_not_called()
        assert j.target is not None
