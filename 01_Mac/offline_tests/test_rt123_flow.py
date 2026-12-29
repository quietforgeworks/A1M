"""Closed-loop, device-free acceptance of the USB-C job.

Uses the workbench's actual Insert.run, camera detectors, calibrated projection,
Cartesian planner, synchronous arm cycles, effort monitor and jaw receipts.
Only time, imagery, telemetry acquisition and the motor plant are synthetic.
The plant is an ideal position follower with scriptable obstruction. This is
a state/geometry/control-wiring test, not a prediction of hardware accuracy.
"""
from __future__ import annotations

from io import StringIO
import yaml
from types import SimpleNamespace as NS
import json
import math
import threading

import cv2 as cv
import numpy as np
import pytest

from r1_control import ai_supervisor, cartesian_pacing, operator_native
from r1_control.bus.base import BusSnapshot, MotorFeedback
from r1_control.config import load_config, repo_root
from r1_control.controller import ArmController, ControlMode
from r1_control.kinematics import ArmKinematics
from r1_control.usbc import cartesian, insertion_guard, tasks, torque
from r1_control.usbc.geometry_usb import (orientation, profile, project,
                                         tip_pose, tool_offset, grip_sample)
from r1_control.usbc.synthetic import render
from r1_control.usbc.tracking import Tracker
from hardware import StopRequest
from model import ik, fk
from transfer import OBS, CAM
from registration import project as scene_project


SHAPE = (1080, 1920, 3)
# A reachable pose near the 25-Dec workspace, rounded seed only.
SEED = np.array([5.80, 112.0, 11.87, 89.27, -94.66, 27.59, -66.09])
SOCKET = np.array([0., -318., 74.])
ROTATION = orientation(np.pi - .36763)
LONG, SHORT = ROTATION[:, 2], ROTATION[:, 1]
MARKS = np.stack([SOCKET + LONG * l + SHORT * w
                  for l in (-16.5, 16.5) for w in (-9.75, 9.75)])


def entry_pose(cfg, height=11., along=.85, across=-.6):
    tip = SOCKET + along * LONG + across * SHORT + [0., 0., height]
    q, err = ik(tip - ROTATION @ tool_offset(cfg), ROTATION, np.radians(SEED),
                bias=OBS, reg=.18, margin=2.65)
    assert err < 1.e-3
    return q


def wrist_image(q, gap, *, shoulder_x=926, marks=True, metal=None, shifted=False, face_shift=0.):
    """Draw actual visible marks, a white sleeve and shrinking exposed metal."""
    im = np.full(SHAPE, 168, np.uint8)
    if marks:
        uv = project(np.degrees(q), MARKS+[face_shift,0.,0.], SHAPE)
        if uv is not None:
            for u, v in uv:
                cv.circle(im, (int(round(u*16)), int(round(v*16))), 100,
                          (29, 29, 29), -1, cv.LINE_AA, shift=4)
    im[200:467, shoulder_x-66:shoulder_x+67] = 38
    # A 0.5 mm change projects to ~3.8 px at the upper sleeve and ~2.5 at the shoulder.
    shoulder_v = 475 if shifted else 472
    im[363 if shifted else 359:shoulder_v, shoulder_x-18:shoulder_x+19] = 230
    # The shoulder stays fixed in the camera frame. The last 5 pixels
    # represent the seam at the rim after the plug metal is occluded.
    length = (round(34 * np.clip((gap+5.5)/5.5, 0., 1.))
              if metal is None else metal)
    im[shoulder_v:shoulder_v+max(length,5),919:938] = 51
    return im


class SimBus:
    """Physical I/O is absent. Accepts the same seven commands + jaw as NativeBus."""
    def __init__(self, sim, cfg, q):
        self.sim = sim
        self.cfg = cfg
        self.q = q.copy()
        self.dq = np.zeros(7)
        self.mode = 0
        self.jaw_mode = 0
        self.jaw = cfg.gripper.closed_rad + .035 * (cfg.gripper.open_rad-cfg.gripper.closed_rad)
        self.stops = 0
        self.sent = []
        self.fault = False
        self.reaction = np.zeros(7)

    def constrained_pose(self,command):
        # Reproduce physical elastic deflection on the *feedback* side only.
        # Solve minimum joint spring energy subject to the complete tip pose
        # (translation along world X, orientation and other coordinates fixed).
        # A re-anchored command already includes that displacement; never add
        # the entire displacement to it a second time.
        v=command[:,0].copy()
        self.reaction.fill(0.)
        if self.sim.side_origin is None or self.sim.case=='plate_only' or self.sim.job.opened:
            return v
        z=self.sim.gap(v)
        shift=self.sim.slide(z)
        if not shift and not self.sim.side_peak:return v
        anchor=self.sim.side_origin
        want=anchor[:2]+[shift,0.]
        q=v.copy()
        root=np.sqrt(command[:,3])
        assert np.all(root>0)
        cfg=self.sim.plug
        for _ in range(3):
            p,R,J=fk(q+OBS,float(cfg['tip_mm']),True)
            offset=R[:,1]*cfg['tip_side_mm']+R[:,2]*cfg['tip_cross_mm']
            p=p+offset
            J[:3]+=np.cross(J[3:].T,offset).T
            residual=np.r_[want-p[:2],SOCKET[2]+z-p[2],np.zeros(3)]
            if np.linalg.norm(residual[:3])<1.e-5:break
            q+=np.linalg.pinv(J/root)@residual/root
        self.reaction=command[:,3]*(v-q)
        return q

    def feedback_clock_ns(self):
        return self.sim.monotonic_ns()

    def is_open(self):
        return True

    def stop_all(self):
        self.stops += 1
        self.mode = self.jaw_mode = 0

    def snapshot(self):
        stamp = self.feedback_clock_ns()
        t = self.sim.kin.gravity_torque(self.q)+self.reaction
        if self.sim.obstruction():
            _, j = torque.tool_projection(self.q, np.array([0., 0., 1.]), self.sim.plug)
            t = t - 1.05 * j / np.linalg.norm(j)
        if (self.sim.case=='reverse_load' and self.sim.side_peak>.44 and
                self.sim.trace.stage in ('advance','press','seat')):
            _,j=torque.tool_projection(self.q, np.array([0.,0.,1.]),self.sim.plug)
            t=t+1.05*j/np.linalg.norm(j)
        def motor(i, q, dq, effort, mode):
            return MotorFeedback(motor_id=i, q=float(q), dq=float(dq), tau=float(effort),
                                 mode=mode, temp_driver=28, temp_winding=26, voltage=48.,
                                 ready=True, stamp_ns=stamp, error_code=int(self.fault and i==1))
        joints = tuple(motor(i, self.q[i], self.dq[i], t[i], self.mode) for i in range(7))
        return BusSnapshot(arm=joints, gripper=motor(7, self.jaw, 0, -.25, self.jaw_mode),
                           all_arm_ready=True, gripper_ready=True)

    def step(self, cmds, gripper_cmd):
        if self.fault and self.stops:
            # A fault injected between two task polls can leave one or more
            # transport ticks. Only all-zero stop packets are legal thereafter.
            assert self.sim.arm.mode==ControlMode.FAULT
            assert len(cmds)==7 and not gripper_cmd.mode
            assert all((c.mode,c.q,c.dq,c.tau,c.kp,c.kd)==(0,0,0,0,0,0) for c in cmds)
            self.mode=self.jaw_mode=0
            return
        assert len(cmds)==7 and all(c.mode==1 and c.timeout for c in cmds)
        self.mode = 1
        self.jaw_mode = int(gripper_cmd.mode)
        command = np.array([[c.q, c.dq, c.tau, c.kp, c.kd] for c in cmds])
        assert np.isfinite(command).all()
        self.sent.append((self.sim.monotonic(), self.sim.trace.stage, command))
        last = self.q.copy()
        # A low-effort, short landing is distinct from a resistant contact.
        # The actuator actually stops, while feedback stamps continue and
        # the trajectory clock reaches its original endpoint.
        threshold={'partial':-2.2, 'outside':.8, 'together_partial':-2.2}.get(self.sim.case)
        limited=(threshold is not None and len(self.sim.press_starts)==1 and
                 self.sim.trace.stage in ('press','advance') and self.sim.gap()<=threshold)
        if not self.sim.obstruction() and not limited:
            self.q = self.constrained_pose(command)
        self.dq = (self.q-last)*self.cfg.rate_hz
        if self.jaw_mode and self.sim.case != 'jammed_jaw':
            self.jaw = gripper_cmd.q


class Camera(Tracker):
    def __init__(self, sim):
        super().__init__()
        self.sim = sim
        self.wrist = self.scene = None
        center = np.rint(scene_project(CAM, SOCKET[None])[0]).astype(int)
        self.global_rgb, _ = render((480,640), tuple(center), .55, -21., 0, 1., 'clear', 42)
        self.frames = 0
        self.points = 0
        self.order = []
        self.missing = 0

    def pair_now(self):
        return self.scene

    def wrist_now(self):
        return self.wrist

    def expose(self, stamp, q, gap):
        self.frames += 1
        hide = self.sim.case=='brief_loss' and gap < -5. and self.missing<8
        if hide:
            self.missing += 1
        if self.sim.case=='axial_slip' and gap<-.8:
            self.sim.plug['tip_mm']=self.sim.initial_extension+.50
        shifted=self.sim.plug['tip_mm']>self.sim.initial_extension+.25
        face_shift=self.sim.plate_shift(gap)
        if face_shift:
            center=np.rint(scene_project(CAM, (SOCKET+[face_shift,0.,0.])[None])[0]).astype(int)
            self.global_rgb,_=render((480,640),tuple(center),.55,-21.,0,1.,'clear',42)
        im = wrist_image(q, self.sim.gap(q), shifted=shifted, marks=self.frames>5 and not hide,face_shift=face_shift,
                         shoulder_x=931 if self.sim.case=='offset_sleeve' and gap<-3. else 926,
                         metal=34 if self.sim.case=='unconfirmed' else None)
        if self.sim.case=='missing_plug':
            im.fill(164)
        self.scene = NS(image=self.global_rgb, ns=stamp, seq=self.frames, age=.01, generation=1)
        self.wrist = NS(image=im, ns=stamp, seq=self.frames, age=.01)
        shot = super().step(self)
        self.order.append((stamp, bool(shot and shot.point is not None), bool(shot and shot.face is not None)))
        if shot and shot.point is not None:
            self.points += 1

    def next_after(self, cam, stamp):
        while self.wrist is None or self.wrist.ns<=stamp:
            self.sim.tick()
        return super().next_after(cam, stamp)


class SimClock:
    """Discrete host clock, 100 Hz motor observations and 25 Hz camera."""
    def __init__(self, monkeypatch, case):
        self.case = case
        self.side_amplitude={'together_1':1., 'together_2':-2., 'together_3':3., 'together_partial':3.,
                             'plate_only':2., 'tip_only':2., 'shared_load':-2.5, 'reverse_load':2.5}.get(case,0.)
        self.side_peak=0.
        self.side_origin=None
        self.shifts=[]
        self.ticks = 0
        self.cancel = threading.Event()
        self.cancel.wait = self.wait
        self.plug = profile()
        self.plug['tip_mm'], self.plug['tip_side_mm'] = grip_sample((927.5,505.), SHAPE,self.plug)
        self.initial_extension=self.plug['tip_mm']
        cfg = load_config(repo_root()/'config/profile.yaml').get_arm('arm3')
        assert cfg.rate_hz==100
        self.kin = ArmKinematics.from_config(cfg)
        self.bus = SimBus(self, cfg, entry_pose(self.plug))
        self.arm = ArmController(cfg, mock=True, bus_factory=lambda _: self.bus)
        self.trace = torque.EffortTrace(self.arm, 'never-opened.jsonl', lambda: None)
        self.trace.kin = self.kin
        self.usb = self.cam = Camera(self)
        self.op = operator_native.Operator(self.arm)
        self.op.planner = self.kin
        self.log = StringIO()
        self.phases = []
        self.grip_calls = []
        self.press_starts = []
        self.profile = yaml.safe_load((repo_root()/'config/best-params-rev488.yaml').read_text())['robots']['unitree_r1_7a']
        self.trajectory = []
        self.running = False
        self.last_stage = ''
        self.stage_t0 = self.monotonic()
        self.job = tasks.Insert(self, self.phase, 1., self.log)
        self.job.effort = self.trace
        # Use the real controller without connect(), a loop thread or any device.
        a = self.arm
        a._bus = a._snapshot_bus = self.bus
        a._snapshot = self.bus.snapshot()
        a._fk = a.kin.fk(self.bus.q)
        a._mode = ControlMode.IDLE
        a._gripper_detected = True
        a._gripper_q_cmd = a._gripper_q_goal = self.bus.jaw
        for module in (tasks, torque, insertion_guard, cartesian_pacing, cartesian):
            if hasattr(module,'time'):
                monkeypatch.setattr(module, 'time', self)
        # Keep the original receipt predicate, counter and timeout logic.
        def jaw_wait(read, predicate, **kwargs):
            return operator_native.settling_receipt(read,predicate,tick=self.monotonic,
                                                    sleep=self.sleep,**kwargs)
        monkeypatch.setattr(ai_supervisor,'settling_receipt',jaw_wait)
        a.set_mode(ControlMode.CARTESIAN)
        if case != 'inactive':
            a.set_gripper_opening(.035)
        if case == 'wide':
            a.set_gripper_opening(.45)
        if case == 'paused_jaw':
            a.set_gripper_speed(0.)
        self.sleep(.75)
        self.running = True
        open_target = a.set_gripper_opening
        def record_jaw(value, **kw):
            self.grip_calls.append((self.monotonic(), value, self.gap()))
            return open_target(value,**kw)
        monkeypatch.setattr(a,'set_gripper_opening',record_jaw)

    def monotonic(self):
        return self.monotonic_ns()/1.e9

    def monotonic_ns(self):
        return 100_000_000_000 + self.ticks*10_000_000

    def sleep(self, seconds):
        for _ in range(max(1, math.ceil(seconds*100))):
            self.tick()

    def wait(self, seconds):
        self.sleep(seconds)
        return self.cancel.is_set()

    def gap(self, q=None):
        if q is None:
            q=self.bus.q
        return float(tip_pose(np.degrees(q),self.plug)[0][2]-SOCKET[2])

    def slide(self,gap):
        if self.side_origin is None:return 0.
        # Engagement precedes the disturbance. No lateral slip before 1.20 mm.
        u=float(np.clip((-gap-1.2)/2.65,0.,1.))
        fraction=u*u*(3.-2.*u)
        if self.job.finishing:
            return self.side_amplitude*self.side_peak
        self.side_peak=max(self.side_peak,fraction)
        # Use the depth at the exposure timestamp, not the latest command.
        return self.side_amplitude*fraction

    def plate_shift(self,gap):
        return 0. if self.case=='tip_only' else self.slide(gap)

    def phase(self, code, title, detail, progress):
        self.phases.append((self.monotonic(), title))

    @property
    def records(self):
        return [json.loads(line) for line in self.log.getvalue().splitlines()]

    def observation(self):
        return [r for r in self.records if r['event'] in (
            'phase','blocked_insert','reacquire_after_resistance','axial_progress',
            'depth_evidence','seat_confirmed','released','lifted','alignment')][-14:]

    def obstruction(self):
        if self.case=='shared_load' and self.side_peak>.44 and self.trace.stage in ('advance','press','seat'):
            return True
        blocked = ((self.case=='obstruction' and len(self.press_starts)==1)
                   or self.case=='persistent')
        return (blocked and
                self.trace.stage in ('advance','press','seat') and
                .025 < self.monotonic()-self.stage_t0 < .23)

    def tick(self):
        self.ticks += 1
        if self.ticks > 3400:
            raise AssertionError(('synthetic time budget exceeded',self.observation()))
        stage = self.trace.stage
        if stage != self.last_stage:
            self.last_stage = stage
            self.stage_t0 = self.monotonic()
            if stage in ('advance','press','seat'):
                self.press_starts.append((self.monotonic(),self.gap()))
                if self.side_amplitude and self.side_origin is None:
                    self.side_origin=tip_pose(np.degrees(self.bus.q),self.plug)[0]
        if stage in ('advance','press','seat') and self.monotonic()-self.stage_t0 >= .08:
            if self.case=='pause':
                self.cancel.set()
            elif self.case=='fault':
                self.bus.fault=True
        if self.case in ('unconfirmed','offset_sleeve','plate_only','tip_only','shared_load','reverse_load') and self.press_starts:
            if self.monotonic()-self.press_starts[0][0] > 2.6:
                self.cancel.set()
        if self.case=='missing_plug' and self.usb.frames>12:
            self.cancel.set()
        if self.case=='pause_open' and stage=='release' and self.monotonic()-self.stage_t0>.03:
            self.cancel.set()
        if self.case=='pause_lift' and stage=='lift' and self.monotonic()-self.stage_t0>.16:
            self.cancel.set()
        if self.case=='lost_effort' and self.press_starts and self.monotonic()-self.press_starts[0][0]>.10:
            self.trace.error='missing load sensor'
        self.arm._step_once(.01,self.monotonic())
        snap = self.arm._snapshot
        q = np.array([j.q for j in snap.arm])
        tau = np.array([j.tau for j in snap.arm]+[snap.gripper.tau])
        self.trace.samples.append((self.monotonic(),q,tau))
        gap = self.gap(q)
        self.trajectory.append((self.monotonic(),stage,gap,snap.gripper.q))
        if self.side_origin is not None:
            tip=tip_pose(np.degrees(q),self.plug)[0]
            face_shift=self.plate_shift(gap)
            self.shifts.append((self.monotonic(),gap,float(tip[0]-self.side_origin[0]),
                                face_shift,float(np.linalg.norm(tip[:2]-SOCKET[:2]-[face_shift,0.]))))
        if self.running and self.ticks%4 == 0:
            stamp, measured, _ = self.trace.samples[-2]
            self.usb.expose(round(stamp*1.e9),measured,self.gap(measured))

    def run(self):
        self.job.run()

    def assert_rev123(self):
        assert self.arm.state_dict()['cartesian_backend']=='robotune_rev488'
        assert type(self.arm._rt.core).__module__=='r1_control._robotune_rt'
        commands=np.stack([a for t,stage,a in self.bus.sent if t>100.75])
        # Verify what reached the bus; configuration alone is insufficient.
        ctrl=self.profile['control']
        limits=self.profile['limits']
        for j,field in ((3,'kp'),(4,'kd')):
            np.testing.assert_allclose(commands[:,:,j],np.broadcast_to(ctrl[field],commands[:,:,j].shape),
                                       atol=1.e-10,rtol=0.)
        assert np.max(abs(commands[:,:,1]))>.001
        assert np.all(np.max(abs(commands[:,:,1]),axis=0)<=np.array(limits['joint_vel'])+1.e-8)
        assert np.all(np.max(abs(commands[:,:,2]),axis=0)<=np.array(ctrl['tau_ff_max'])+1.e-8)
        assert np.all(abs(commands[:,5,0])<.785)
        if self.case=='normal':
            assert np.max(abs(np.diff(commands[:,:,1],axis=0)*100.)/limits['joint_acc'])<=1.001
            assert np.max(abs(np.diff(commands[:,:,0],axis=0,n=3)*1e6)/limits['joint_jerk'])<=1.01

    def assert_completed(self):
        events = [r['event'] for r in self.records]
        self.assert_rev123()
        assert self.usb.points>0
        # A global detection must precede the first wrist detection.
        assert next(s for s,p,f in self.usb.order if p)<next(s for s,p,f in self.usb.order if f)
        moves=[x for x in self.records if x['event']=='dispatch']
        assert {x['kind'] for x in moves}=={'MoveJ','MoveL'}
        assert all(x['controller']=='robotune_rev488' for x in moves)
        assert any(x['kind']=='MoveL' and x['axial_reference'] for x in moves)
        travel=[x['axial_travel_mm'] for x in self.records if x['event']=='effort_summary'
                and x['status']=='measured']
        if self.case=='partial':
            # Effort rechecks can summarize the same initial stroke again.
            # The independent plant observations are disjoint by stage.
            stages=[a[1] for a in self.press_starts]+[self.grip_calls[0][2]]
            motion=-np.diff(stages)
            # The continuous stroke may begin above the old 2.5 mm stop.
            # Measure against the actual starting gap and check both depths.
            assert len(motion)==2 and min(motion)>2.8
            assert sum(motion)==pytest.approx(stages[0]+5.5,abs=.25)
            assert stages[1]==pytest.approx(-2.2,abs=.10)
            assert stages[2]==pytest.approx(-5.5,abs=.12)
            np.testing.assert_allclose([travel[0],travel[-1]],motion,atol=.05)
            assert any(x['event']=='engagement' and x['decision']=='captured' for x in self.records)
            assert sum(x['event']=='capture_finish' for x in self.records)==1
        elif self.case=='axial_slip':
            assert len(self.press_starts)==2
            # The remaining insertion target must account for the longer tip.
            finish=[r for r in self.records if r['event']=='capture_finish']
            assert len(finish)==1 and 2.8<finish[0]['remaining']<4.5
            assert abs(finish[0]['raw_goal'][2]-finish[0]['goal'][2]-.5)<.17
        elif self.case.startswith('together_'):
            assert travel and self.press_starts[0][1]-self.grip_calls[0][2]>7.7
        else:
            assert max(travel)>5.
        assert any(r['event']=='alignment' and np.hypot(r['along'],r['across'])>.45
                   for r in self.records)
        for e in ('seat_confirmed','released','lifted'):
            assert events.count(e)==1
        assert events.index('seat_confirmed')<events.index('released')<events.index('lifted')
        assert len(self.grip_calls)==1 and self.grip_calls[0][1]==pytest.approx(.4)
        assert -5.6 <= self.grip_calls[0][2] <= -4.85
        assert self.gap()-self.grip_calls[0][2]==pytest.approx(45.,abs=.35)
        assert self.job.opened and self.job.finishing
        assert self.phases[-1][1]=='插入完成'
        assert self.arm._cartesian_trajectory is None
        assert self.arm.state_dict()['gripper']['opening']==pytest.approx(.4,abs=.025)
        assert not self.bus.stops

    def assert_held(self):
        assert not self.grip_calls and not self.job.opened
        assert not any(r['event'] in ('released','lifted') for r in self.records)
        assert self.arm._cartesian_trajectory is None


def test_full_camera_to_release_and_lift(monkeypatch):
    sim=SimClock(monkeypatch,'normal')
    sim.run()
    sim.assert_completed()
    assert len(sim.press_starts)==1


def test_full_retry_on_measured_obstruction(monkeypatch):
    sim=SimClock(monkeypatch,'obstruction')
    sim.run()
    sim.assert_completed()
    events=[r['event'] for r in sim.records]
    assert events.count('blocked_insert')==1
    first=next(x for x in sim.records if x['event']=='effort_summary')
    assert first['peak_nm']>=.85 and abs(first['axial_travel_mm'])<.15
    assert sim.job.contact_retries==1
    assert events.count('reacquire_after_resistance')==1
    assert events.index('blocked_insert')<events.index('reacquire_after_resistance')<events.index('seat_confirmed')
    assert len(sim.press_starts)==2
    a,b=sim.press_starts
    assert max(z for t,stage,z,g in sim.trajectory if a[0]<t<b[0])>a[1]+5.


@pytest.mark.parametrize('case',['unconfirmed','offset_sleeve','pause'])
def test_never_release_on_missing_evidence_or_cancel(monkeypatch,case):
    sim=SimClock(monkeypatch,case)
    with pytest.raises(StopRequest):
        sim.run()
    sim.assert_held()
    assert len(sim.press_starts)==1
    if case=='unconfirmed':
        assert min(x[2] for x in sim.trajectory)<-4.85
    if case=='offset_sleeve':
        # A fresh sleeve shift must interrupt the stroke before full depth,
        # with neither blind withdrawal nor release while evidence conflicts.
        assert -4.85<min(x[2] for x in sim.trajectory)<=-3.
        assert any(r['event']=='grip_recheck' for r in sim.records)
        assert not any(stage=='withdraw' for t,stage,z,g in sim.trajectory)
        assert sim.gap()<-3.


def test_motor_fault_during_stroke(monkeypatch):
    sim=SimClock(monkeypatch,'fault')
    with pytest.raises(RuntimeError):
        sim.run()
    sim.assert_held()
    assert len(sim.press_starts)==1
    assert sim.bus.stops and sim.arm.mode==ControlMode.FAULT


def test_no_lift_without_jaw_acknowledgment(monkeypatch):
    sim=SimClock(monkeypatch,'jammed_jaw')
    with pytest.raises(operator_native.ArrivalTimeout):
        sim.run()
    assert len(sim.grip_calls)==1
    assert not sim.job.opened and min(x[2] for x in sim.trajectory)<-4.85
    assert not any(r['event'] in ('released','lifted') for r in sim.records)
    assert sim.gap()<-4.85
    # A failed receipt must not leave an open command that can restart later.
    g=sim.arm.state_dict()['gripper']
    assert g['goal_opening']==pytest.approx(g['opening'],abs=.001)
    sim.case='unstuck'
    sim.sleep(.3)
    assert sim.arm.state_dict()['gripper']['opening']==pytest.approx(g['opening'],abs=.001)


@pytest.mark.parametrize('case',['inactive','wide','paused_jaw'])
def test_unfit_gripper_prevents_any_arm_motion(monkeypatch,case):
    sim=SimClock(monkeypatch,case)
    with pytest.raises(RuntimeError,match='夹爪|线头'):
        sim.run()
    sim.assert_held()
    assert not sim.press_starts and not any(r['event']=='dispatch' for r in sim.records)
    assert abs(sim.gap()-11.)<.01


def test_no_tip_waits_without_moving(monkeypatch):
    sim=SimClock(monkeypatch,'missing_plug')
    with pytest.raises(StopRequest):
        sim.run()
    sim.assert_held()
    assert not sim.press_starts and not any(r['event']=='dispatch' for r in sim.records)
    assert abs(sim.gap()-11.)<.01
    assert sim.usb.frames>=12


def test_repeat_verified_recovery_until_operator_stops(monkeypatch):
    sim=SimClock(monkeypatch,'persistent')
    tick=sim.tick
    def cancel_after_four():
        tick()
        if len(sim.press_starts)>=4:sim.cancel.set()
    sim.tick=cancel_after_four
    with pytest.raises(StopRequest):
        sim.run()
    sim.assert_held()
    assert len(sim.press_starts)==4
    assert sim.job.contact_retries==3
    assert len([r for r in sim.records if r['event']=='reacquire_after_resistance'])==3


def test_short_occlusion_at_depth_never_strokes_twice(monkeypatch):
    sim=SimClock(monkeypatch,'brief_loss')
    sim.run()
    sim.assert_completed()
    assert sim.usb.missing==8
    assert len(sim.press_starts)==1


def test_effort_loss_is_not_a_retry(monkeypatch):
    sim=SimClock(monkeypatch,'lost_effort')
    with pytest.raises(RuntimeError,match='反馈'):
        sim.run()
    sim.assert_held()
    assert len(sim.press_starts)==1 and not sim.job.contact_retries


def test_pause_after_release_does_not_release_again(monkeypatch):
    sim=SimClock(monkeypatch,'pause_lift')
    with pytest.raises(StopRequest):
        sim.run()
    assert len(sim.grip_calls)==1 and sim.job.opened
    assert len(sim.press_starts)==1
    assert sim.gap()<30.
    assert sim.arm._cartesian_trajectory is None
    assert not any(r['event']=='lifted' for r in sim.records)


def test_pause_mid_open_freezes_jaw_without_lifting(monkeypatch):
    sim=SimClock(monkeypatch,'pause_open')
    with pytest.raises(RuntimeError, match='取消|暂停'):
        sim.run()
    assert len(sim.grip_calls)==1 and not sim.job.opened
    assert sim.gap()<-4.85
    g=sim.arm.state_dict()['gripper']
    assert .035 < g['opening'] < .375
    assert g['goal_opening']==pytest.approx(g['opening'],abs=.001)
    sim.sleep(.40)
    assert sim.arm.state_dict()['gripper']['opening']==pytest.approx(g['opening'],abs=.001)
    assert sim.gap()<-4.85 and not any(r['event']=='lifted' for r in sim.records)


def test_partial_low_resistance_resumes_once_in_same_axis(monkeypatch):
    sim=SimClock(monkeypatch,'partial')
    sim.run()
    sim.assert_completed()
    assert len(sim.press_starts)==2
    start,two=sim.press_starts
    assert -2.32<two[1]<-2.12
    assert not any(stage=='withdraw' for _,stage,_,_ in sim.trajectory)
    remaining=[r for r in sim.records if r['event']=='dispatch' and
               start[0]<r['time']<sim.grip_calls[0][0]]
    assert len(remaining)==1 and remaining[0]['axial_reference']
    assert abs(remaining[0]['tip_goal'][2]-(SOCKET[2]-5.5))<.12


def test_unengaged_low_load_withdraws_and_reacquires_instead_of_pushing(monkeypatch):
    sim=SimClock(monkeypatch,'outside')
    sim.run()
    sim.assert_completed()
    assert len(sim.press_starts)==2
    start,second=sim.press_starts
    path=[gap for t,s,gap,_ in sim.trajectory if start[0]<=t<second[0]]
    assert .7<=min(path)<=.85
    assert max(path)>6.
    assert any(r['event']=='reacquire_after_resistance' for r in sim.records)


def test_half_mm_axial_shift_rechecks_and_compensates_only_once(monkeypatch):
    sim=SimClock(monkeypatch,'axial_slip')
    sim.run()
    sim.assert_completed()
    records=sim.records
    assert any(r['event']=='grip_recheck' for r in records)
    assert any(r['event']=='grip_tracking' and r['status']=='shift' and
               abs(r['axial_mm']-.5)<.12 for r in records)
    assert not any(stage=='withdraw' for _,stage,_,_ in sim.trajectory)
    assert abs(sim.grip_calls[0][2]+5.5)<.18


@pytest.mark.parametrize('case',['together_1','together_2','together_3','together_partial'])
def test_common_motion_preserves_relative_alignment(monkeypatch,case):
    sim=SimClock(monkeypatch,case)
    sim.run()
    sim.assert_completed()
    assert not any(s=='withdraw' for _,s,_,_ in sim.trajectory)
    before_grip=[r for r in sim.shifts if r[0]<sim.grip_calls[0][0]]
    assert abs(before_grip[-1][2]-sim.side_amplitude)<.05
    assert abs(before_grip[-1][3]-sim.side_amplitude)<.05
    assert max(x[-1] for x in before_grip)<.20
    assert min(x[1] for x in before_grip)>-5.7
    assert any(r['event']=='matched_motion' for r in sim.records)
    assert sum(r['event']=='settled_common_hold' for r in sim.records)==1
    if case=='together_partial':
        assert len(sim.press_starts)==2
        assert sum(r['event']=='capture_finish' for r in sim.records)==1
        assert -2.35<sim.press_starts[-1][1]<-2.1
    else:
        assert len(sim.press_starts)==1
    # When the external elastic constraint is removed after opening,
    # the host must not rebound laterally toward the old socket centre.
    contact_zone=[r for r in sim.shifts if r[0]>=sim.grip_calls[0][0] and r[1]<0.]
    assert contact_zone and max(x[-1] for x in contact_zone)<.24


@pytest.mark.parametrize('case',['plate_only','tip_only'])
def test_unpaired_motion_never_licenses_completion(monkeypatch,case):
    sim=SimClock(monkeypatch,case)
    with pytest.raises((StopRequest,RuntimeError)):
        sim.run()
    sim.assert_held()
    assert max(r[-1] for r in sim.shifts)>.30
    assert min(r[1] for r in sim.shifts)>-4.85
    assert len(sim.press_starts)==1
    assert not any(s=='withdraw' for _,s,_,_ in sim.trajectory)


def test_common_motion_never_bypasses_high_resistance(monkeypatch):
    sim=SimClock(monkeypatch,'shared_load')
    with pytest.raises((StopRequest,RuntimeError)):
        sim.run()
    sim.assert_held()
    assert len(sim.press_starts)==1
    assert max(abs(row[3]) for row in sim.shifts)>1.
    assert min(r[1] for r in sim.shifts)>-4.85
    assert any(r['event']=='blocked_insert' and '阻力' in r.get('reason','') for r in sim.records)
    assert not any(s=='withdraw' for _,s,_,_ in sim.trajectory)


def test_common_motion_never_bypasses_sustained_reverse_load(monkeypatch):
    sim=SimClock(monkeypatch,'reverse_load')
    with pytest.raises((StopRequest,RuntimeError)):
        sim.run()
    sim.assert_held()
    assert len(sim.press_starts)==1
    assert max(abs(row[3]) for row in sim.shifts)>1.
    assert min(r[1] for r in sim.shifts)>-4.85
    assert any(r['event']=='blocked_insert' and
               any(k in r.get('reason','') for k in ('反向','反力','拉力')) for r in sim.records)
    assert not any(s=='withdraw' for _,s,_,_ in sim.trajectory)
