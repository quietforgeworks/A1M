import math
import json
from pathlib import Path
import time
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from r1_control.bus import MockBus
from r1_control.cartesian_trajectory import CartesianTrajectory
from r1_control.config import load_config
from r1_control.controller import ArmController, ControlMode, pace_cartesian_axes
from r1_control.cartesian_sweep import Recording, experiment_goals, segment
from r1_control.precision_tuning import proposal, analyze_run, stable_pair
from r1_control.cartesian_calibration import trial_fitted, live_parameters

def test_motor_fields_and_restore():
    cfg=load_config("config/profile.yaml").get_arm("arm3")
    q=np.array([35.,65.,22.,37.,2.,-2.,9.])
    arm=ArmController(cfg,mock=True)
    bus=MockBus(cfg,initial_q=np.radians(q))
    bus.open()
    previous=live_parameters()
    try:
        arm._bus=bus
        arm._mode=ControlMode.CARTESIAN
        arm._q_cmd=np.radians(q)
        pose=arm.kin.fk(arm._q_cmd)
        arm.set_cartesian_target(pose.position,pose.rpy)
        arm._step_once(.01,time.monotonic())
        r=segment(q,q,q+[.9,0,0,0,0,0,0],.025,True)
        assert arm.start_cartesian_trajectory(r)
        p=proposal(dict(dead_deg=.1,friction_nm=.2,samples=12),[.5]*6)
        with pytest.raises(InterruptedError),trial_fitted({'1':p}):
            for _ in range(12):arm._step_once(.01,time.monotonic())
            c=arm._alignment_commands[1]
            assert cfg.arm_kp[0]<c[0].kp<=cfg.arm_kp[0]*1.07
            assert cfg.arm_kd[0]<c[0].kd<=cfg.arm_kd[0]*1.09
            assert c[1].kp==cfg.arm_kp[1]
            raise InterruptedError
        assert live_parameters() is previous
        arm.cancel_cartesian_trajectory()
        arm._step_once(.01,time.monotonic())
        assert arm._alignment_commands[1][0].kp==cfg.arm_kp[0]
    finally:bus.close()

@pytest.mark.parametrize('k',[0,1,2,3])
def test_paired_measurement(k):
    center=np.zeros(7)
    def plan(phase):
        return np.array(experiment_goals(center,0,2.1 if k<2 else .36,(-1)**k,phase+str(k)))
    path=plan('old')
    assert len(path)==(4 if k<2 else 3)
    for phase in ('new','final'):np.testing.assert_array_equal(path,plan(phase))
    x=center
    samples=[]
    for y in path:
        samples.extend(np.linspace(x,y,101))
        samples.extend([y]*90)
        x=y
    cmd=np.radians(samples)
    t=np.arange(len(cmd))*.01
    q=cmd*.98
    z=np.zeros_like(q)
    r=Recording((t,q,z,cmd,0,'old'))
    r.telemetry=(np.gradient(q,t,axis=0),z,z+60,z+1.5)
    m=analyze_run(r)
    # The .36 degree reversal spans .72 degrees and qualifies as a step.
    assert m['objective']=='tracking'
    assert len(m['robotune']['steps'])==(3 if k<2 else 1)
    assert m['robotune']['rest_vel_noise_mrad_s']==0
    assert stable_pair(m,m)
    assert not stable_pair(m,dict(m,move_s=m['move_s']*2))
    json.dumps(m,allow_nan=False)
    r.telemetry[1][-1,0]=np.nan
    assert analyze_run(r) is None

def test_reject_failing_final_combination(monkeypatch):
    from contextlib import nullcontext
    from threading import Event,RLock
    from unittest.mock import Mock
    from r1_control import cartesian_calibration as cal,precision_tuning as tune
    from r1_control.cartesian_sweep import Sweep
    origin=np.radians([35.,65.,22.,37.,2.,-24.,9.])
    arm=SimpleNamespace(_lock=RLock(),_q_cmd=origin,config=SimpleNamespace(cartesian_alignment_friction=True))
    d=SimpleNamespace(arm=arm,op=Mock(),cancel=Event(),stop=Event(),confirm_still=Mock())
    sweep=Sweep(d,Mock())
    sweep.read=lambda:dict(joints=[dict(q_rad=x) for x in origin])
    sweep.allowed=lambda axis,q,cfg:.9 if axis<2 else None
    sweep.io.lease=nullcontext
    # These tests stub the per-axis motion. Supply paired endpoint metrics.
    sweep.path_bench=lambda phase,plans,tool:sweep.paths.update({
        phase:{name:dict(length_mm=20.,duration_s=10.,rms_mm=.2,p95_mm=.3,
                         max_mm=.4,end_mm=.1,angle_rms_deg=.02,effort_nm=1.)
               for name in plans}})

    p=proposal(dict(dead_deg=.1,friction_nm=.2,samples=12),[.5]*6)
    monkeypatch.setattr(cal,'fit_samples',lambda s:{'1':p,'2':p})
    save=Mock()
    monkeypatch.setattr(cal,'apply_fitted',save)
    monkeypatch.setattr(tune,'choose',lambda *args:p)
    monkeypatch.setattr(tune,'measure',lambda r,t:dict(axis=r[4],group=r[5]))
    monkeypatch.setattr(tune,'passed',lambda a,b:b[0]['axis']==0 and b[0]['group'].startswith('new'))
    sweep.cycle=lambda i,a,v,s,g,*args:(np.arange(1),None,None,None,i,g)
    before=live_parameters()
    assert not sweep.run()['applied']
    assert live_parameters() is before
    save.assert_not_called()
    assert '全部回滚' in sweep.report['1']['result']
    assert not sweep.report['1']['final']


def test_tool_paths_close_and_regression_blocks_commit():
    from r1_control.cartesian_validation import plans, passes
    from r1_control.usbc.geometry_usb import profile
    q=np.array([35.,65.,22.,37.,2.,-24.,9.])
    paths=plans(q,q,profile())
    assert set(paths)=={'直线往返','平面八字'}
    for segments in paths.values():
        np.testing.assert_array_equal(segments[0][0],q)
        np.testing.assert_array_equal(segments[-1][-1],q)
        assert all(np.array_equal(a[-1],b[0]) for a,b in zip(segments,segments[1:]))
    assert not np.allclose(paths['直线往返'][0],paths['平面八字'][0])
    m=dict(length_mm=20.,duration_s=10.,rms_mm=.2,p95_mm=.3,
           max_mm=.4,end_mm=.1,angle_rms_deg=.02,effort_nm=1.)
    before={name:m for name in paths}
    assert passes(before,before)
    assert not passes(before,{**before,'平面八字':dict(m,rms_mm=.4)})
