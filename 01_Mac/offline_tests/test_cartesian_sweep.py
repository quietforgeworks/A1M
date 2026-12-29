"""Trajectory, lifecycle and held-out score tests. No robot connection."""
from types import SimpleNamespace as NS
from unittest.mock import Mock,patch
import numpy as np
import pytest
from r1_control import desktop_bridge as bridge
from r1_control.cartesian_sweep import targets,segment,improves,run_active,Sweep,AXES,SPEEDS
from r1_control.usbc.geometry_usb import profile

def test_schedule_only_one_axis_and_exact_return():
    p=np.array([35.,65.,22.,37.,2.,-24.,9.])
    for i in AXES:
        for sign in [1,-1]:
            origin=p
            for target in targets(p,i,.9,sign):
                path=segment(origin,origin,target,.025,False)
                pts=np.stack([path.position(t) for t in np.linspace(0.,path.duration,201)])
                assert np.max(abs(np.diff(pts,axis=0)))*200/path.duration<=.025001
                assert np.max(abs(np.delete(np.degrees(pts)-p,i,axis=1)))<1.e-6
                np.testing.assert_allclose(np.degrees(path.goal),target)
                assert not path.free_alignment
                origin=target
            np.testing.assert_allclose(origin,p)
    assert segment(p,p,next(targets(p,0,.9,1)),.022,True).free_alignment

def test_stationary_and_wrong_direction_not_accepted():
    def sample(fraction):
        t=np.linspace(0.,4.,401);c=np.zeros((len(t),7));c[:,0]=np.sin(t*1.5)*.014
        return t,c*fraction,c*0,c,0,'comparison'
    assert improves(sample(.7),sample(.85))
    for x in (-1.,0.,.7,.4):assert not improves(sample(.7),sample(x))

def test_command_is_not_available_without_enabled_manual_arm(tmp_path):
    d=bridge.Desktop()
    with patch.object(bridge,'emit') as send,patch('r1_control.cartesian_sweep.Sweep.run') as run:
        d.submit({'action':'microCalibrate'})
        assert d.gate.acquire(timeout=2.)
        d.gate.release()
        run.assert_not_called()
        assert any(c.kwargs.get('microCalibration',{}).get('applied') is False for c in send.call_args_list)
        assert not d.active_action and d.arm is None

def test_pause_prevents_any_dispatch():
    d=bridge.Desktop()
    d.cancel.set()
    s=Sweep(d,Mock())
    with pytest.raises(InterruptedError):s.route(np.zeros(7),.02,False,[])

def test_close_to_bound_reduces_amplitude():
    s=Sweep(bridge.Desktop(),Mock())
    s.origin=np.array([35.,65.,22.,37.,2.,-24.,9.])
    assert 0<s.allowed(1,s.origin,profile())<=.9
    s.origin[5]=30.
    amp=s.allowed(5,s.origin,profile())
    if amp:
        assert abs(s.centers[5][5])+amp<28.
        assert abs(s.centers[5][5]-s.origin[5])+amp<=4.
    s.origin[5]=34.
    assert not s.allowed(5,s.origin,profile())

def test_active_calibration_cycle_uses_only_this_run_and_validates(tmp_path,monkeypatch):
    from r1_control import cartesian_calibration as cal
    from contextlib import nullcontext
    from threading import Event, RLock
    origin=np.radians([35.,65.,22.,37.,2.,-24.,9.])
    arm=NS(_lock=RLock(),_q_cmd=origin,config=NS(cartesian_alignment_friction=True))
    d=NS(arm=arm,op=Mock(),cancel=Event(),stop=Event(),confirm_still=Mock())
    sweep=Sweep(d,Mock())
    sweep.read=lambda:dict(joints=[dict(q_rad=x) for x in origin])
    sweep.allowed=lambda axis,q,cfg:.9 if axis==0 else None
    sweep.io.lease=nullcontext
    # These tests stub the per-axis motion. Supply paired endpoint metrics.
    sweep.path_bench=lambda phase,plans,tool:sweep.paths.update({
        phase:{name:dict(length_mm=20.,duration_s=10.,rms_mm=.2,p95_mm=.3,
                         max_mm=.4,end_mm=.1,angle_rms_deg=.02,effort_nm=1.)
               for name in plans}})

    fitted={'1':dict(scale=1.1,dead_deg=.11,samples=12,friction_nm=.3)}
    monkeypatch.setattr(cal,'FILE',tmp_path/'checked.json')
    monkeypatch.setattr(cal,'_ACTIVE',dict(format=1,arm='arm3',parameters={}))
    monkeypatch.setattr(cal,'_LIVE',{})
    order=[]
    def cycle(axis,radius,speed,sign,group,trial=False):
        order.append(group)
        t=np.arange(401)*.01;cmd=np.tile(origin,(len(t),1))
        cmd[:,axis]+=np.radians(radius*sign*np.sin(t*np.pi/2))
        live=group.startswith(('new','candidate'))
        assert bool(cal.live_parameters())==live
        q=cmd.copy();q[:,axis]=origin[axis]+(cmd[:,axis]-origin[axis])*(.99 if live else .96)
        return t,q,cmd*0,cmd,axis,group
    sweep.cycle=cycle
    with patch.object(cal,'fit_samples',return_value=fitted) as solve:
        result=sweep.run()
        assert len(solve.call_args.args[0])==11
    assert result['applied'] and cal._read()['parameters']['1']['dead_deg']==.11
    assert order[:4]==['old0','old1','old2','old3']
    assert order[-4:]==['new0','new1','new2','new3']
    assert sum(k.startswith('candidate') for k in order)==10
    assert result['comparison']['tip_rms_mm'][2]>0

def test_pid_trim_hold_fade_and_no_static_bias_after_release():
    from r1_control.cartesian_friction import settling,pid_trim
    from r1_control.cartesian_calibration import trial_fitted
    q=np.array([35.,65.,22.,37.,2.,-24.,9.])
    r=segment(q,q,next(targets(q,0,.90,1)),.025,True)
    r.elapsed=r.duration
    snap=NS(arm=[NS(dq=0.) for _ in range(7)])
    gains=np.ones(7)*60
    fit={'1':dict(scale=1.,dead_deg=.11,samples=12,friction_nm=.3,kp_trim=.1,kd_trim=.1,ki=1.)}
    vals=[]
    with trial_fitted(fit):
        while settling(r,.01):
            effort=np.zeros(7)
            pid_trim(r,snap,r.goal-.002,r.goal,.01,np.zeros(7),effort,gains,gains/40,gains)
            vals.append(effort[0])
            assert not np.any(effort[1:]) and max(abs(effort))<=.12
    assert 20<len(vals)<30 and vals[14]>vals[0]>vals[-1]

def test_full_sweep_schedule():
    from r1_control.precision_tuning import ladder,report_html
    schedule=list(ladder(4.))
    assert max(x[0] for x in schedule)==4 and schedule[-1][0]==.025
    assert len(set(x[1] for x in schedule))>=8
    assert "末端位置" in report_html({'1':dict(old=[],final=[],result='未通过')})
