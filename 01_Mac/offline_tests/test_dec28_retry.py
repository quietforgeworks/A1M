from test_rt123_native import host,Clock,Operator,rev123_startup,EXT
import numpy as np
import pytest

def test_repeat_from_powered_hold(monkeypatch):
    arm,bus=host(EXT)
    clock=Clock(arm,bus)
    monkeypatch.setattr(rev123_startup,'time',clock)
    op=Operator(arm)
    with pytest.raises(RuntimeError):op.activate(recover=True,cancelled=lambda:clock.monotonic()>1000.56)
    clock.sleep(.2)
    assert arm._rt.startup_aborted and bus.mode==1
    start=len(bus.log)
    with pytest.raises(RuntimeError):rev123_startup.retry_held(op,lambda:True)
    assert arm._rt.startup_aborted
    rev123_startup.retry_held(op,lambda:False)
    assert not arm._rt.startup_aborted and not arm._rt.starting
    assert all(all(c.mode==1 for c in frame) for frame in bus.log[start:])
    np.testing.assert_allclose(bus.q,arm._rt.start_plan.goal,atol=.001)
    with pytest.raises(RuntimeError):rev123_startup.retry_held(op,lambda:False)

def test_button_after_abort(monkeypatch,tmp_path):
    from test_r816_initial_pose import desktop,send
    d,b,c,out=desktop(monkeypatch,tmp_path,EXT)
    try:
        with pytest.raises(RuntimeError):
            d.op.activate(recover=True,cancelled=lambda:c.monotonic()>1000.56)
        c.sleep(.2)
        d.kind='standby';d.block=True
        send(d,'retryStartup',confirmed=True)
        assert d.kind=='manual' and not d.block and not d.arm._rt.startup_aborted,out
        assert any(k.get('label')=='回限完成' for k in out)
        before=len(b.log)
        send(d,'retryStartup',confirmed=True)
        assert len(b.log)==before
    finally:d.usb.close()

def test_recent_global_position_is_render_only():
    from test_r816_model import sample,render,monotonic_ns,JOINTS,NS
    from r1_control.usbc.scene_guidance import scene_hint
    view=render.Overview()
    arm=render.MeasuredArm(monotonic_ns(),tuple(JOINTS),.035,0)
    _,s=sample()
    s.face=None
    s.scene=NS(ns=s.wrist.ns,age=.025)
    s.forecast=NS(stamp_ns=s.scene.ns,measured_ns=s.scene.ns-500000000,
        xy=np.array([300.,320.]),confidence=.16,uncertainty_px=28.,source='last')
    packet=view.fields(s,None,arm)
    assert packet['modelPose'][36]==1 and packet['modelSource']=='全局末次位置'
    assert scene_hint(s,view.cfg,s.scene.ns+25000000) is None
    s.forecast.measured_ns-=2000000000
    assert view.fields(s,None,arm)['modelPose'][36]==0
