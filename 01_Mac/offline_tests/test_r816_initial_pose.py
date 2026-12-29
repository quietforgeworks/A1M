"""The real desktop command gate, Robotune, seven simulated motors and a synthetic clock."""
import json,math
import numpy as np
import pytest
from test_rt123_native import host,Clock,Operator,rev123_startup,Q,NEAR
from test_r816_startup import CASES,start
from r1_control import initial_pose as wp,startup_motion,desktop_bridge as ui
from r1_control.usbc.geometry_usb import profile,tip_pose

def desktop(mp,folder,pose):
    d=ui.Desktop()
    arm,bus=host(np.asarray(pose))
    clock=Clock(arm,bus)
    d.arm=arm;d.op=Operator(arm)
    d.sim=True;d.calibration_ok=True
    replies=[]
    for name in (wp,startup_motion,rev123_startup):mp.setattr(name,'time',clock)
    mp.setattr(ui,'logs',folder)
    mp.setattr(ui,'emit',lambda **e:replies.append(e))
    mp.setattr(ui.protection,'inspect_panel',lambda:dict(panelRepairRequired=False))
    return d,bus,clock,replies

def send(d,action,**args):
    assert d.gate.acquire(False)
    d.cancel.clear();d.active_action=action
    d.execute(dict(action=action,**args))
    assert not d.gate.locked()

@pytest.mark.parametrize('pose',[*CASES,Q,NEAR,wp.INITIAL_DEG])
def test_one_click_native_to_ready_then_repeat_is_idempotent(monkeypatch,tmp_path,pose):
    d,b,c,out=desktop(monkeypatch,tmp_path,pose)
    try:
        assert not b.log
        send(d,'enable',initialPose=True,confirmed=True)
        assert d.kind=='manual' and not d.block, out
        assert b.mode==1 and d.arm._cartesian_trajectory is None
        np.testing.assert_allclose(np.degrees(b.q),wp.INITIAL_DEG,atol=1.e-5)
        rec=d.op.startup_receipt
        assert rec['initial_pose']['outcome']=='已到初始位'
        assert any(r.get('label')=='已使能 · 已到初始位' for r in out)
        assert not any(r.get('code')=='attention' for r in out)
        if startup_motion.folded(np.radians(pose)):
            assert rec['sdk_axes']==(2,4) and 'unfold' in rec
            assert [r['code'] for r in out if 'code' in r][-2:]==['initialPose','ready']
        if np.array_equal(pose,Q):
            assert rec['initial_pose']['stages'][0]['kind']=='MoveL'
        if np.array_equal(pose,wp.INITIAL_DEG):
            assert rec['initial_pose']['stages']==[]
        data=json.loads((tmp_path/'robotune-enable.jsonl').read_text())
        assert data['initial_pose']['target_deg']==list(wp.INITIAL_DEG)
        start_n=len(b.log)
        send(d,'initialPose',confirmed=True)
        assert len(b.log)==start_n and not d.block
        assert any(r.get('detail')=='已到初始位' for r in out)
        assert b.mode==1
        outputs=np.array([[m.dq for m in row] for row in b.log if row[0].mode])
        assert np.isfinite(outputs).all()
    finally:d.usb.close()

@pytest.mark.parametrize('which',['enable','initialPose','pending','loaded','ai','hold_review','calibration'])
def test_invalid_command_cannot_move(monkeypatch,tmp_path,which):
    d,b,c,out=desktop(monkeypatch,tmp_path,CASES[0])
    try:
        if which in ('enable','initialPose'):
            send(d,which,initialPose=True)
        else:
            if which=='pending':
                # Isolate validation of a stale request from the unrelated
                # queued hand-off thread launched by execute() on exit.
                d.pending_ai=True;d.stop.set()
            if which=='ai':d.ai=True
            if which=='loaded':d.next_action='usbInsert'
            if which=='hold_review':d.hold_review='guide'
            if which=='calibration':d.calibration_ok=False
            send(d,'enable',initialPose=True,confirmed=True)
        assert not b.log and not d.kind
        assert out[0]['code']=='attention'
    finally:d.usb.close()

@pytest.mark.parametrize('when',[.05,.6,1.3,2.4,3.1,4.1])
def test_cancelled_initial_never_restarts(monkeypatch,when):
    arm,b,clock,op=start(CASES[0],monkeypatch)
    monkeypatch.setattr(wp,'time',clock)
    initial=clock.monotonic()
    with pytest.raises(RuntimeError,match='取消'):
        wp.move(op,lambda:clock.monotonic()-initial>=when,lambda *a:None,startup=True)
    assert not arm._cartesian_trajectory and 'initial_pose' not in op.startup_receipt
    q=np.array([m.q for m in arm._snapshot.arm])
    clock.sleep(.22)
    np.testing.assert_allclose(q,b.q,atol=1.e-8)
    assert np.max(abs(np.degrees(q)-wp.INITIAL_DEG))>.01

def test_planner_does_not_replay_a_previously_approved_trajectory():
    q=np.radians(wp.INITIAL_DEG)
    assert wp.plan_next(q,q,.40,.36) is None
    newer=q.copy();newer[0]+=.15
    with pytest.raises(ValueError):wp.plan_next(q,newer,.40,.36)
    with pytest.raises(ValueError):wp.plan_next(q,q,-.20,.36)
    with pytest.raises(ValueError):wp.plan_next(q,q,.40,np.nan)

def test_initial_is_transferable_in_both_kinematic_frames():
    from model import LOW,HIGH,sigma
    from transfer import OBS
    q=np.radians(wp.INITIAL_DEG)
    for v in (q,q+OBS):
        assert sigma(v)>.065
        assert np.min(np.minimum(np.degrees(v)-LOW,HIGH-np.degrees(v)))>=12.
    assert tip_pose(np.degrees(q),profile())[0][2]>220.

def test_real_grip_load_cannot_be_cleared_by_a_confirm_click(monkeypatch):
    a,b,c,op=start(Q,monkeypatch)
    monkeypatch.setattr(wp,'time',c)
    read=op.feedback
    def loaded(**kwargs):
        s,ts=read(**kwargs);s['gripper']['grasping']=True
        return s,ts
    monkeypatch.setattr(op,'feedback',loaded)
    expected=b.q.copy()
    with pytest.raises(RuntimeError,match='空载'):
        wp.move(op,lambda:False,lambda *a:None)
    np.testing.assert_equal(b.q,expected)
    assert a._cartesian_trajectory is None


def test_observed_wrist_near_limit_is_inward_only_if_empty(monkeypatch):
    # Numerical angle from the old 13:17:26 log. Its real jaw had a load,
    # so the route here is tested only as an explicit empty-jaw counterfactual.
    q=np.radians([35.348523898,56.795778930,36.946207598,46.137828806,-3.503190365,-39.720767043,10.865533234])
    with pytest.raises(RuntimeError):wp.plan_next(q,q,.4,.36,departure=False)
    path=wp.plan_next(q,q,.4,.36,departure=True)
    assert path.departing and np.min(np.diff(path.samples[:,0,5]))>-1.e-9
    np.testing.assert_allclose(path.goal,np.radians(wp.INITIAL_DEG),atol=1.e-8)
    a,b,c,op=start(Q,monkeypatch)
    prior=op.feedback
    def occupied(**kw):
        s,t=prior(**kw)
        s['gripper'].update(active=True,mode=1,grasping=False,torque_limited=False,
                            tau_nm=-.78125,opening=.0306,goal_opening=.0306)
        return s,t
    monkeypatch.setattr(op,'feedback',occupied)
    with pytest.raises(RuntimeError,match='空载'):
        wp.move(op,lambda:False,lambda *a:None)
    assert a._cartesian_trajectory is None
