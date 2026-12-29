import numpy as np
import pytest
from test_r816_initial_pose import desktop,send,wp
from r1_control.usbc import pickup_start as pickup
from r1_control.usbc import wrist_mount as mount

@pytest.mark.parametrize("active",[False,True])
def test_insert_capture_ready(active):
    g=dict(active=active,mode=int(active),detected=True,opening=.0327,goal_opening=.0327,speed_percent=100,dq_rad_s=0.)
    state=dict(mode='cartesian',motion_active=False,cartesian_trajectory_active=False,joints=[dict(dq_rad_s=0.)]*7,gripper=g)
    assert pickup.ready(state)
    g['fault']='test'
    assert not pickup.ready(state)

@pytest.mark.parametrize('stop',[False,True])
def test_stow_precedes_disconnect(monkeypatch,tmp_path,stop):
    d,b,c,out=desktop(monkeypatch,tmp_path,wp.INITIAL_DEG)
    try:
        send(d,'enable',recoverOnly=True,confirmed=True)
        d.next_action='usbInsert'
        prior=d.op.feedback
        def holding(**kw):
            s,t=prior(**kw)
            s['gripper'].update(active=True,mode=1,grasping=True,torque_limited=True,
                opening=.0326,goal_opening=0.,tau_nm=-.70,dq_rad_s=0.)
            return s,t
        monkeypatch.setattr(d.op,'feedback',holding)
        receipt=[]
        monkeypatch.setattr(d,'disconnect',lambda:receipt.append(b.q.copy()))
        if stop:
            sleep=c.sleep
            def pause(t):
                sleep(t)
                if d.arm._cartesian_trajectory is not None:d.cancel.set()
            monkeypatch.setattr(c,'sleep',pause)
        send(d,'stowDisconnect',confirmed=True)
        if stop:
            assert not receipt and d.arm._cartesian_trajectory is None
        else:
            assert len(receipt)==1,out
            np.testing.assert_allclose(np.degrees(receipt[0]),wp.STOW_DEG,atol=.01)
    finally:d.usb.close()

def test_unusable_wrist_uses_three_global_frames_for_high_view():
    from types import SimpleNamespace as NS
    from r1_control.usbc import scene_guidance as scene
    from r1_control.usbc.geometry_usb import profile,orientation
    cam=object();image=np.full((480,640,3),160,np.uint8);sent=[]
    p=np.array([10.,-310.,160.])
    arm=NS(commanded_tip=lambda:p,go=lambda *a,**kw:sent.append(kw['options']))
    j=NS(d=NS(cam=cam),cfg=profile(),arm=arm,occupied=False,engaged=False,finishing=False,
         contact_start=None,contact_sent=False,hold_for_contact=False,baseline=None,search=0,
         target=None,grip_ready=lambda:True,free_observation=lambda:True,
         status=lambda *a:None,log=lambda *a,**kw:None)
    for i in range(3):
        t=1_000_000_000+i*40_000_000
        x=np.array([305.,311.])
        s=NS(cam=cam,scene=NS(age=.05,ns=t,image=image),wrist=NS(ns=t,age=.05),
             live=lambda:True,point=x,face=NS(recenter_only=True),forecast=NS(
             confidence=.96,uncertainty_px=1.,stamp_ns=t,measured_ns=t,observed=True,
             axis_px=None,source='port',predict_ahead=lambda seconds:x))
        assert scene.guide(j,s,p,orientation(0),t+50_000_000,unresolved=True)==(i==2)
    assert len(sent)==1 and min(v[1][2] for v in sent[0])>=110

@pytest.mark.parametrize("released", [None, [4.2,-2.3,-5.7,-.9,2.,-34.3,-11.6],[-1.3,-2.3,-1.2,-1.,2.,-33.8,-4.9],[-2.5,-2.3,-2.2,-1.,3.4,-36.1,-7.2]])
def test_restart_with_recorded_low_fold(monkeypatch,tmp_path,released):
    d,b,c,out=desktop(monkeypatch,tmp_path,wp.INITIAL_DEG)
    try:
        send(d,'enable',recoverOnly=True,confirmed=True)
        wp.stow(d.op,d.cancel.is_set,lambda *a:None)
        np.testing.assert_allclose(np.degrees(b.q),wp.STOW_DEG,atol=.01)
        start=np.degrees(b.q) if released is None else released
    finally:d.usb.close()
    d,b,c,out=desktop(monkeypatch,tmp_path,start)
    try:
        send(d,'enable',initialPose=True,confirmed=True)
        assert d.kind=='manual' and not d.block,out
        np.testing.assert_allclose(np.degrees(b.q),wp.INITIAL_DEG,atol=.01)
    finally:d.usb.close()

def test_dec28_offset_shoulder_only_corrects_free_entry():
    from types import SimpleNamespace as NS
    from r1_control.usbc.seating import Contact
    from r1_control.usbc.insertion_guard import grip_entry,entry_frames
    from r1_control.usbc.geometry_usb import profile
    from dataclasses import replace
    job=NS(grip_ready=lambda:True,edge_mode=True,axis_eligible=True,
        cfg=dict(profile(),tip_mm=154.44,tip_side_mm=-2.53,trial_entry_mm=.3))
    rows=[Contact(t,909.59,492.65,155.36,-.0529,.791,.148,False,False,False,36.,.87)
          for t in (100000000,133000000,166000000)]
    assert not entry_frames(rows,180000000)
    assert grip_entry(job,rows,180000000,1.78)
    assert not entry_frames(rows,180000000)
    for change in [dict(hidden=True),dict(obstructed=True),dict(side=.0529),dict(visible_metal_px=None)]:
        assert not grip_entry(job,[replace(s,**change) for s in rows],180000000,1.78)
