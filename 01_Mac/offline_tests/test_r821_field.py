"""Recorded arm start and high-view reversal regression; no hardware."""
import numpy as np
import pytest
from types import SimpleNamespace as NS
from r1_control.usbc.stable_view import ViewHistory,confirmed
from r1_control.usbc.scene_net import select
from r1_control.usbc import stable_view
from r1_control import initial_pose as wp
from r1_control.usbc.global_motion import Observation
from r1_control.usbc.grip_pose import observe_grip
from r1_control.usbc.finger_lock import FingerLock
from test_r816_initial_pose import desktop,send

def test_reverse():
    h=ViewHistory()
    q=np.zeros(7);end=np.array([34.4,32.3,35.1,-26.3,13.8,-3.3,7.3])
    point=np.array([-42.1,-206.1,124.5])
    face=np.array([-45.82,-269.47,80.03])
    h.record(q,end,point,face)
    new=np.array([-44.68,-265.44,85.68])
    assert not h.allowed(end,q,point,new)
    assert h.allowed(end,q,point,new+[55.,0.,0.])

def test_duplicate_global_not_confirmed(monkeypatch):
    import time
    now=time.monotonic_ns();cam=object()
    job=NS();im=np.full((480,640,3),186,np.uint8)
    for i,offset in enumerate([120,120,80,40]):
        ns=now-offset*1000000
        shot=NS(cam=cam,scene=NS(ns=ns,age=.1,image=im),point=np.array([302.,335.]),
             forecast=NS(observed=True,measured_ns=ns,stamp_ns=ns,source='cnn_pair',confidence=.99,uncertainty_px=2.))
        p=confirmed(job,shot)
        assert (p is not None)==(i==3)

def test_no_heat_fallback():
    image=np.zeros((480,640,3),np.uint8)
    cues=[Observation(np.array([270,331]),.99)]
    assert select(image,None,cues) is cues
    assert select(image,np.full((68,160),np.nan),cues) is cues

def test_detour(monkeypatch,tmp_path):
    start=[80.09,127.68,108.98,63.53,-32.27,-34.82,-81.41]
    d,b,c,out=desktop(monkeypatch,tmp_path,start)
    try:
        send(d,'enable',recoverOnly=True,confirmed=True)
        phases=[]
        wp.stow(d.op,d.cancel.is_set,lambda *args:phases.append(args))
        np.testing.assert_allclose(np.degrees(b.q),wp.STOW_DEG,atol=.02)
        assert len([x for x in phases if '正在收纳' in x[1]])>=2
    finally:d.usb.close()
