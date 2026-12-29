"""Target identity and observation motion only. No motor or camera I/O."""
from types import SimpleNamespace as NS
import numpy as np
from r1_control.usbc.global_motion import GlobalMotion,Observation
from r1_control.usbc.camera_priority import wrist_owns
from r1_control.usbc.scene_guidance import guide
from r1_control.usbc.geometry_usb import orientation,profile
from r1_control.usbc.synthetic import render

def test_background_slit_cannot_replace_real_charger():
    tr=GlobalMotion()
    t=1_000_000_000
    frame=render((480,640),(348,311),.55,-21.,0.,1.,'clear',42)[0]
    cue=Observation(np.array([348.,311.]),.98)
    for i in range(3):p,f=tr.update(t+i*40_000_000,[cue],frame)
    assert f.observed
    for i in range(3,12):
        blank=np.full_like(frame,210)
        blank[307:310,457:463]=120
        p,f=tr.update(t+i*40_000_000,[Observation(np.array([460.,308.]),.99)],blank)
        assert p is None and not f.observed
        assert f.measured_ns==t+80_000_000
    for i in range(12,15):
        image=render((480,640),(455,311),.55,-21.,0.,1.,'clear',42)[0]
        p,f=tr.update(t+i*40_000_000,[Observation(np.array([455.,311.]),.99)],image)
    np.testing.assert_allclose(p,[455.,311.])

def test_unresolved_bearing_keeps_search_progress_but_not_authority():
    cam=object();image=np.full((480,640,3),160,np.uint8);sent=[]
    p=np.array([10.,-310.,160.])
    arm=NS(commanded_tip=lambda:p,go=lambda *a,**kw:sent.append(kw['options']))
    j=NS(d=NS(cam=cam),cfg=profile(),arm=arm,occupied=False,engaged=False,finishing=False,
         contact_start=None,contact_sent=False,hold_for_contact=False,baseline=None,search=0,
         target=None,grip_ready=lambda:True,free_observation=lambda:True,
         status=lambda *a:None,log=lambda *a,**kw:None)
    for i in range(6):
        t=1_000_000_000+i*40_000_000
        x=np.array([305.,311.])
        s=NS(cam=cam,scene=NS(age=.05,ns=t,image=image),wrist=NS(ns=t,age=.05),
             live=lambda:True,point=x,face=NS(recenter_only=True),forecast=NS(
             confidence=.96,uncertainty_px=1.,stamp_ns=t,measured_ns=t,observed=True,
             axis_px=None,source='port',predict_ahead=lambda seconds:x))
        assert wrist_owns(j,s) and not guide(j,s,p,orientation(0),t+20_000_000)
        assert guide(j,s,p,orientation(0),t+20_000_000,unresolved=True)==(i in (2,5))
    assert j.search==2 and len(sent)==2
    assert all(min(v[1][2] for v in opts)>=110 for opts in sent)
    s.wrist.ns+=40_000_000;s.face=NS(recenter_only=False)
    assert wrist_owns(j,s) and j.guide_location is None
