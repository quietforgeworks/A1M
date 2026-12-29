"""Independent optical and command-line gates after a loaded extraction."""
from dataclasses import replace
from types import SimpleNamespace as NS

import cv2 as cv
import numpy as np
import pytest

from r1_control.usbc import pull_evidence as pe, removal
from r1_control.usbc.seating import Contact
from r1_control.usbc.slip import Slip


def exposure():
    # A real intensity step across the end, with an even darker slot behind
    # it. Software cannot use a projected tip or a past frame as a substitute.
    image=np.full((1080,1920,3),145,np.uint8)
    patch=image[430:555,865:995]
    patch[41:110,56:77]=45
    patch[40:74,59:72]=77
    patch[:40,47:83]=158
    patch[:]=cv.GaussianBlur(patch,(0,0),1.55)
    cam=object()
    result=NS(cam=cam,live=lambda:True,held=None,contact_occluded=False,
        wrist=NS(image=image,ns=1_000_000_000,age=.07,generation=1),
        face=NS(measured_marks=2,recenter_only=False,edge=np.array([[855.,608.],[1005.,608.]])),
        seat=Contact(1_000_000_000,930.,470.,150.,0.,.92,.226,False,False,
                     visible_metal_px=34.,sleeve_quality=.92),
        sleeve=NS(shoulder=np.array([930.,470.]),shoulder_observed=True,
                  bright_transition=False,width_px=34.,confidence=.92,support=24,
                  wall_rms_px=.12,image_tilt_deg=0.))
    return result


def test_same_frame_metal_step_against_darker_port():
    shot=exposure()
    tip=pe.measured_tip(shot,shot.cam)
    assert tip is not None
    np.testing.assert_allclose(tip,[930.,503.5],atol=1.25)
    assert shot.held is None


@pytest.mark.parametrize('bad',('missing','stale','timestamp','cam','blocked','recenter','marks',
    'shape','separation','wrong_length','short','blind','shoulder','tilt','side','no_end',
    'flat','line','partial','continued','glare','wide','seated','entering','flush'))
def test_no_metal_from_a_mark_or_one_sided_shadow(bad):
    s=exposure()
    cam=s.cam
    image=s.wrist.image
    if bad=='missing':s.seat=None
    elif bad=='stale':s.wrist.age=.31
    elif bad=='timestamp':s.seat=replace(s.seat,stamp=1)
    elif bad=='cam':cam=object()
    elif bad=='blocked':s.contact_occluded=True
    elif bad=='recenter':s.face.recenter_only=True
    elif bad=='marks':s.face.measured_marks=1
    elif bad=='shape':s.face.edge=s.face.edge[:1]
    elif bad=='separation':s.seat=replace(s.seat,separation=.72)
    elif bad=='wrong_length':s.seat=replace(s.seat,visible_metal_px=40.)
    elif bad=='short':s.seat=replace(s.seat,visible_metal_px=12.)
    elif bad=='blind':s.sleeve.confidence=.42
    elif bad=='shoulder':s.sleeve.shoulder[1]-=9.
    elif bad=='tilt':s.sleeve.image_tilt_deg=np.nan
    elif bad=='side':s.seat=replace(s.seat,side=.13)
    elif bad=='no_end':image[492:535]=image[487]
    elif bad=='flat':image.fill(65)
    elif bad=='line':image.fill(145);image[470:504,929:931]=68
    elif bad=='partial':image[470:531,931:961]=145
    elif bad=='continued':image[470:530,920:941]=40
    elif bad=='glare':image[500:514,927:933]=220
    elif bad=='wide':image[470:504,908:953]=75
    elif bad=='seated':s.seat=replace(s.seat,hidden=True)
    elif bad=='entering':s.seat=replace(s.seat,shadow=.03,separation=.63)
    elif bad=='flush':s.seat=replace(s.seat,flush=True)
    assert pe.measured_tip(s,cam) is None


def fixture():
    shot=exposure()
    shot.held=(None,np.array([930.,503.5]))
    state=dict(gripper=dict(active=True,mode=1,opening=.033,goal_opening=0.,tau_nm=-.55),
               motion_active=False,cartesian_trajectory_active=False,
               joints=[dict(dq_rad_s=.005) for _ in range(7)])
    p=np.array([43.,-291.,81.])
    c=p+[-.72,.20,.23]
    def row(t,z,span,metal):
        return removal.PullReading(t,np.array([43.,-291.,z]),np.array([43.,-291.,75.]),
                    span,Slip('stable',stamp_ns=t),metal,z-75.,True,(930.,503.5),1)
    job=NS(d=NS(cam=shot.cam),tr=NS(latest=shot),effort=NS(error=None),clear=True,
           n=np.array([0.,0.,1.]),pose=lambda:(None,p,np.eye(3)),exposure_pose=lambda t:np.zeros(7),
           start=row(0,69.,170.,False),monitor=NS(check=lambda t:None,buffer=[(0,.05,0)]*6),
           arm=NS(poll=lambda:None,read=lambda:state,commanded_tip=lambda:c),
           slips=NS(update=lambda s,g:Slip('stable',stamp_ns=shot.wrist.ns)),
           log=lambda *args,**kw:None)
    samples=tuple(row(t,81.,150.,True) for t in (920_000_000,960_000_000,1_000_000_000))
    return job,samples,p,c


def test_clear_lift_preserves_absolute_height_and_existing_lateral_reference():
    job,_,p,c=fixture()
    goal=p+[0.,0.,49.]
    adjusted=pe.wait_reference(job,goal)
    np.testing.assert_allclose(adjusted[:2],c[:2])
    assert adjusted[2]==goal[2]
    assert np.linalg.norm((adjusted-c)[:2])<1e-10


@pytest.mark.parametrize('why',('engaged','lateral','high','low','moving','old','fault','unknown','jaw',
                                 'generation','target','sideways','near','down','slip'))
def test_no_new_line_from_uncertain_grip_or_oblique_goal(why):
    job,_,p,c=fixture();goal=p+[0.,0.,49.]
    if why=='engaged':job.clear=False
    elif why=='lateral':c[0]-=.5
    elif why=='high':c[2]+=1.
    elif why=='low':c[:2]=p[:2]
    elif why=='moving':job.arm.read()['motion_active']=True
    elif why=='old':job.tr.latest.wrist.age=.24
    elif why=='fault':job.effort.error='fault'
    elif why=='unknown':job.exposure_pose=lambda t:None
    elif why=='jaw':job.arm.read()['gripper']['active']=False
    elif why=='generation':job.tr.latest.cam=object()
    elif why=='target':goal[0]+=1.
    elif why=='sideways':job.n=np.array([1.,0.,0.])
    elif why=='near':job.start.face[2]=80.
    elif why=='down':goal[2]=77.
    elif why=='slip':job.slips.update=lambda s,g:Slip('slip',stamp_ns=s.wrist.ns)
    np.testing.assert_array_equal(pe.wait_reference(job,goal),goal)


@pytest.mark.parametrize('why',('ok','reused','jitter','missing','generation','stale','stuck',
                                  'jaw','error','short','slide','follow','motion','changed_tip'))
def test_three_fresh_same_camera_endpoints_and_original_load_are_mandatory(why,monkeypatch):
    job,rows,_,_=fixture()
    job.clear=False
    monkeypatch.setattr(removal,'time',NS(monotonic_ns=lambda:1_080_000_000,monotonic=lambda:1.08))
    a,b,c=rows
    if why=='ok':
        pe.confirm_shadow(job,rows)
        return
    if why=='reused':a=b
    elif why=='jitter':c=replace(c,lip_uv=(935.,503.5))
    elif why=='missing':b=replace(b,lip_uv=None)
    elif why=='generation':a=replace(a,generation=0)
    elif why=='stale':job.tr.latest.live=lambda:False
    elif why=='stuck':job.monitor.buffer[-1]=(0,.54,0)
    elif why=='jaw':job.arm.read()['gripper']['active']=False
    elif why=='error':job.effort.error='fault'
    elif why=='short':b=replace(b,gap=3.5)
    elif why=='slide':b=replace(b,slip=replace(b.slip,lateral_mm=.42))
    elif why=='follow':c=replace(c,face=c.face+[0.,0.,1.])
    elif why=='motion':job.arm.read()['motion_active']=True
    elif why=='changed_tip':c=replace(c,metal=False)
    with pytest.raises(removal.PullFault):pe.confirm_shadow(job,(a,b,c))
