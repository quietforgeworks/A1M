"""Independent wrist silhouettes. No device, motor, camera or external CAD."""
from types import SimpleNamespace as NS
import pytest
from r1_control.usbc import grip_pose as gp, plug_model as mp, geometry_usb as geo
from r1_control.usbc import grasp_reference as gr
from r1_control.usbc.compact_grip import recover
import numpy as np
import cv2 as cv
def fixture(*,top=406,length=82,reach=25,shift=0.,shape='rounded',power=1.):
    im=np.full((1080,1920,3),174,'u1')
    face=im[250:590,792:1072,0].copy()
    cx=136
    pad=190
    def paint(poly,v):
        cv.fillConvexPoly(face,np.rint(np.array(poly)*16.).astype('i'),v,cv.LINE_AA,shift=4)
    for side in (-1,1):
        if shape=='one' and side==1:continue
        def x(d):return cx+side*d
        paint([(x(124),0),(x(15),0),(x(20),pad),(x(48),pad),(x(124),pad-83.6)],15)
    paint([(cx-18,10),(cx+18,10),(cx+20,pad),(cx-20,pad)],26)
    yt=top-250;yb=yt+length;ym=yb+reach
    def x(y):return cx+shift*(y-pad)/80.
    def p(y,d):return (x(y)+d,y)
    paint([p(yt,-18),p(yt,18),p(yb-3,21),p(yb,16),p(yb,-16),p(yb-3,-21)],125)
    if shape not in ('hidden','seam'):
        if shape in ('flat','one'):
            paint([p(yb,-10),p(yb,10),p(ym,10),p(ym,-10)],52)
        else:
            paint([p(yb,-10),p(yb,10),p(ym-6,10),p(ym-3,8),p(ym,3),p(ym,-3),p(ym-3,-8),p(ym-6,-10)],52)
    if shape=='seam':paint([p(yb,-10),p(yb,10),p(yb+5,10),p(yb+5,-10)],60)
    if shape=='saturated':paint([p(yb,-3),p(yb,3),p(ym+14,3),p(ym+14,-3)],242)
    if shape=='recess':paint([p(ym-2,-11),p(ym-2,11),p(ym+18,11),p(ym+18,-11)],32)
    face=cv.GaussianBlur(cv.convertScaleAbs(face,alpha=power),(7,7),1.1)
    im[250:590,792:1072]=face[:,:,None]
    return im



def shot(**args):
    im=fixture(**args)
    h,s=gp.observe_grip(im)
    return NS(held=h,sleeve=s,wrist=NS(image=im,ns=100,age=.04),seat=None)


@pytest.mark.parametrize('top',[382,397,406,416,438])
@pytest.mark.parametrize('power',[.64,1.,1.4])
def test_compact_height_is_measured_relative_to_the_actual_fingers(top,power):
    image=fixture(top=top,power=power)
    h,s=gp.observe_grip(image)
    assert h is not None and s.shoulder_observed and s.jaw_confidence>=.62
    np.testing.assert_allclose(h.lip,[928.,top+107],atol=.9)
    np.testing.assert_allclose(s.shoulder,[928.,top+82],atol=1.)
    np.testing.assert_allclose(gp.measure_sleeve(image).shoulder,s.shoulder)
    points=gr.landmarks(s)
    # Compact projected length alone is not a long-sleeve Z calibration.
    assert points is None or gr.predict(points,100) is None


def test_compact_axis_comes_from_observed_sides_and_metal():
    slopes=[-4.,-2.,0.,2.,4.]
    observations=[shot(shift=k) for k in slopes]
    angle=[s.sleeve.tilt_deg for s in observations]
    assert all(abs(x.held.tilt_deg-x.sleeve.tilt_deg)<1.e-6 for x in observations)
    assert min(np.diff(angle))>.5 and angle[0]<-1. and angle[-1]>1.
    assert min(np.diff([x.held.lip[0] for x in observations]))>1.


@pytest.mark.parametrize('shape',['one','flat','seam','hidden','saturated','recess'])
def test_ambiguous_truncation_has_no_new_lip(shape):
    s=shot(shape=shape)
    assert recover(s.wrist.image) is None
    assert s.held is None and mp.measure_lip(s,geo.profile()) is None


@pytest.mark.parametrize('length,reach',[(75,21),(79,23),(82,23),(82,25)])
def test_visible_metal_reprojection_is_a_ray_not_an_unmeasured_depth(length,reach):
    s=shot(length=length,reach=reach)
    assert s.held.compact
    cfg=geo.profile()
    assert mp.measure_lip(s,cfg) is None
    assert mp.measure_lip(s,cfg,acquiring=True) is None
    r=s.compact_review
    assert r and r.stamp_ns==100 and not hasattr(r,'center_xy_mm')
    assert np.linalg.norm(r.hand_ray)==pytest.approx(1.)
    import wrist
    K=wrist.K.copy();K[:2]*=3.
    p=(np.array(r.origin_mm)+np.array(r.hand_ray)*90.-wrist.A[:3,3])@wrist.A[:3,:3]
    pixel=cv.projectPoints(p.reshape(1,3),np.zeros(3),np.zeros(3),K,wrist.D)[0].ravel()
    np.testing.assert_allclose(pixel,r.lip_px,atol=1.e-5)
    # The current visual ray must not be promoted by the existing depth prior.
    assert mp.measure_lip(s,dict(cfg,_grasp_model=True,tip_cross_mm=7.),acquiring=True) is None
    s.wrist.image[476:560,886:971]=174
    assert mp.measure_lip(s,cfg,acquiring=True) is None and s.compact_review is None


@pytest.mark.parametrize('cause',['face','seat','occupied','obstruction','stale','image'])
def test_review_is_restricted_to_fresh_unoccupied_free_observations(cause):
    s=shot()
    assert mp.measure_lip(s,geo.profile(),acquiring=True) is None and s.compact_review
    if cause=='face':s.face=NS()
    if cause=='seat':s.seat=NS()
    if cause=='occupied':s.occupied=True
    if cause=='obstruction':s.contact_occluded=True
    if cause=='stale':s.wrist.age=.5
    if cause=='image':s.wrist.image=None
    assert mp.measure_lip(s,geo.profile(),acquiring=True) is None and s.compact_review is None


def test_original_credible_sleeve_precedes_compact_search(monkeypatch):
    from r1_control.usbc import compact_grip
    def unexpected(*args):
        pytest.fail('alternate profile ran on a supported legacy observation')
    # Deliberately render a complete, long-sleeve observation.
    im=fixture(top=359,length=113,reach=34)
    old=gp._scan(im)
    assert old and old[0].shoulder_observed
    monkeypatch.setattr(compact_grip,'recover',unexpected)
    h,s=gp.observe_grip(im)
    assert s.shoulder_observed
    np.testing.assert_equal(s.top,old[0].top)


@pytest.mark.parametrize("im",[None,np.zeros((31,51,3),'u1'),np.zeros((1080,1920,3),'u1')])
def test_empty_scene_never_creates_a_metal_tip(im):
    assert recover(im) is None
