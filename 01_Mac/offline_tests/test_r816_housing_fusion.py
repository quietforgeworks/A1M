"""Independent geometric projections and missing-cue behaviour, in millimetres."""
from types import SimpleNamespace as NS
from dataclasses import replace
from time import monotonic_ns
import cv2 as cv
import numpy as np
import pytest

from test_r811_axis_vision import rendered,STAMP
from test_r816_model import sample,target,JOINTS
from r1_control.usbc import body_shape as shell,geometry_usb as geo,alignment
from r1_control.usbc import model_preview,world_model
from r1_control.usbc.pair_rim import transfer,PairRim
from r1_control.usbc.rim_model import RimEstimate
from r1_control.usbc.shell_model import bind_rim
from r1_control.usbc.plate_clutter import linear_extension
from r1_control.usbc.guide_estimate import GuideEstimate
from r1_control.usbc.seating import Contact
from r1_control.usbc.overlap import visible_shank

def mask_measurement(selection,x=.09,y=-.12,angle=.001):
    distances=shell._J@np.array([x,y,angle])
    weight=np.isin(shell._GROUP,selection).astype(float)
    counts=tuple(np.bincount(shell._GROUP,weights=weight)[:4].astype(int).tolist())
    return shell.Edges(distances,weight,np.ones((len(weight),2))*15.,counts)

@pytest.mark.parametrize('k',range(16))
def test_sparse_sides_do_not_invent_orthogonal_information(k):
    select=[j for j in range(4) if k&(1<<j)]
    a=mask_measurement(select,0,0,0)
    b=mask_measurement(select)
    r=shell.solve(a,b,STAMP)
    if not select:
        assert r is None
        return
    assert r.measured==(bool(k&3),bool(k&12))
    for j,d in enumerate((.09,-.12)):
        n=sum(2*j+i in select for i in (0,1))
        assert r.delta[j]==pytest.approx(d*n/2.,abs=1.e-7)
    assert r.angle==pytest.approx(.001)
    assert np.all(abs(shell.applied(r))<=.08)

def test_anchor_has_no_chaining_across_holes_camera_or_age():
    x=target();b=alignment.axes(x)
    t=shell.ShellTrack()
    obs=mask_measurement([0,1,2,3])
    put=lambda i,d=True,e=obs:t.update(STAMP+i*1_000_000,x.xyz,b,e,direct=d)
    assert put(0,False) is None and t.reference is None
    assert put(40) is None
    assert put(80,False) is not None
    old=t.reference
    assert put(120,False,None) is None and t.metrics is None
    assert put(160,False) is not None and t.reference is old
    assert put(999,False) is None and t.reference is None
    assert put(1010) is None
    assert put(1001) is None
    assert put(1050) is not None
    assert t.update(STAMP+1100_000_000,x.xyz+[8.,0.,0.],b,obs,direct=False) is None

def test_angle_orthogonality_and_uncertainty_only_allow_free_steering():
    s,w=sample(5.)
    c=mask_measurement([2])
    t=target()
    cue=shell.solve(mask_measurement([2],0,0,0),c,s.stamp)
    j=NS(tr=NS(world_sample=s),_world_key=(s.camera,s.generation),_shell_track=NS(last_result=cue),
         _shell_basis=s.target.basis,axis_eligible=False,axis_geometric=(.45,.51))
    call=lambda:shell.steer(j,t,.45,.51,s.stamp,s.stamp+40_000_000)
    assert call()==pytest.approx((.45,.54))
    j.axis_eligible=True
    assert call()==(.45,.51)
    j.axis_eligible=False;j.symmetry_cue=object()
    assert call()==(.45,.51)
    j.symmetry_cue=None;j.axis_evidence=NS(short=NS(error_mm=.42))
    assert call()==(.45,.51)
    j.axis_evidence=None;j._world_key=(s.camera,s.generation+1)
    assert call()==(.45,.51)

@pytest.mark.parametrize('flip',[False,True])
def test_calibrated_imaging_shell_local_shift(flip):
    s,q,t,cfg,_=rendered(.10,.10,9.,flip=flip)
    C,K=geo.camera(q,s.wrist.image.shape);B=alignment.axes(t)
    image=np.full_like(s.wrist.image,215)
    # Draw a projected rectangle using actual intrinsics and distortion;
    # the detector only sees its pixels and the initial pose.
    section=np.array([[-20.15,-12.6],[-20.15,12.6],[20.15,12.6],[20.15,-12.6]])
    points=geo.project(q,t.xyz+section@B[:,:2].T,image.shape)
    cv.fillConvexPoly(image,np.rint(32*points).astype('i'),(139,)*3,cv.LINE_AA,5)
    a=shell.extract(image,C,K,t.xyz,B)
    d=np.array([.12,-.10])
    b=shell.extract(image,C,K,t.xyz-B[:,:2]@d,B)
    solved=shell.solve(a,b,STAMP)
    assert min(a.side_counts)>=15 and solved.measured==(True,True)
    np.testing.assert_allclose(solved.delta,d,atol=.024)
    assert shell.extract(np.full_like(image,180),C,K,t.xyz,B) is None
    # An old overlay is never painted on a new exposure.
    old=image.copy();s.cam=object();s.wrist.generation=4
    shell.paint(image,s,(id(s.cam),3,STAMP,b));np.testing.assert_equal(image,old)
    shell.paint(image,s,(id(s.cam),4,STAMP-1,b));np.testing.assert_equal(image,old)
    shell.paint(image,s,(id(s.cam),4,STAMP,b));assert not np.array_equal(image,old)

@pytest.mark.parametrize('flip',[False,True])
def test_opening_reprojected_once_and_supported_independently(flip):
    s,q,t,cfg,_=rendered(.15,.65,11.,flip=flip)
    B=alignment.axes(t)
    C,_=geo.camera(q,s.wrist.image.shape)
    # Printed origin of the homography differs by 0.33 mm from the
    # centroid of the real near-pair projection at this measured normal.
    H=C[:3,:3].T@np.column_stack((B[:,:2],t.xyz+B[:,1]*.33-C[:3,3]))
    xy=np.array([.12,.21])
    v=transfer(C,H,xy,t.xyz,B)
    np.testing.assert_allclose(v,[.12,.54],atol=1.e-8)
    h=PairRim()
    for j in range(3):
        stamp=STAMP+j*42_000_000
        h.observe(stamp,t,(stamp,C,H,False,(.21,2.45,(-4.,None))))
        if j<2:assert h.current(t,stamp) is None
    a=h.current(t,stamp+25_000_000)
    assert a.valid==(False,True) and a.offset_mm==pytest.approx((0.,.54))
    corrected=bind_rim(t,a,geo.tip_pose(q,cfg)[1],cfg)
    np.testing.assert_allclose((corrected.xyz-t.xyz)@B,[0.,.54,0.],atol=1.e-8)
    np.testing.assert_equal(t.points[:4],corrected.points[:4])
    opposite=geo.Target(t.points[[2,3,0,1,4]],False)
    assert h.current(opposite,stamp).offset_mm==pytest.approx((0.,-.54))
    assert h.current(t,stamp+800_000_000) is None
    assert h.current(geo.Target(t.points+[7.,0.,0.],False),stamp) is None

@pytest.mark.parametrize('bad,good,expected',[(2.,.31,[0.,.31]),(.61,.99,[.61,0.]),(np.nan,.42,[0.,.42])])
def test_one_bad_axis_does_not_poison_the_other(bad,good,expected):
    t=target()
    a=RimEstimate((bad,good),(True,True),(8.32,2.5),'both_ends_four_marks',.88,STAMP)
    c=bind_rim(t,a,geo.orientation(0.),geo.profile())
    np.testing.assert_allclose(c.registration_mm,expected)

@pytest.mark.parametrize('length,bar',[(8.34,False),(9.2,False),(16.,True)])
def test_point_surrounded_by_overlong_stripe(length,bar):
    image=np.full((320,300,3),180,'u1')
    cv.rectangle(image,(144,160-round(4*length)),(156,160+round(4*length)),(38,)*3,-1)
    c=np.float32([[72,292],[228,292],[72,28],[228,28]])
    assert linear_extension(image,c)==bar
    assert linear_extension(image,c[[2,3,0,1]])==bar

def test_direct_metal_with_dark_background_has_distinct_evidence():
    good=Contact(STAMP,920.,488.,165.,.01,.776,.031,False,False,
                 visible_metal_px=37.,sleeve_quality=.9,dark_run_px=36,tail_darkness=8.,tail_recovery=.61)
    assert visible_shank(good) and not good.seated
    for change in (dict(source='housing'),dict(separation=.55),dict(obstructed=True),
                   dict(visible_metal_px=None),dict(visible_metal_px=18.),dict(tail_recovery=.995),
                   dict(dark_run_px=13),dict(hidden=True),dict(sleeve_quality=.62)):
        assert not visible_shank(replace(good,**change))

def test_guide_reconstruction_changes_no_live_state_and_preserves_jaw_pose():
    s,_=sample(-5.4)
    obs=GuideEstimate(s.stamp,(.061,-.052),5.34,.95)
    original=s.target.center.copy()
    show=model_preview.guided_row(s,obs,.03)
    assert not show['modelLive'] and '示教' in show['modelSource']
    assert len(show['modelPose'])==27 and len(show['modelMarks'])==8
    np.testing.assert_equal(original,s.target.center)
    p=np.array(show['modelPose'])
    np.testing.assert_allclose(p[:3],[.061,-.052,-5.34],atol=1.e-6)
    np.testing.assert_allclose(p[14:17]-p[:3],s.target.basis.T@(s.pad-s.tip),atol=2.e-6)
    assert model_preview.guided_row(s,replace(obs,stamp_ns=s.stamp-1),.03) is None

