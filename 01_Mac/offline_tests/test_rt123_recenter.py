"""No-device edge-recentering tests using calibrated camera rays and MoveL."""
from types import SimpleNamespace as NS
from unittest.mock import Mock
import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from r1_control.usbc.geometry_usb import camera,tip_pose,profile,project,Target
from r1_control.usbc.cartesian import plan,Unreachable
from r1_control.usbc.recenter import aim_options,direction,recenter_if_needed
from r1_control.usbc.vision import Face,classify_face

Q=np.array([18,108,10,95,-82,-5,-77.])
SHAPE=(1080,1920,3)


def scene(pixel=(1640.,500.)):
    cfg=profile()
    p,r=tip_pose(Q,cfg)
    px=np.array(pixel)
    corners=px+np.array([[-38.,70],[38.,70],[-38.,-70],[38.,-70]])
    f=classify_face(Face(corners,px,True,.18),SHAPE)
    j=NS(arm=Mock(),cfg=cfg,occupied=False,engaged=False,contact_sent=False,finishing=False,
        near=False,hold_for_contact=False,contact_start=None,baseline=None,fit=Mock(),tr=NS(),
        target=object(),log=Mock(),status=Mock(),progress=Mock())
    shot=NS(wrist=NS(ns=10**9,image=NS(shape=SHAPE),age=.01),face=f)
    return j,shot,p,r


def test_only_two_distinct_consistent_views_can_authorize_recenter():
    j,s,p,r=scene()
    assert s.face.recenter_only and Target.observe(Q,s.face,SHAPE,j.cfg) is None
    assert recenter_if_needed(j,s,Q,p,r)
    assert recenter_if_needed(j,s,Q,p,r)
    j.arm.go.assert_not_called()
    s.wrist.ns+=40_000_000
    assert recenter_if_needed(j,s,Q,p,r)
    j.arm.go.assert_called_once()
    assert not j.target and not j.tr.prediction and not j.seats.samples
    assert j.entry_stamp is None and j.approach_sample is None
    for _,pt,rot,transit in j.arm.go.call_args.kwargs['options']:
        assert not transit
        assert pt[2]>=p[2]-1.e-7
        assert Rotation.from_matrix(rot@r.T).magnitude()<=np.deg2rad(12.)+1.e-9


@pytest.mark.parametrize("condition",["near","engaged","contact_sent","hold_for_contact",
                                     "finishing","occupied","contact_start","baseline"])
def test_weak_evidence_does_not_move_a_near_or_engaged_tip(condition):
    j,s,p,r=scene()
    setattr(j,condition,True)
    for _ in range(3):
        assert not recenter_if_needed(j,s,Q,p,r)
        s.wrist.ns+=45_000_000
    j.arm.go.assert_not_called()


@pytest.mark.parametrize("invalid",["confidence","stale","future","marks","unpaired","height","bad_position"])
def test_rejects_untrusted_bearing_or_missing_pose(invalid):
    j,s,p,r=scene()
    q=Q
    if invalid=="confidence":s.face.confidence=float("nan")
    if invalid=="stale":s.wrist.age=.23
    if invalid=="future":s.wrist.age=-.1
    if invalid=="marks":s.face.measured_marks=2
    if invalid=="unpaired":q=None
    if invalid=="height":p[2]=j.cfg['face_z_mm']+32.
    if invalid=="bad_position":p[0]+=1.
    for _ in range(3):
        recenter_if_needed(j,s,q,p,r)
        s.wrist.ns+=50_000_000
    j.arm.go.assert_not_called()


def test_jump_in_location_invalidates_the_first_sighting():
    j,s,p,r=scene()
    recenter_if_needed(j,s,Q,p,r)
    s.wrist.ns+=40_000_000;s.face.center[0]+=52.
    recenter_if_needed(j,s,Q,p,r)
    j.arm.go.assert_not_called()


@pytest.mark.parametrize("pixel",[(1530.,644.),(347.,579.),(1638.,459.),(260.,571.)])
def test_real_robotune_movels_bring_the_projected_target_inward(pixel):
    j,s,p,r=scene(pixel)
    C,K=camera(Q,SHAPE)
    bearing,rd=direction(s.face.center,SHAPE)
    ray=C[:3,:3]@bearing
    assert ray[2]<-.25
    world=C[:3,3]+ray*((j.cfg["face_z_mm"]-C[2,3])/ray[2])
    before=project(Q,[world],SHAPE)[0]
    assert np.linalg.norm(before-s.face.center)<.1
    for _,pt,rot,transit in aim_options(Q,p,r,s.face,j.cfg,SHAPE):
        try:route=plan(Q,Q,pt,rot,j.cfg,.2352,transit)
        except Unreachable:continue
        assert route.kind=="MoveL"
        assert route.lowest_tip>=p[2]-.04
        after=project(np.degrees(route.goal),[world],SHAPE)[0]
        assert np.linalg.norm(after-K[:2,2])<np.linalg.norm(before-K[:2,2])-5.
        break
    else:pytest.fail("no admissible MoveL")


def test_nonmetric_extreme_edge_has_a_level_fallback_and_no_depth_estimate():
    j,s,p,r=scene((1810.,567.))
    assert s.face.recenter_only
    ray,rd=direction(s.face.center,SHAPE)
    assert rd>1.1 and np.isclose(np.linalg.norm(ray[:2]),ray[2])
    opts=aim_options(Q,p,r,s.face,j.cfg,SHAPE)
    translations=[pt for _,pt,rot,_ in opts if np.allclose(rot,r)]
    assert translations and all(abs(pt[2]-p[2])<1.e-8 and np.linalg.norm(pt-p)<=24.01 for pt in translations)


def test_recenter_does_not_retry_an_infeasible_route_forever():
    j,s,p,r=scene()
    j.arm.go.side_effect=Unreachable("joint")
    for _ in range(6):
        recenter_if_needed(j,s,Q,p,r)
        s.wrist.ns+=35_000_000
    assert j.arm.go.call_count==1
    assert j.center_attempts==5
    assert j.target is None and not j.seats.samples


def test_centered_image_never_commands_recenter():
    j,s,p,r=scene((933.,551.))
    assert not recenter_if_needed(j,s,Q,p,r)
    j.arm.go.assert_not_called()
