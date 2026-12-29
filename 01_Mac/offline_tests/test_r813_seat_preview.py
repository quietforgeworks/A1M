"""Independent IK reprojection at final depth, and no-permit tests."""
from dataclasses import replace
from types import SimpleNamespace as NS
import numpy as np
import pytest
from scipy.spatial.transform import Rotation
import test_rt123_flow as flow
from r1_control.usbc.geometry_usb import Target,project,tip_pose,tool_offset
from r1_control.usbc.alignment import axes
from r1_control.usbc.seating import Contact
from r1_control.usbc.seat_preview import future_side
from transfer import OBS


def ik(tip,r,cfg):
    q,err=flow.ik(tip-r@tool_offset(cfg),r,np.radians(flow.SEED),bias=OBS,reg=.18,margin=2.65)
    assert err<.001
    return np.degrees(q)


def physical_marks(q,points):
    pix=project(q,points,flow.SHAPE)
    lower=pix[np.argsort(pix[:,1])[-2:]]
    return lower[np.argsort(lower[:,0])]


def fixture(a=-.18,b=-.26,g=4.95,angle=0.,eccentric=False):
    cfg=flow.profile()
    cfg['tip_mm'],cfg['tip_side_mm']=flow.grip_sample((927.5,505.),flow.SHAPE,cfg)
    rotation=Rotation.from_rotvec(np.radians([angle,-angle*.36,0.])).as_matrix()
    R=rotation@flow.ROTATION
    marker_center=flow.SOCKET.copy()
    nominal=marker_center+R[:,1]*.16-R[:,2]*.22 if eccentric else marker_center
    marks=marker_center+(flow.MARKS-marker_center)@rotation.T
    t=Target(np.vstack((marks,nominal)),False)
    B=axes(t)
    desired=nominal+B@[a,b,g]
    q=ik(desired,R,cfg)
    p,r=tip_pose(q,cfg)
    pair=physical_marks(q,marks)
    d=pair[1]-pair[0]
    span=np.linalg.norm(d)
    center=np.array([926.,471.5])
    v=pair.mean(0)-center
    seat=Contact(1_000_000_000,*center,span,v@d/span**2,v@[-d[1],d[0]]/span**2,
                 .19,False,False,visible_metal_px=34.,sleeve_quality=.94)
    samples=[replace(seat,stamp=seat.stamp-i*40_000_000) for i in (2,1)]+[seat]
    camera=object()
    frame=NS(ns=seat.stamp,image=NS(shape=flow.SHAPE))
    shot=NS(wrist=frame,cam=camera,seat=seat,live=lambda:True,
            face=NS(edge=pair,measured_marks=2,recenter_only=False))
    job=NS(cfg=cfg,tr=NS(latest=shot),d=NS(cam=camera),free_observation=lambda:True,
           exposure_pose=lambda stamp:q,grip_ready=lambda:True,
           edge_mode=True,seats=NS(samples=samples))
    return job,t,p,r,seat.stamp+65_000_000


@pytest.mark.parametrize('angle',[-4.,0.,3.])
@pytest.mark.parametrize('eccentric',[True,False])
@pytest.mark.parametrize('a,b,g',[(-.12,-.25,4.8),(.30,.13,4.4),(-.32,-.30,5.5)])
def test_observed_pair_prediction_matches_independent_final_ik(angle,eccentric,a,b,g):
    job,t,p,r,now=fixture(a,b,g,angle,eccentric)
    result=future_side(job,t,p,r,now)
    assert result is not None
    B=axes(t)
    # Solve for the actual robot at both hypothetical endpoints from scratch.
    for k,fraction in enumerate((0.,.85)):
        final=t.xyz+B@np.array([(1.-fraction)*a,(1.-fraction)*b,-job.cfg['seat_depth_mm']])
        q_end=ik(final,r,job.cfg)
        pair=physical_marks(q_end,t.points[:4])
        v=pair[1]-pair[0]
        expected=(pair.mean(0)-[926.,471.5])@v/(v@v)
        assert result[k]==pytest.approx(expected,abs=2.e-5)


@pytest.mark.parametrize('failure',['one','hidden','coarse','dropped','different_camera','unpaired',
    'unknown_grip','expired','changed_pose','shifted','wrong_identity','blocked','moving','unsynced',
    'bad_angle','metal_obscured','without_pair','weak','nan','too_close','housing','bad_quality'])
def test_only_current_physical_frames_can_request_correction(failure):
    job,t,p,r,now=fixture()
    shot=job.tr.latest
    if failure=='one':job.seats.samples=job.seats.samples[-1:]
    if failure=='hidden':job.seats.samples[0]=replace(job.seats.samples[0],hidden=True)
    if failure=='coarse':shot.face.recenter_only=True
    if failure=='dropped':shot.live=lambda:False
    if failure=='different_camera':shot.cam=object()
    if failure=='unpaired':job.exposure_pose=lambda stamp:None
    if failure=='unknown_grip':job.grip_ready=lambda:False
    if failure=='expired':now+=200_000_000
    if failure=='changed_pose':p=p+np.array([.25,0.,0.])
    if failure=='shifted':shot.face.edge=shot.face.edge+np.array([4.,7.])
    if failure=='wrong_identity':shot.seat=replace(shot.seat)
    if failure=='blocked':job.free_observation=lambda:False
    if failure=='moving':job.seats.samples[1]=replace(job.seats.samples[1],shoulder=476.)
    if failure=='unsynced':shot.wrist.ns-=10_000_000
    if failure=='bad_angle':job.cfg['_plug_tilt_deg']=1.4
    if failure=='metal_obscured':job.seats.samples[0]=replace(job.seats.samples[0],obstructed=True)
    if failure=='without_pair':shot.face.measured_marks=1
    if failure=='weak':job.seats.samples[1]=replace(job.seats.samples[1],sleeve_quality=.25)
    if failure=='housing':job.seats.samples[1]=replace(job.seats.samples[1],source='housing')
    if failure=='bad_quality':job.seats.samples[1]=replace(job.seats.samples[1],sleeve_quality=np.nan)
    if failure=='nan':r=r.copy();r[0,1]=np.nan
    if failure=='too_close':job,t,p,r,now=fixture(g=2.25)
    assert future_side(job,t,p,r,now) is None


def test_preview_is_read_only_even_if_it_predicts_a_large_residual():
    job,t,p,r,now=fixture(a=.18,b=.26)
    original=tuple(job.seats.samples);before=t.points.copy();cfg=job.cfg.copy()
    straight,corrected=future_side(job,t,p,r,now)
    assert abs(straight)>abs(corrected)
    np.testing.assert_array_equal(t.points,before)
    assert all(x is y for x,y in zip(original,job.seats.samples))
    assert job.cfg==cfg and not hasattr(job,'axis_eligible')
