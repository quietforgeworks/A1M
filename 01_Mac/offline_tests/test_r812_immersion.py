"""In-memory calibrated wrist trajectory tests. Never access a device."""
from dataclasses import replace
from functools import lru_cache
from types import SimpleNamespace as NS
import json
import cv2 as cv
import numpy as np
import pytest

import test_rt123_flow as flow
from r1_control.usbc.geometry_usb import edge_target
from r1_control.usbc.immersion import ImmersionTracker
from r1_control.usbc.vision import Face
from r1_control.usbc.seating import contact
from r1_control.usbc.grip_pose import observe_grip


def calibrated():
    cfg=flow.profile()
    cfg['tip_mm'],cfg['tip_side_mm']=flow.grip_sample((927.5,505.),flow.SHAPE,cfg)
    return cfg


@lru_cache(maxsize=512)
def pose(depth,x):
    # Independent world position of the robot's tool, before in-grip slip.
    return np.degrees(flow.entry_pose(calibrated(),-depth,x*flow.LONG[0],x*flow.SHORT[0]))


class Rig:
    def __init__(self):
        self.cfg=calibrated()
        self.camera=object()
        self.clock=1_000_000_000
        self.generation=1
        self.model=ImmersionTracker()
        self.trace=[]

    def view(self,d,*,dx=0.,face_x=0.,face_z=0.,slip=0.,metal=None,mask=None,age=.02,rim_offset=None,
             missed=False,false_lip=False,detector=False,delay=40_000_000):
        self.clock+=delay
        q=pose(float(d),float(dx))
        p,r=flow.tip_pose(q,self.cfg)
        p=p+r[:,0]*slip
        real=d+slip+face_z
        image=flow.wrist_image(np.radians(q),-real,marks=False,metal=metal,shifted=slip>.2)
        shift=np.array([face_x,0.,face_z])
        if rim_offset is not None:shift-=r[:,1:]@rim_offset
        uv=flow.project(q,flow.MARKS+shift,flow.SHAPE)
        pair=uv[np.argsort(uv[:,1])[-2:]]
        pair=pair[np.argsort(pair[:,0])]
        for i,(u,v) in enumerate(pair):
            if mask=='marks' or (mask=='one_mark' and i==0):continue
            cv.circle(image,(round(u*16),round(v*16)),100,(29,29,29),-1,cv.LINE_AA,shift=4)
        if mask=='hand':image[380:451,780:845]=[31,47,215]
        if mask=='sleeve':image[290:510,850:1000]=158
        if mask=='blank':image.fill(168)
        frame=NS(ns=self.clock,image=image,age=age,generation=self.generation)
        held,sleeve=observe_grip(image)
        face=Face(uv,uv.mean(0),False,.51,edge=pair,measured_marks=2)
        if detector:
            from r1_control.usbc.vision import detect
            face=detect(image,None,held)
        if missed or mask in ('one_mark','marks','blank'):face=None
        seat=contact(image,face.edge,self.clock,sleeve=sleeve) if face else None
        if false_lip:held=NS(lip=np.array([928.,504.]),confidence=.99)
        s=NS(cam=self.camera,wrist=frame,seat=seat,sleeve=sleeve,held=held,face=face)
        t=edge_target(q,[face],image.shape,self.cfg) if face and face.edge is not None else None
        return s,q,t,p,r

    def consume(self,row,active=True,*,contact=False):
        shot,q,target,p,r=row
        self.latest=row
        result=self.model.update(shot,q,target,self.cfg,self.clock+20_000_000,
                                 tip=p,rotation=r,engaged=active,contact=contact)
        self.trace.append(result)
        return result

    def step(self,d,**kw):
        return self.consume(self.view(d,**kw))

    def prepare(self,detector=False):
        for _ in range(4):self.consume(self.view(-2.5,detector=detector),active=False)
        assert self.trace[-1].phase=='exposed'

    def extend(self,through=5.5,**kwargs):
        return [self.step(float(d),**kwargs) for d in np.arange(.25,through+.01,.25)]


@pytest.mark.parametrize('detector',[False,True])
def test_true_shortening_and_hidden_tip_continue_to_rim(detector):
    rig=Rig();rig.prepare(detector)
    states=rig.extend(detector=detector)
    assert any(s.phase=='entering' and s.metal_px is not None for s in states)
    assert any(s.phase=='immersed' and s.metal_px is None for s in states)
    assert states[-1].phase=='near_seat'
    assert states[-1].supported and states[-1].shortened and not states[-1].conflict
    assert states[-1].depth_mm==pytest.approx(5.5,abs=.1)
    assert abs(states[-1].optical_mm-5.5)<.2
    assert json.loads(json.dumps(states[-1].as_dict(),allow_nan=False))['phase']=='near_seat'
    assert all(not s.supported or s.shortened for s in states)


def test_two_current_marks_can_be_reobserved_without_a_lip_or_global_detector():
    rig=Rig();rig.prepare()
    rig.extend(2.)
    for d in np.arange(2.25,5.51,.25):
        state=rig.step(float(d),missed=True)
        assert state.recovered_pair
        # The tracker must never insert an artificial edge into the snapshot.
        assert rig.latest[0].seat is None and rig.latest[0].face is None
    assert state.phase=='near_seat'


@pytest.mark.parametrize('mask',['one_mark','marks','hand','sleeve','blank'])
def test_occlusion_does_not_supply_missing_geometry(mask):
    rig=Rig();rig.prepare();rig.extend(2.)
    for _ in range(4):
        state=rig.step(5.5,mask=mask,missed=True)
        assert state.phase=='occluded' and not state.recovered_pair
        assert state.depth_mm is None and not state.supported


@pytest.mark.parametrize('stale',['generation','camera','long_gap','no_reference'])
def test_new_camera_or_lost_history_cannot_borrow_prior_progress(stale):
    rig=Rig()
    if stale!='no_reference':rig.prepare();rig.extend(2.)
    if stale=='generation':rig.generation+=1
    if stale=='camera':rig.camera=object()
    if stale=='long_gap':rig.clock+=700_000_000
    for _ in range(4):
        state=rig.step(5.5,metal=5)
        assert not state.supported
        assert state.phase not in ('entering','immersed','near_seat')


@pytest.mark.parametrize('case',['old','future','duplicate','unpaired','wrong_pose','one_dot',
                                 'old_seat','zero_quality','wrong_pair','weak','nan','bad_rotation'])
def test_bad_measurements_never_extend_a_window(case):
    rig=Rig();rig.prepare()
    row=rig.view(1.)
    initial=rig.consume(row)
    if case=='duplicate':
        for _ in range(10):assert rig.consume(row) is initial
        assert not initial.shortened
        return
    shot,q,t,p,r=rig.view(1.25)
    if case=='old':shot.wrist.age=.30
    if case=='future':shot.wrist.ns+=110_000_000
    if case=='unpaired':q=None
    if case=='wrong_pose':q=q+[3.,0.,0.,0.,0.,0.,0.]
    if case=='one_dot':shot.face.measured_marks=1
    if case=='old_seat':shot.seat=replace(shot.seat,stamp=shot.wrist.ns-1)
    if case=='zero_quality':shot.seat=replace(shot.seat,sleeve_quality=0.)
    if case=='wrong_pair':shot.face.edge=shot.face.edge+[5.,-.5]
    if case=='weak':shot.face.recenter_only=True
    if case=='nan':p=np.array([0.,np.nan,0.])
    if case=='bad_rotation':r=np.eye(3)
    result=rig.consume((shot,q,t,p,r))
    assert not result.supported and result.depth_mm is None
    assert result.phase in ('occluded','unknown')


def test_a_seam_without_any_prior_shortening_is_inconclusive():
    rig=Rig();rig.prepare()
    for d in (0.,.5,1.5,2.5,3.5,4.5,5.,5.5,5.5,5.5):
        state=rig.step(d,metal=5)
        assert not state.supported and not state.shortened
        assert state.phase not in ('immersed','near_seat')


def test_static_metal_then_false_seam_is_latched_until_new_attempt():
    rig=Rig();rig.prepare()
    for d in (1.75,2.,2.25,2.5):state=rig.step(d,metal=34)
    assert state.conflict
    for _ in range(4):state=rig.step(5.5,metal=5)
    assert state.conflict and not state.supported and state.phase=='conflict'
    rig.model.clear();rig.prepare()
    assert rig.extend()[-1].phase=='near_seat'


def test_false_lip_never_causes_a_second_stroke_or_final_evidence():
    rig=Rig();rig.prepare()
    rig.extend(4.)
    for _ in range(4):state=rig.step(5.5,false_lip=True)
    assert state.tip_suspect and state.phase=='immersed'
    assert state.supported and state.depth_mm==pytest.approx(5.5,abs=.1)
    for _ in range(3):state=rig.step(5.5)
    assert state.phase=='near_seat'


@pytest.mark.parametrize('shift',[-2.,.9,3.8])
def test_joint_carrier_motion_cannot_increase_depth(shift):
    rig=Rig();rig.prepare();rig.extend(1.5)
    for d,x in zip(np.arange(1.75,5.51,.25),np.linspace(0.,shift,16)):
        state=rig.step(float(d),dx=x,face_x=x)
    assert state.common_mm==pytest.approx(abs(shift),abs=.05)
    assert state.depth_mm==pytest.approx(5.5,abs=.1)
    assert state.lateral_mm<.05 and not state.conflict and state.phase=='near_seat'


@pytest.mark.parametrize('move',[dict(dx=1.2),dict(face_x=-1.1),dict(face_z=.95),
                                 dict(dx=5.3,face_x=5.3)])
def test_motion_relative_to_the_socket_or_excessive_translation_vetoes(move):
    rig=Rig();rig.prepare();rig.extend(1.5)
    for _ in range(3):state=rig.step(2.,**move)
    assert state.conflict and not state.supported
    assert state.depth_mm<=2.01


def test_same_grip_translation_is_compensated_once():
    rig=Rig();rig.prepare();rig.extend(1.)
    for d in np.arange(1.25,5.01,.25):
        result=rig.step(float(d),slip=.5)
        assert result.depth_mm==pytest.approx(d+.5,abs=.08)
    assert result.phase=='near_seat' and not result.conflict
    assert not any(key.startswith('_') for key in rig.cfg)


def test_lift_is_recognized_without_a_visible_tip():
    rig=Rig();rig.prepare()
    assert rig.extend()[-1].phase=='near_seat'
    rig.step(5.25)
    state=rig.step(4.75)
    assert state.metal_px is None and state.phase=='lifted' and not state.supported
    assert rig.step(5.5).phase=='lifted'


@pytest.mark.parametrize('offset',[(.24,.32),(-.24,-.32),(.13,-.26),(.0,.0)])
@pytest.mark.parametrize('angle',[-3.2,0.,2.5])
def test_aperture_offset_is_subtracted_before_rotating_markers(offset,angle):
    from r1_control.usbc.seating import expected_pair
    from r1_control.usbc.plug_axis import plug_rotation
    cfg=calibrated()
    cfg.update(_plug_tilt_deg=angle,_rim_tool_yz_mm=offset)
    for d in (-3.,1.2,5.5):
        q=pose(d,0.)
        p,r=flow.tip_pose(q,cfg)
        plug=plug_rotation(r,cfg)
        hole=p-d*plug[:,0]
        center=hole-offset[0]*plug[:,1]-offset[1]*plug[:,2]
        points=np.array([center+16.5*plug[:,2]+sign*9.75*plug[:,1] for sign in (-1.,1.)])
        direct=flow.project(q,points,flow.SHAPE)
        opt=expected_pair(cfg,d,np.array([926.,472.]))
        np.testing.assert_allclose(opt[0],direct[np.argsort(direct[:,0])],atol=1.e-7,rtol=0.)


@pytest.mark.parametrize('offset',[None,[.20],[np.nan,.03],[.1,.2,.3]])
def test_bad_offset_has_no_projection(offset):
    from r1_control.usbc.seating import expected_pair
    cfg=calibrated();cfg['_rim_tool_yz_mm']=offset
    assert expected_pair(cfg,2.,np.array([926.,472.])) is None


def test_late_joint_feedback_can_pair_the_same_exposure_only_once():
    rig=Rig();rig.prepare()
    row=rig.view(.5)
    assert not rig.consume((row[0],None,*row[2:])).supported
    result=rig.consume(row)
    assert result.depth_mm==pytest.approx(.5,abs=.05)
    assert rig.consume(row) is result


def test_a_conflict_cannot_expire_into_permission():
    rig=Rig();rig.prepare()
    for _ in range(3):state=rig.step(2.2,metal=34)
    assert state.conflict
    assert rig.step(5.5,delay=900_000_000).conflict
    for _ in range(4):assert rig.step(5.5).conflict


@pytest.mark.parametrize('dy,dz',[(.22,.32),(-.24,-.31),(.18,-.23)])
@pytest.mark.parametrize('missed',[True,False])
def test_registration_moves_aperture_but_does_not_translate_real_marks(dy,dz,missed):
    from r1_control.usbc.alignment import axes
    from r1_control.usbc.shell_model import bind_rim
    rig=Rig()
    delta=np.array([dy,dz])
    row=rig.view(-2.5,rim_offset=delta)
    shot,q,t,p,r=row
    before=t.points[:4].copy()
    offset=axes(t)[:,:2].T@(r[:,1:]@delta)
    estimation=NS(confidence=.95,valid=(True,True),offset_mm=offset,source='measured',
                  stamp_ns=shot.wrist.ns)
    target=bind_rim(t,estimation,r,rig.cfg)
    np.testing.assert_allclose(target.points[:4],before)
    np.testing.assert_allclose(target.xyz,flow.SOCKET,atol=.01)
    np.testing.assert_allclose(rig.cfg['_rim_tool_yz_mm'],delta,atol=.001)
    for _ in range(4):rig.consume(rig.view(-2.5,rim_offset=delta),active=False)
    states=rig.extend(rim_offset=delta,missed=missed)
    assert states[-1].phase=='near_seat'
    assert states[-1].recovered_pair==missed
    assert abs(states[-1].optical_mm-5.5)<.12
    assert max(s.lateral_mm for s in states)<.06


@pytest.mark.parametrize('invalid',['pose','camera','occlusion','one_mark','stale'])
def test_shared_motion_credit_is_revoked_on_unpaired_exposure(invalid):
    from r1_control.usbc.coupled import MovingSocket
    from r1_control.usbc.alignment import axes
    rig=Rig()
    shot,q,t,p,r=rig.view(-2.5)
    n=axes(t)[:,2]
    job=NS(engaged=True,baseline=(p,r,t.xyz,t.angle,n),d=NS(cam=rig.camera),tr=NS(latest=shot),
           cfg=rig.cfg,corrected_tip=lambda x,r:x,grip_ready=lambda:True,log=lambda *a,**k:None,
           stroke_reference={'ratio':shot.seat.separation,'span':shot.seat.span})
    carrier=MovingSocket(job)
    for d,move in ((1.25,.55),(1.5,.80)):
        s,q,_,p,_=rig.view(d,dx=move,face_x=move)
        s.live=lambda:True
        job.tr.latest=s;job.exposure_pose=lambda stamp:q
        carrier.observe(job,rig.clock+20_000_000)
    assert carrier.active and carrier.residual(p,n)<.05
    s,q,_,p,_=rig.view(1.75,dx=.81,face_x=.81)
    s.live=lambda:True
    job.tr.latest=s
    if invalid=='pose':job.exposure_pose=lambda stamp:None
    if invalid=='camera':s.cam=object()
    if invalid=='occlusion':s.seat=replace(s.seat,obstructed=True)
    if invalid=='one_mark':s.face.measured_marks=1
    age=150_000_000 if invalid=='stale' else 20_000_000
    carrier.observe(job,rig.clock+age)
    assert carrier.residual(p,n) is None
