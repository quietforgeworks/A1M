"""Calibrated synthetic motion. A visual candidate has no release authority."""
from types import SimpleNamespace as NS
from dataclasses import replace
from unittest.mock import Mock
from functools import lru_cache
import cv2 as cv
import numpy as np
import pytest
import test_rt123_flow as flow
from r1_control.usbc.geometry_usb import Target
from r1_control.usbc.seating import contact,SeatHistory
from r1_control.usbc.demonstrated_seat import SeatTrack,release_ok


def config():
    cfg=flow.profile()
    cfg.update(tip_mm=156.57,tip_side_mm=2.15,tip_cross_mm=6.92,
               _grasp_model=True,_grasp_blend=1.)
    return cfg


@lru_cache(maxsize=64)
def location(depth):
    cfg=config()
    q=np.degrees(flow.entry_pose(cfg,-depth,0.,0.))
    p,r=flow.tip_pose(q,cfg)
    markers=flow.project(q,flow.MARKS,flow.SHAPE)
    edge=markers[np.argsort(markers[:,1])[-2:]]
    return q,p,r,edge[np.argsort(edge[:,0])]


class Scene:
    def __init__(self):
        self.cfg=config()
        self.camera=object()
        self.target=Target(np.vstack((flow.MARKS,flow.SOCKET)),False)
        self.clock=1_000_000_000
        self.tracker=SeatTrack()
        self.history=SeatHistory()
        self.pose={}
        self.results=[]

    def tick(self,d,*,mode='',active=True):
        self.clock+=40_000_000
        stamp=self.clock
        q,p,r,edge=location(d)
        self.pose[stamp]=q
        image=np.full(flow.SHAPE,160,np.uint8)
        image[429:528,922:963]=218
        width=max(5,round(32.*(1.-max(0.,d)/5.5)))
        if mode=='false_seam':width=32 if d<5.3 else 5
        if mode=='early_hide':width=5
        if mode=='fixed_metal':width=32
        image[528:528+width,933:952]=47
        if mode=='obstructed':image[370:430,795:865]=[0,0,204]
        sleeve=NS(shoulder_observed=True,bright_transition=False,
                  confidence=.95,image_tilt_deg=0.,shoulder=np.array([942.,528.]))
        if mode.startswith('finger'):
            sleeve.confidence=.74
            sleeve.top=np.array([942.,430.])
            sleeve.jaw_left_px=np.array([894.,450.])
            sleeve.jaw_right_px=np.array([990.,450.])
            sleeve.jaw_center_px=np.array([942.,450.])
            sleeve.jaw_confidence=.91;sleeve.width_px=42.;sleeve.wall_rms_px=.24;sleeve.support=12
            if mode=='finger_low':sleeve.jaw_confidence=.67
            if mode=='finger_missing':sleeve.jaw_right_px=None
            if mode=='finger_short':sleeve.support=7
            if mode=='finger_moved' and d>=5.:
                for key in ('jaw_center_px','jaw_left_px','jaw_right_px'):getattr(sleeve,key)[1]+=2.7
        seat=contact(image,edge,stamp,sleeve=sleeve)
        assert seat is not None
        shot=NS(cam=self.camera,wrist=NS(ns=stamp,age=.02,image=image,generation=1),
                face=NS(edge=edge,measured_marks=2,recenter_only=False),seat=seat,
                sleeve=sleeve,held=None if width<=12 else object(),live=lambda:True)
        if mode=='housing':shot.seat=replace(seat,source='housing')
        if mode=='missing':shot.face=None
        if mode=='fake_lip':shot.held=object()
        self.last=shot
        self.history.add(shot.seat)
        state=self.tracker.update(shot,self.target,p,r,self.cfg,stamp+25_000_000,active=active)
        self.results.append(state)
        return state

    def approach(self):
        for _ in range(4):self.tick(-2.5,active=False)
        self.onset=self.clock*1.e-9+.001

    def insert(self,mode=''):
        self.approach()
        for d in np.arange(-2.25,5.51,.25):self.tick(float(d),mode=mode)
        self.end=self.clock+1_000_000
        self.history.samples.clear()
        for _ in range(4):result=self.tick(5.5,mode=mode)
        return result

    def job(self):
        q,p,r,_=location(-2.5)
        static=dict(motion_active=False,joints=[dict(dq_rad_s=0.) for _ in range(7)])
        return NS(seat_track=self.tracker,seat_estimate=self.tracker.state,
            seats=self.history,cfg=self.cfg,engaged=True,contact_sent=False,edge_mode=True,
            stroke_stage=2,grip_ready=lambda:True,slip_tracker=object(),frozen_slip=np.zeros(2),
            slip_mm=np.zeros(2),grip_slip=NS(status='stable',stamp_ns=self.clock,confidence=.94,
                                            rotation_deg=0.,opening_delta=0.),
            effort=NS(error=None,onset=self.onset),last_effort=dict(status='measured',samples=100,
                max_gap_ms=11.,peak_nm=.20,tail_nm=.03,axial_travel_mm=8.),
            baseline=(p,r,self.target.xyz.copy(),self.target.angle,np.array([0.,0.,1.])),
            after_stroke_ns=self.end,tr=NS(latest=self.last),d=NS(cam=self.camera),
            exposure_pose=self.pose.get,target=self.target,arm=NS(read=lambda:static),
            check_held=Mock(),log=Mock())


def test_only_real_motion_and_clearance_can_confirm_the_longer_grip():
    scene=Scene();result=scene.insert()
    assert any(s.phase=='entering' for s in scene.results)
    assert any(s.phase=='captured' for s in scene.results)
    assert result.phase=='seated' and result.complete and result.shortened
    assert result.depth_mm==pytest.approx(5.5,abs=.001)
    job=scene.job();now=scene.clock+25_000_000
    assert not any(s.seated for s in job.seats.samples)
    assert not job.seats.seated_frames(now)
    assert release_ok(job,now)
    assert job.seats.seated_frames(now)
    assert not job.seats.seated_frames(now+100_000_000)
    assert not release_ok(job,now+200_000_000)
    job.check_held.assert_called_once()


@pytest.mark.parametrize('mode',['false_seam','fixed_metal','early_hide','obstructed','housing','missing','fake_lip'])
def test_spurious_inputs_never_complete(mode):
    scene=Scene()
    state=scene.insert(mode)
    assert not state.complete
    assert not release_ok(scene.job(),scene.clock+25_000_000)


@pytest.mark.parametrize('failure',['high_load','peak','overload','uncertain','slip','motion','camera',
    'wrong_pair','one_mark','wrong_pose','lost_reference','old','missing_history','partial','overtravel',
    'follow','shift','stale_sensor','reset','false_contact','lost_grip','not_engaged','held','torque_error'])
def test_independent_vetoes_survive_visual_completion(failure):
    scene=Scene();assert scene.insert().complete
    j=scene.job();now=scene.clock+25_000_000
    if failure=='high_load':j.last_effort['tail_nm']=.34
    if failure=='peak':j.last_effort['peak_nm']=.92
    if failure=='overload':j.last_effort['load_break']=dict(drop_nm=.35)
    if failure=='uncertain':j.grip_slip.confidence=.60
    if failure=='slip':j.slip_mm[0]=.60
    if failure=='motion':j.arm.read=lambda:dict(motion_active=True,joints=[])
    if failure=='camera':j.d.cam=object()
    if failure=='wrong_pair':j.tr.latest.face.edge=j.tr.latest.face.edge+[6.,5.]
    if failure=='one_mark':j.tr.latest.face.measured_marks=1
    if failure=='wrong_pose':j.exposure_pose=lambda ns:location(3.5)[0]
    if failure=='lost_reference':j.baseline=None
    if failure=='old':now+=400_000_000
    if failure=='missing_history':j.seats.exposures.clear()
    if failure=='partial':j.last_effort['axial_travel_mm']=6.5
    if failure=='overtravel':j.last_effort['axial_travel_mm']=9.5
    if failure=='follow':j.coupled_shift=np.array([0.,1.,0.])
    if failure=='shift':j.target.xyz[2]+=.3
    if failure=='stale_sensor':j.last_effort['max_gap_ms']=80.
    if failure=='reset':j.seat_track.clear()
    if failure=='false_contact':j.seats.samples[-1]=replace(j.seats.samples[-1],visible_metal_px=14.)
    if failure=='lost_grip':j.grip_ready=lambda:False
    if failure=='not_engaged':j.engaged=False
    if failure=='held':j.tr.latest.held=object()
    if failure=='torque_error':j.effort.error='stale'
    assert not release_ok(j,now)
    assert not j.seats.seated_frames(now)


def test_lift_and_reexposure_never_keep_a_completed_state():
    scene=Scene();assert scene.insert().complete
    for d in (5.,4.,3.,2.,1.):state=scene.tick(d)
    assert state.phase=='conflict' and not state.complete


def test_one_image_cannot_be_counted_three_times():
    scene=Scene();scene.approach()
    for d in np.arange(-2.,4.,.25):scene.tick(d)
    first=scene.tick(5.5)
    _,p,r,_=location(5.5)
    for _ in range(5):
        assert scene.tracker.update(scene.last,scene.target,p,r,scene.cfg,
                                    scene.clock+40_000_000,active=True) is first
    assert not first.complete


@pytest.mark.parametrize('case',['valid','low','missing','short','moved','stale','unknown','shift','initial',
                                 'slip','wrist','torque','unregistered','low_grip'])
def test_fractional_sleeve_support_needs_the_whole_mechanical_chain(case):
    scene=Scene()
    result=scene.insert('finger_'+case)
    assert result.complete and result.confidence==pytest.approx(.74)
    j=scene.job()
    j.cfg['_grasp_shoulder']=[942.,528.]
    j.grip_slip.confidence=.74
    j.slip_tracker=NS(registration_stamp_ns=scene.clock,registered_shoulder_px=np.array([942.,528.]))
    if case=='stale':j.slip_tracker.registration_stamp_ns-=1
    if case=='unknown':j.slip_tracker.registered_shoulder_px=None
    if case=='shift':j.slip_tracker.registered_shoulder_px[1]+=2.
    if case=='initial':j.cfg['_grasp_blend']=.4
    if case=='slip':j.slip_mm[1]=.12
    if case=='wrist':j.tr.latest.wrist.ns-=1
    if case=='torque':j.last_effort['peak_nm']=.72
    if case=='unregistered':j.cfg['_grasp_model']=False
    if case=='low_grip':j.grip_slip.confidence=.60
    assert bool(release_ok(j,scene.clock+25_000_000))==(case=='valid')
