"""Offline observation handoff only. No driver, camera, or motion command."""
from collections import deque
from threading import Event
from types import SimpleNamespace as NS
from unittest.mock import Mock
import pytest
import numpy as np

from r1_control.usbc import scene_transfer as transfer,free_entry
from r1_control.usbc.cartesian_guidance import controller
from r1_control.usbc.fixed_grip import FixedGrip
from r1_control.usbc.geometry_usb import Target
from test_r832_transfer import packet,setup_job

NOW=1_300_000_000
U=np.array([0.,0.,1.])

def target(x=63.,y=-332.,z=76.):
    p=np.array([x,y,z],float)
    return Target(p+np.array([[-16.5,-9.75,0.],[-16.5,9.75,0.],[16.5,-9.75,0.],[16.5,9.75,0.],[0,0,0]]),False)

class Metal:
    confidence=.92
    def __getitem__(self,k):return np.array([905.,521.])


def fixture(monkeypatch,*,pending=True):
    j=setup_job()
    j.d.active_action='usbInsert';j.d.kind='manual';j.d.cancel=Event();j.d.stop=Event()
    j.single_stroke=j.near=True
    j.target=target(68.)
    j.engaged=j.recheck_before_rim=pending
    j._scene_recheck_ns=1_100_000_000 if pending else None
    j.contact_sent=j.hold_for_contact=j.axial_latched=j.crossed_rim=False
    j.stroke_stage=0;j.contact_start=None
    j.corrected_tip=lambda p,r:p
    j.history=deque([1])
    j.motion_frames.append('old')
    j.baseline=(j.pose()[1],np.eye(3),j.target.xyz,0.,U) if pending else None
    j.air_break_kind='lateral' if pending else None
    j.free_observation=lambda:not j.engaged
    j.grip_ready=lambda:True
    j.exposure_pose=lambda ns:np.zeros(7)
    j.check_held=Mock()
    j.arm.read.return_value=dict(joints=[dict(dq_rad_s=0.) for _ in range(7)],
        motion_active=False,cartesian_trajectory_active=False,j2_blocked=False,
        gripper=dict(active=True,mode=1,opening=.031,goal_opening=0.,tau_nm=-.48))
    j.fixed_grip=FixedGrip(j.d.cam,1,.031,(151.,-.1,3.08),0.,700_000_000)
    j.free_bias=np.zeros(7)
    j.tr.prediction='old'
    j._blocked_view={'xy':[11,22]}
    j.cfg['_live_face']=j.target.xyz.copy()
    motion=controller(j)
    motion.previous_residual=motion.visual_goal=np.array([4.,5.,6.])
    motion.planar_shift=np.array([1.,2.,0.])
    motion.deadline=91.;motion.height_receipt=4.
    motion.near_rim_trim_pending=True
    shots=[packet(j.d.cam,1_200_000_000+i*40_000_000) for i in range(3)]
    image=np.full((1080,1920,3),158,np.uint8)
    for s in shots:
        s.wrist.image=image
        s.held=Metal()
        s.sleeve=NS(shoulder_observed=True,confidence=.92,shoulder=np.array([905.,489.]),
                    top=np.array([903.,373.]),width_px=38.)
        s.seat=NS(stamp=s.wrist.ns,hidden=False,seated=False,obstructed=False,entering=False)
        s.face.edge=np.array([[832.,629.],[984.,629.]])
    j.tr.latest=shots[-1]
    monkeypatch.setattr(transfer,'fresh_lip',lambda s,c:NS(center_xy_mm=np.array([151.,-.1])))
    monkeypatch.setattr(transfer,'StrokeMonitor',lambda *a:NS(stationary_bias=lambda:None))
    check=Mock(return_value=True)
    monkeypatch.setattr(free_entry,'unloaded',check)
    monkeypatch.setattr('r1_control.usbc.geometry_usb.edge_target',lambda q,faces,shape,cfg,raw:
        target(63.+getattr(faces[0],'dx',0.)) if raw and '_live_face' not in cfg else None)
    return j,shots,check


@pytest.mark.parametrize('pending',[True,False])
def test_updated_target_requires_another_alignment_window(monkeypatch,pending):
    j,shots,unloaded=fixture(monkeypatch,pending=pending)
    grip=j.fixed_grip
    assert transfer.relocated(j,shots,NOW)
    if pending:unloaded.assert_called_once_with(j,1.3,force=True)
    else:unloaded.assert_not_called()
    assert j.target is not None and np.linalg.norm(j.target.xyz-target().xyz)<1.e-8
    assert j.fixed_grip is grip and j.tr.prediction is None
    assert j._scene_recheck_ns is None and not j.motion_frames
    assert j._blocked_view is None and j.scene_registration.anchor is None
    assert j.reset_models.called and j.fit.clear.called and j.progress.clear.called
    assert controller(j).previous_residual is None and controller(j).visual_goal is None
    assert controller(j).deadline is None and controller(j).height_receipt is None
    assert not controller(j).near_rim_trim_pending and not controller(j).planar_shift.any()
    assert not j.confirmed_approach and j.baseline is None
    j.arm.go.assert_not_called();j.reacquire.assert_not_called()
    assert not transfer.reacquired(j,shots,NOW)


def test_returns_to_same_port_after_hand_moves_away(monkeypatch):
    j,shots,_=fixture(monkeypatch,pending=False)
    j.target=target()
    assert not transfer.reacquired(j,shots,NOW)
    hand=packet(j.d.cam,1_150_000_000)
    hand.contact_occluded=True
    assert transfer.reacquired(j,[hand],1_170_000_000)
    assert j.tr.prediction is None and not j.reset_models.called
    assert transfer.relocated(j,shots,NOW)
    assert j._manual_lost_ns is None and j.reset_models.called
    j.arm.go.assert_not_called();j.reacquire.assert_not_called()


@pytest.mark.parametrize('case',['cancel','stop','idle','pause','bad_owner','other_task','ai','block',
    'force','busy','stale','duplicate','two','generation','old_view','other_camera','switch','pressed',
    'recheck_contact','captured','partial','entered','covered','hand','wrist_skin','global_skin','lost',
    'missing_lip','invalidated','unknown','reverse','ghost','prediction','jump','low','command','late_pause'])
def test_no_relock_from_non_authoritative_data(monkeypatch,case):
    j,shots,unloaded=fixture(monkeypatch)
    old=j.target
    if case in ('cancel','stop'):getattr(j.d,case).set()
    if case=='idle':j.d.active_action=''
    if case=='pause':j.d.paused=True
    if case=='bad_owner':j.d.kind='paused'
    if case=='other_task':j.d.active_action='usbRemove'
    if case=='ai':j.d.pending_ai=True
    if case=='block':j.d.block=True
    if case=='force':unloaded.return_value=False
    if case=='busy':j.arm.read.return_value['motion_active']=True
    if case=='stale':shots[-1].live=lambda:False
    if case=='duplicate':shots[1].wrist.ns=shots[0].wrist.ns
    if case=='two':shots=shots[1:]
    if case=='generation':shots[1].wrist.generation+=1
    if case=='old_view':j._scene_recheck_ns=shots[1].wrist.ns
    if case=='other_camera':shots[-1].cam=object()
    if case=='switch':j.tr.latest=NS(cam=object())
    if case=='pressed':j.contact_sent=True
    if case=='recheck_contact':j.hold_for_contact=True
    if case=='captured':j.axial_latched=True
    if case=='partial':j.partial_baseline=(0.,)
    if case=='entered':shots[1].seat.entering=True
    if case=='covered':shots[-1].seat.hidden=True
    if case=='hand':shots[-1].contact_occluded=True
    if case=='wrist_skin':shots[-1].wrist.image[460:535,880:935]=(62,113,180)
    if case=='global_skin':shots[-1].scene.image[353:385,405:445]=(62,113,180)
    if case=='lost':j.arm.read.return_value['gripper']['opening']=.21
    if case=='missing_lip':shots[-1].held=None
    if case=='invalidated':j.grip_reseat_required=True
    if case=='unknown':j.grip_ready=lambda:False
    if case=='reverse':j.air_break_kind='load'
    if case=='ghost':shots[0].face.housing=object()
    if case=='prediction':shots[-1].face.predicted=True
    if case=='jump':shots[0].face.dx=4.
    if case=='low':j.pose=lambda:(np.zeros(7),target().xyz+2.2*U,np.eye(3))
    if case=='command':j.arm.commanded_tip.return_value=target().xyz+2.2*U
    if case=='late_pause':j.arm.poll.side_effect=j.d.cancel.set
    transfer.relocated(j,shots,NOW)
    assert j.target is old and j._scene_recheck_ns is not None
    assert not j.reset_models.called and j.tr.prediction is None
    j.arm.go.assert_not_called();j.reacquire.assert_not_called()

