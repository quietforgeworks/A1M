"""In-memory handoff tests. No device acquisition or controller execution."""
from dataclasses import replace
from types import SimpleNamespace as NS

import numpy as np
import pytest

from r1_control.usbc import regrip_reference as rr
from r1_control.usbc import geometry_usb as geo
from r1_control.usbc.grasp_reference import GraspReference
from r1_control.usbc.removal import PullReading
from r1_control.usbc.slip import Slip

MS = 1_000_000
T = 10_000 * MS
SHAPE = (1080, 1920, 3)
Q = np.array([5.66555, 112.47386, 12.04336, 87.69017, -95.44948, 27.67972, -63.99839])
HIGH = np.array([4.34324, 111.29080, 11.05633, 100.97437, -89.86128, 29.04483, -79.61704])
LIP = np.array([933.43, 520.21])


def state(t, q=None):
    if q is None:q=Q if t<T+1000*MS else HIGH
    g = dict(opening=.0307, goal_opening=0., speed_percent=100, dq_rad_s=0.,
             active=True, mode=1, tau_nm=-.5, stamp_ns=t)
    return dict(gripper=g, joints=[dict(q_rad=a, dq_rad_s=0., stamp_ns=t) for a in np.radians(q)],
                motion_active=False, cartesian_trajectory_active=False, connected=True)


def slip(t):
    return Slip('stable', .02, .01, .95, .02, .0001, t, 'sleeve')


def shot(d, t, lip=LIP):
    sleeve = NS(top=np.array([932.35, 378.17]), shoulder=np.array([933., 488.12]),
                shoulder_observed=True, confidence=.95, bright_transition=False, width_px=33.91,
                tilt_deg=.01, jaw_left_px=None, jaw_right_px=None, jaw_confidence=0.)
    frame = NS(ns=t, generation=7, age=.06, image=NS(shape=SHAPE))
    metal = NS(stamp_ns=t, source='metal_lip', lip_px=lip.copy(), confidence=.90, support=13)
    return NS(cam=d.cam, wrist=frame, face=NS(measured_marks=2, edge=np.zeros((2, 2))),
              held=NS(compact=False), sleeve=sleeve, seat=None, metal=metal)


def fixture(monkeypatch):
    monkeypatch.setattr(rr, 'measure_lip', lambda s, cfg: s.metal)
    d = NS(cam=NS(epoch=2), arm=NS(_rt=object()), usb=NS(latest=None), revision=3)
    cfg = geo.profile()
    z = 4.10
    v = rr._centres(LIP, SHAPE, dict(cfg, tip_cross_mm=z))[0]
    cfg.update(tip_mm=v[0]+.12, tip_side_mm=v[1]-.03, tip_cross_mm=z)
    p, R = geo.tip_pose(Q, cfg)
    n = -R[:, 0]
    center = p + n*cfg['seat_depth_mm']
    panel = np.array([center+R[:, 1]*b+R[:, 2]*a
                      for a in (16.5, -16.5) for b in (-9.75, 9.75)])
    corners = geo.project(Q, panel, SHAPE)
    C, _ = geo.camera(Q, SHAPE)
    post_points = (np.vstack([panel, center])-C[:3, 3]) @ C[:3, :3]
    s = shot(d, T - 500*MS)
    s.face = NS(plugged=True, measured_marks=4, confidence=.94, post_error_px=.03,
                corners=corners, post_points=post_points, post_axis=C[:3, :3].T@n, edge=corners[:2])
    logs = []
    trace = NS(error=None, pose_at=lambda t: (Q if t<T+1000*MS else HIGH).copy())
    job = NS(d=d, tr=d.usb, cfg=cfg, n=n, closed=True, engaged=True, remove=True, target=NS(xyz=center),
             effort=trace, log=lambda name, **msg: logs.append((name, msg)), clear=False)
    job._seated_reference = rr.observe_seated(job, s, T-440*MS)
    assert job._seated_reference is not None
    d.usb.latest = shot(d, T)
    d.usb.latest.face.edge = corners[:2]
    start = [PullReading(t, p.copy(), center.copy(), 170., slip(t), False, -5.5)
             for t in (T-80*MS, T-40*MS, T)]
    job.start = start[-1]
    post = [PullReading(t, p+12.*n, center.copy(), 151., slip(t), True, 6.5)
            for t in (T+1800*MS, T+1840*MS, T+1880*MS)]
    return job, start, post, logs


def create(job, rows):
    return rr.begin_pull(job, rows, state(T+60*MS), T+60*MS)


def high(job, seed):
    job.clear = True
    for t in (T+3700*MS, T+3740*MS, T+3780*MS):
        s = shot(job.d, t)
        job.tr.latest = s
        seed.observe(s, state(t+60*MS)['gripper'], slip(t), t+60*MS)


def publish(monkeypatch):
    job, rows, post, logs = fixture(monkeypatch)
    seed = create(job, rows)
    assert seed.key is not None and seed.full
    seed.separated(job, post)
    high(job, seed)
    t = T+3840*MS
    assert seed.publish(job, state(t), 55., t)
    assert not seed.publish(job, state(t), 55., t)
    job.d.revision += 1
    return job, logs, t


def new_insert(old, t):
    cfg = geo.profile()
    cfg['tip_mm'], cfg['tip_side_mm'] = rr._centres(LIP, SHAPE, cfg)[0]
    job = NS(d=old.d, tr=old.tr, cfg=cfg, hand_fit=GraspReference(), near=False, effort=old.effort,
             grip_ready=lambda: True, free_observation=lambda: True, log=old.log)
    return job, rr.take(job, state(t), t)


def insert_frames(job, incoming, t, edit=None):
    for j in range(3):
        stamp = t+(j+1)*40*MS
        s=shot(job.d, stamp)
        grip=state(stamp+60*MS)['gripper']
        condition = slip(stamp)
        if edit and j==1:
            edit(s, grip, condition)
        job.tr.latest = s
        job.hand_fit.observe(s, stamp+60*MS)
        incoming.observe(s, s.metal, grip, condition, stamp+60*MS)
        job.grip_slip=condition
    return t+180*MS


def test_current_pull_transfers_once_and_only_geometry(monkeypatch):
    old, logs, issued=publish(monkeypatch)
    job, memory=new_insert(old,issued+500*MS)
    assert memory.proof is not None
    assert rr.take(job, state(issued+501*MS), issued+501*MS).proof is None
    now=insert_frames(job, memory, issued+500*MS)
    saved=job.grip_slip
    assert memory.apply(job, state(now), now)
    assert not memory.apply(job, state(now), now)
    assert job.cfg['tip_cross_mm'] == pytest.approx(old.cfg['tip_cross_mm'], abs=.001)
    assert job.cfg['_depth_recovery']['source']=='verified_extraction'
    assert job.hand_fit.initial is None and not job.cfg.get('_grasp_model')
    assert job.grip_slip is saved and not job.near
    assert [z[0] for z in logs]==['regrip_observed','regrip_reference']


@pytest.mark.parametrize('why', ['missing_pose', 'bad_target', 'wrong_gap', 'slip', 'metal',
                                  'post_missing', 'misaligned', 'wrong_source', 'sensor_fault'])
def test_unproven_clamp_does_not_publish(monkeypatch, why):
    job, rows, post, logs=fixture(monkeypatch)
    if why=='missing_pose':job.effort.pose_at=lambda stamp:None
    if why=='bad_target':job.target=None
    if why=='wrong_gap':rows[0]=replace(rows[0],gap=-.5)
    if why=='slip':rows[0]=replace(rows[0],slip=replace(rows[0].slip,status='shift'))
    if why=='metal':rows[0]=replace(rows[0],metal=True)
    if why=='post_missing':job.tr.latest.face=None
    if why=='misaligned':job.n=np.array([0.,1.,0.])
    if why=='wrong_source':job.tr.latest.cam=object()
    if why=='sensor_fault':job.effort.error='missing feedback'
    seed=create(job,rows)
    assert seed.key is None
    seed.separated(job,post);high(job,seed)
    assert not seed.publish(job,state(T+3840*MS),55.,T+3840*MS)
    assert not logs


@pytest.mark.parametrize('why', ['lost', 'moving_plate', 'hidden', 'slip', 'incorrect_pair',
                                  'not_clear', 'too_low', 'no_metal', 'unstable_shape', 'fault'])
def test_separation_or_wait_failure_cannot_leak_a_reference(monkeypatch, why):
    job, rows, post, logs=fixture(monkeypatch)
    seed=create(job,rows)
    if why=='lost':post[1]=replace(post[1],metal=False)
    if why=='moving_plate':post[1]=replace(post[1],face=post[1].face+3.)
    if why=='hidden':post[2]=replace(post[2],gap=2.)
    if why=='slip':post[2]=replace(post[2],slip=replace(post[2].slip,status='slip'))
    if why=='no_metal':monkeypatch.setattr(rr,'measure_lip',lambda *a:None)
    if why=='unstable_shape':seed.shape[0]-=6.
    seed.separated(job,post);high(job,seed)
    if why=='incorrect_pair':job.effort.pose_at=lambda t:None
    if why=='not_clear':job.clear=False
    if why=='fault':job.effort.error='fault'
    t=T+3840*MS
    assert not seed.publish(job,state(t),41. if why=='too_low' else 55.,t)
    assert getattr(job.d,rr._ATTR,None) is None and not logs


@pytest.mark.parametrize('why',['age','source','camera_reset','arm','job','motion','jaw','stale',
                                'fault','stop','disconnected','stale_channels','inactive','lost_load',
                                'new_goal','arm_pose','cancel'])
def test_invalidated_or_changed_hold_falls_back(monkeypatch, why):
    job,_,issued=publish(monkeypatch)
    now=issued+(9000 if why=='age' else 500)*MS
    s=state(now)
    if why=='source':job.d.cam=object()
    if why=='camera_reset':job.d.cam.epoch+=1
    if why=='arm':job.d.arm=object()
    if why=='job':job.d.revision+=1
    if why=='motion':s['motion_active']=True
    if why=='jaw':s['gripper']['opening']+=.01
    if why=='stale':s['gripper']['stamp_ns']=issued
    if why=='fault':s['fault']='fault'
    if why=='stop':s['stop_unconfirmed']=True
    if why=='disconnected':s['connected']=False
    if why=='stale_channels':s['stale_channels']=[5]
    if why=='inactive':s['gripper']['active']=False
    if why=='lost_load':s['gripper']['tau_nm']=0.
    if why=='new_goal':s['gripper']['goal_opening']=.3
    if why=='arm_pose':s['joints'][1]['q_rad']+=.02
    if why=='cancel':rr.discard(job.d)
    assert rr.take(job,s,now).proof is None
    assert rr.take(job,state(now),now).proof is None


@pytest.mark.parametrize('why', [
    'old_frame','different_camera','generation','sleeve','length','tilt','top','shoulder','no_lip',
    'weak_lip','metal_shift','metal_span','compact','mixed','lip_age','frame_age','skin','covered',
    'release','regrasp','slip','drift','rotation','duplicate_stamp','hand','new_task','current_motion',
    'no_pose','moved_pose','no_origin','active_jaw','error','expired','new_lip','no_grip_ready','near'])
def test_before_reinsertion_recheck_or_abandon(monkeypatch, why):
    original, _, issued=publish(monkeypatch)
    t=issued+500*MS
    job,memory=new_insert(original,t)
    assert memory.proof is not None
    cfg=job.cfg.copy()
    def edit(s,g,obs):
        if why=='old_frame':s.wrist.ns=issued
        if why=='different_camera':s.cam=object()
        if why=='generation':s.wrist.generation+=1
        if why=='sleeve':s.sleeve=None
        if why=='length':s.sleeve.width_px-=4.
        if why=='tilt':s.sleeve.tilt_deg+=1.
        if why=='top':s.sleeve.top[1]+=3.
        if why=='shoulder':s.sleeve.shoulder[0]+=3.
        if why=='no_lip':s.metal=None
        if why=='weak_lip':s.metal.confidence=.5
        if why=='metal_shift':s.metal.lip_px[1]-=3.
        if why=='metal_span':s.metal.support=4
        if why=='compact':s.held.compact=True
        if why=='mixed':s.metal.source='metal_lip_mixed'
        if why=='lip_age':s.metal.stamp_ns-=1
        if why=='frame_age':s.wrist.age=.25
        if why=='skin':s.contact_occluded=True
        if why=='covered':s.seat=NS(stamp=s.wrist.ns,hidden=True,obstructed=False,
                                   entering=False,seated=False,flush=False,separation=.5)
        if why=='release':g['tau_nm']=0.
        if why=='regrasp':g['opening']+=.009
        if why=='duplicate_stamp':g['stamp_ns']-=40*MS
        if why=='new_task':job.d.revision+=1
    now=insert_frames(job,memory,t,edit)
    current=state(now)
    if why=='hand':job.hand_fit.initial=object()
    if why=='current_motion':current['motion_active']=True
    if why=='no_pose':job.effort.pose_at=lambda t:None
    if why=='moved_pose':job.effort.pose_at=lambda t:Q.copy()
    if why=='no_origin':job.cfg['tip_mm']+=1.;cfg=job.cfg.copy()
    if why=='active_jaw':current['gripper']['dq_rad_s']=.25
    if why=='error':job.effort.error='missing'
    if why=='expired':now+=300*MS
    if why=='new_lip':job.cfg['_grasp_model']=True;cfg=job.cfg.copy()
    if why=='no_grip_ready':job.grip_ready=lambda:False
    if why=='near':job.near=True
    if why=='slip':job.grip_slip=replace(job.grip_slip,status='shift')
    if why=='drift':job.grip_slip=replace(job.grip_slip,axial_mm=.4)
    if why=='rotation':job.grip_slip=replace(job.grip_slip,rotation_deg=.8)
    assert not memory.apply(job,current,now)
    assert memory.proof is None and cfg == job.cfg


def wait_until(job,issued,seconds):
    for tick in range(1,5*seconds+1):
        now=issued+tick*200*MS
        job.tr.latest=shot(job.d,now-65*MS)
        rr.audit_wait(job.d,state(now),now)
    return now


@pytest.mark.parametrize('seconds',[9,30,60,119])
def test_real_new_observations_extend_hold_without_rebasing(monkeypatch, seconds):
    job,_,issued=publish(monkeypatch)
    before=getattr(job.d,rr._ATTR)
    now=wait_until(job,issued,seconds)
    current=getattr(job.d,rr._ATTR)
    assert current.issued==issued and current.audited==now
    np.testing.assert_equal(before.image,current.image)
    np.testing.assert_equal(before.tip,current.tip)
    insert,memory=new_insert(job,now+100*MS)
    assert memory.proof is not None
    end=insert_frames(insert,memory,now+100*MS)
    assert memory.apply(insert,state(end),end)


@pytest.mark.parametrize('why',['pause','limit','stale_image','stale_motor','stale_gripper','moving',
                                 'held_changed','top_changed','lost_lip','optical_change','stop'])
def test_long_hold_is_revoked_on_discontinuity(monkeypatch, why):
    job,_,issued=publish(monkeypatch)
    last=wait_until(job,issued,120 if why=='limit' else 9)
    now=last+(1000 if why=='pause' else 200)*MS
    job.tr.latest=shot(job.d,now-65*MS)
    test=state(now)
    if why=='stale_image':job.tr.latest.wrist.ns=last-65*MS
    if why=='stale_motor':test['joints'][5]['stamp_ns']=last
    if why=='stale_gripper':test['gripper']['stamp_ns']=last
    if why=='moving':test['joints'][0]['dq_rad_s']=.06
    if why=='held_changed':test['gripper']['tau_nm']=0.
    if why=='top_changed':job.tr.latest.sleeve.top[0]+=2.5
    if why=='lost_lip':job.tr.latest.metal=None
    if why=='optical_change':job.tr.latest.metal.lip_px[1]-=2.5
    if why=='stop':rr.discard(job.d)
    rr.audit_wait(job.d,test,now)
    assert getattr(job.d,rr._ATTR,None) is None
    assert rr.take(job,state(now+33*MS),now+33*MS).proof is None


def test_seated_four_mark_pose_cannot_survive_corrupt_or_partial_evidence(monkeypatch):
    job, _, _, _ = fixture(monkeypatch)
    frame = shot(job.d, T)
    assert rr.observe_seated(job, frame, T+65*MS) is None
    frame.face.measured_marks=4
    frame.face.inferred=True
    assert rr.observe_seated(job, frame, T+65*MS) is None
    assert rr.observe_seated(job, frame, T+300*MS) is None


def test_wrong_projected_lip_excludes_a_geometric_anchor(monkeypatch):
    job, _, issued=publish(monkeypatch)
    proof=getattr(job.d,rr._ATTR)
    prior=proof.tip.copy();prior[0]+=1.
    setattr(job.d,rr._ATTR,replace(proof,tip=prior))
    new,mem=new_insert(job,issued+500*MS)
    now=insert_frames(new,mem,issued+500*MS)
    assert not mem.apply(new,state(now),now)
    assert '_depth_recovery' not in new.cfg
