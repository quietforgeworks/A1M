"""Free-space depth fallback and the return of measured fingers. No devices."""
from types import SimpleNamespace as NS
from copy import deepcopy
from dataclasses import replace
import numpy as np
import pytest
from r1_control.usbc import depth_recovery as dr
from r1_control.usbc.geometry_usb import profile
from r1_control.usbc.grasp_reference import GraspReference
from r1_control.usbc.slip import Slip
from r1_control.usbc.plug_model import _centres
from r1_control.usbc.recover_grasp import try_recover


def optical(sequence=None, mutate=None):
    conf = profile()
    cross = dr.DepthRecovery()
    fit = GraspReference()
    camera = object()
    now = 2_000_000_000
    nominal = (929.4, 384.45, 930.6, 492.33, 931.24, 523.95, 33.52)
    tx, ty, sx, sy, lx, ly, width = sequence or nominal
    for j in range(3):
        ns = now - (3-j)*42_000_000
        sl = NS(top=np.array([tx, ty]), shoulder=np.array([sx, sy]),
                jaw_left_px=None, jaw_right_px=None, jaw_center_px=None, jaw_confidence=0.,
                shoulder_observed=True, bright_transition=False, confidence=.83,
                tilt_deg=.1, width_px=width, support=12)
        frame = NS(image=NS(shape=(1080, 1920, 3)), ns=ns, generation=3, age=.05)
        shot = NS(wrist=frame, cam=camera, sleeve=sl, held=object(), seat=None)
        lip = NS(stamp_ns=ns, source='metal_lip', lip_px=np.array([lx, ly]), support=10, confidence=.8)
        if mutate is not None and j==1:
            mutate(shot, lip)
        fit.observe(shot, now)
        cross.observe(shot, lip, now)
    conf['tip_mm'], conf['tip_side_mm'] = _centres(np.array([lx,ly]),(1080,1920,3),conf)[0]
    grip = Slip('stable', .02, -.01, .85, .1, .001, ns, 'sleeve')
    return conf,cross,fit,grip,now


def test_provisional_range_along_same_ray_is_reversible():
    cfg, trial, fit, grip, now = optical()
    original = deepcopy(cfg)
    logs = []
    assert trial.apply(cfg, fit, grip, now, lambda name, **kv: logs.append((name, kv)))
    assert not cfg.get('_grasp_model') and fit.initial is None
    assert 4. < cfg['tip_cross_mm'] < 4.3
    assert 153. < cfg['tip_mm'] < 154.
    assert [name for name, _ in logs] == ['provisional_depth']
    projected = _centres(np.array([931.24,523.95]),(1080,1920,3),cfg)[0]
    np.testing.assert_allclose([cfg['tip_mm'],cfg['tip_side_mm']],projected)
    assert not trial.apply(cfg, fit, grip, now, None)
    cfg['tip_mm'] += .07
    assert dr.discard_recovery(cfg, restore=True)
    np.testing.assert_allclose(cfg['tip_mm'], original['tip_mm'] + .07)
    for k in ('tip_side_mm','tip_cross_mm'):
        assert cfg[k] == pytest.approx(original[k])
    assert '_depth_recovery' not in cfg and not dr.discard_recovery(cfg)


def test_measured_hand_has_priority_and_retains_current_slip(monkeypatch):
    from test_r816_recover_grasp import fixture
    job, shots, state, now, logs = fixture(monkeypatch)
    previous = np.array([job.cfg[k] for k in dr._KEYS])
    reduced = previous + [-1.60, .10, 1.05]
    job.cfg.update(zip(dr._KEYS, reduced))
    job.cfg['_depth_recovery'] = dict(original=previous.tolist(), provisional=reduced.tolist())
    job.grip_origin += (reduced-previous)[:2]
    assert try_recover(job, shots, state, now)
    assert job.cfg['_grasp_model'] and '_depth_recovery' not in job.cfg
    assert job.cfg['tip_cross_mm'] == pytest.approx(job.hand_fit.initial.xyz[2])
    np.testing.assert_allclose(job.grip_origin+job.slip_mm, job.hand_fit.initial.xyz[:2])
    assert len(logs)==1 and logs[0][0]=='grasp_recovered'


def test_discard_cannot_overwrite_primary_registration():
    cfg, trial, fit, grip, now = optical()
    assert trial.apply(cfg, fit, grip, now, lambda *a, **kw:None)
    cfg.update(_grasp_model=True, tip_mm=153.81, tip_cross_mm=3.98)
    assert dr.discard_recovery(cfg, restore=True)
    assert cfg['tip_mm']==153.81 and cfg['tip_cross_mm']==3.98


@pytest.mark.parametrize('what', [
    'used', 'lip_repeated', 'lost_lip', 'source', 'weak_metal', 'stale_lip', 'metal_edge',
    'camera', 'generation', 'finger', 'transition', 'invalid_angle', 'obstructed', 'flashed',
    'unstable_lip', 'old', 'old_slip', 'slip', 'shift', 'rotation', 'opening', 'hand_id',
    'tip_disagrees', 'registration', 'axis', 'width', 'axis_width', 'weak_depth',
    'different_grasp', 'extension_alias', 'too_short',
])
def test_no_new_range_from_ineligible_evidence(what):
    def mutate(s, m):
        if what=='lip_repeated': s.wrist.ns -= 42_000_000
        if what=='lost_lip': s.held = None
        if what=='source': m.source='metal_lip_mixed'
        if what=='weak_metal': m.confidence=.59
        if what=='stale_lip': m.stamp_ns-=1
        if what=='metal_edge': m.support=6
        if what=='camera': s.cam=object()
        if what=='generation': s.wrist.generation=2
        if what=='finger': s.sleeve.jaw_left_px,s.sleeve.jaw_right_px=np.zeros(2),np.ones(2)
        if what=='transition': s.sleeve.bright_transition=True
        if what=='invalid_angle': s.sleeve.tilt_deg=np.nan
        if what=='obstructed': s.contact_occluded=True
        if what=='flashed': s.wrist.age=.25
        if what=='unstable_lip': m.lip_px[0]+=2.
        if what=='width': s.sleeve.width_px+=3.
    seq=None
    if what=='weak_depth':seq=(928.,380.,929.5,487.3,929.9,519.83,33.19)
    if what=='different_grasp':seq=(926.,388.,929.,486.,929.,514.,40.)
    if what=='extension_alias':seq=(929.,390.7,930.,491.8,931.,524.1,33.4)
    if what=='too_short':seq=(929.,417.,930.,492.,931.,524.,40.)
    cfg,trial,fit,grip,now = optical(seq,mutate)
    if what=='used': cfg['_grasp_model']=True
    if what=='old': now+=180_000_000
    if what=='old_slip': grip=replace(grip,stamp_ns=now-5)
    if what=='slip': grip=replace(grip,status='slip')
    if what=='shift': grip=replace(grip,status='shift')
    if what=='rotation': grip=replace(grip,rotation_deg=.8)
    if what=='opening': grip=replace(grip,opening_delta=.01)
    if what=='hand_id': fit.cam=object()
    if what=='tip_disagrees': cfg['tip_mm']+=2.
    if what=='registration': fit.initial=object()
    if what=='axis': cfg['_depth_axis_verified']=True
    if what=='axis_width': cfg['plug_width_mm']=7.8
    old=deepcopy(cfg)
    assert not trial.apply(cfg,fit,grip,now,None)
    assert old==cfg
