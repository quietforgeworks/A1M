"""One delayed wrist-to-hand registration, between free-space paths only.

Three directly observed exposed tips, jaw pairs and near marks are required
on the same three wrist frames. No camera/motor I/O and no entry authority.
"""
from __future__ import annotations
import numpy as np
from .alignment import axes
from .geometry_usb import edge_target, tip_pose
from .grasp_reference import GraspReference
from .insertion_guard import _exterior_samples, _stationary, _untouched
from .plug_model import measure_lip
from .slip import _finger_frame

_KEYS = ('tip_mm', 'tip_side_mm', 'tip_cross_mm')


def _ready(job, shots, state, now):
    fit = getattr(job, 'hand_fit', None)
    trace = getattr(job, 'effort', None)
    tracker = getattr(job, 'slip_tracker', None)
    if (len(shots) != 3 or fit is None or fit.initial is not None or job.cfg.get('_grasp_model')
            or job.near or not job.free_observation() or not _untouched(job)
            or getattr(job, 'frozen_slip', None) is not None
            or getattr(job, 'step_to_rim', False) or getattr(job, 'rolling_entry', False)
            or getattr(job, 'crossed_rim', False) or getattr(job, 'release_started', False)
            or trace is None or trace.error or tracker is None or tracker.reference is None
            or tracker.allow_reference or not job.grip_ready() or not _stationary(state)):
        return False
    if any(not s or not s.wrist or not s.face or not s.seat for s in shots):
        return False
    frame = shots[-1].wrist
    last = getattr(job.tr, 'latest', None)
    slip = job.grip_slip
    if (not last or last.cam is not job.d.cam or last.wrist is None or last.wrist.ns != frame.ns
            or last.seat is not shots[-1].seat or not job.seats.samples
            or job.seats.samples[-1] is not shots[-1].seat
            or fit.cam is not job.d.cam or fit.last != frame.ns
            or tracker.registration_stamp_ns != frame.ns or tracker.prev.stamp_ns != frame.ns
            or slip.stamp_ns != frame.ns or slip.status != 'stable' or tracker.prev.status != 'stable'
            or not slip.confidence >= .65 or not abs(slip.rotation_deg) < .65
            or not abs(slip.opening_delta) <= .008
            or not _exterior_samples(shots, job.d.cam, now)):
        return False
    # A cached exposure from a moving leg is not a settled observation.
    # The hand tracker collects only non-moving frames in this stage.
    if [r[0] for r in list(fit.rows)[-3:]] != [s.wrist.ns for s in shots]:
        return False
    g = state.get('gripper') or {}
    if (not g.get('active') or g.get('mode') != 1 or g.get('fault') or g.get('error_code')
            or not 0 <= g.get('opening', -1) < .375
            or not 0 <= g.get('goal_opening', -1) < .375
            or not g.get('speed_percent', 100) > 0
            or tracker.opening is None or not abs(g['opening'] - tracker.opening) <= .008):
        return False
    return all(
        s.cam is job.d.cam and getattr(s.wrist, 'generation', 0) == fit.generation
        and getattr(s.wrist, 'wrist_pts', False) is True and 0 <= now - s.wrist.ns < 230_000_000
        and getattr(getattr(s.wrist, 'image', None), 'shape', ()) == (1080, 1920, 3)
        and not getattr(s, 'occupied', False) and not getattr(s, 'contact_occluded', False)
        and not getattr(s.face, 'plugged', False) and getattr(s.face, 'housing', None) is None
        and s.seat.source == 'marks' and not s.seat.flush and s.seat.separation > .98
        and 21. < (s.seat.visible_metal_px or 0.) < 48. and s.held is not None
        for s in shots)


def _measure(job, shots, state, now):
    # Fit on this triplet only. A rejected proposal cannot mutate hand_fit.
    candidate = GraspReference()
    old = np.array([job.cfg[k] for k in _KEYS], float)
    slip = np.asarray(job.slip_mm, float)
    origin = np.asarray(job.grip_origin, float)
    if (slip.shape != (2,) or origin.shape != (2,) or not np.isfinite(old).all()
            or not np.isfinite([slip, origin]).all()
            or not np.allclose(slip, [job.grip_slip.axial_mm, job.grip_slip.lateral_mm], atol=1.e-6)
            or np.any(abs(slip) >= [.35, .18])):
        return None
    # The metal detector and GraspReference.establish must share the
    # same original taught depth. A provisional range must not certify
    # itself or keep a subsequent real finger registration from taking over.
    optical = job.cfg.copy()
    if '_depth_recovery' in optical:
        from .depth_recovery import discard_recovery
        if not discard_recovery(optical, restore=True):
            return None
    original = np.array([optical[k] for k in _KEYS], float)
    if (not np.isfinite(original).all()
            or np.any(abs(original - old) > [2., .70, 2.])):
        return None
    origin = origin + original[:2] - old[:2]
    visible = []
    for s in shots:
        candidate.observe(s, now)
        lip = measure_lip(s, optical)
        if (lip is None or lip.stamp_ns != s.wrist.ns or lip.source != 'metal_lip'
                or not lip.confidence >= .65 or lip.support < 7
                or not np.isfinite(lip.center_xy_mm).all()):
            return None
        visible.append(lip.center_xy_mm)
    measured = np.median(visible, axis=0)
    if (len(candidate.rows) != 3 or np.linalg.norm(measured - origin - slip) >= .8
            or np.max(np.linalg.norm(visible - measured, axis=1)) >= .8):
        return None
    cfg = optical.copy()
    cfg['tip_mm'], cfg['tip_side_mm'] = measured.tolist()
    if not candidate.establish(cfg, now, lambda *args, **kw: None):
        return None
    new = candidate.initial.xyz
    if (candidate.initial.stamp != shots[-1].wrist.ns or not np.isfinite(new).all()
            or np.any(abs(new - old) > [1.65, .70, 2.])
            or np.any(abs(new - original) > [1.65, .70, 2.])):
        return None
    # Require individually bracketed poses at the image timestamps. Never
    # use a commanded endpoint or the present pose to fill a missing sample.
    live = np.degrees([j.get('q_rad', np.nan) for j in state['joints']])
    if not np.isfinite(live).all():
        return None
    geometries = (job.cfg, optical, cfg) if '_depth_recovery' in job.cfg else (job.cfg, cfg)
    present = [tip_pose(live, c)[0] for c in geometries]
    clearance = []
    for s in shots:
        # Verify the recent feedback around each exposure too. A stationary
        # present state does not prove that an older image was stationary.
        before, q, after = (job.effort.pose_at(s.wrist.ns + t)
                            for t in (-10_000_000, 0, 10_000_000))
        if any(v is None or np.shape(v) != (7,) or not np.isfinite(v).all()
               for v in (before, q, after)):
            return None
        speed = np.max(abs(np.radians(np.subtract(after, before)))) / .020
        if speed > .04:
            return None
        face = edge_target(q, [s.face], s.wrist.image.shape, job.cfg, raw=True)
        if face is None:
            return None
        normal = axes(face)[:, 2]
        for c, current in zip(geometries, present):
            tip = tip_pose(q, c)[0]
            if not np.linalg.norm(tip - current) <= 1.25:
                return None
            clearance.extend(((tip - face.xyz) @ normal, (current - face.xyz) @ normal))
            if job.target is not None:
                clearance.append((current - job.target.xyz) @ axes(job.target)[:, 2])
    if not np.isfinite(clearance).all() or min(clearance) <= 18. or job.effort.error:
        return None
    return candidate, cfg, old, measured, float(min(clearance))


def try_recover(job, shots, state, now_ns):
    """Return True only for an applied calibration, never a motion decision.

    shots must be the three current paired observations from refine(). The
    caller supplies an already read, healthy state while no path is active.
    """
    if not _ready(job, shots, state, now_ns):
        return False
    data = _measure(job, shots, state, now_ns)
    if data is None:
        return False
    candidate, cfg, old, measured, gap = data
    tracker = job.slip_tracker
    anchor = _finger_frame(shots[-1].sleeve)
    if anchor is None or job.tr.latest is not shots[-1]:
        return False
    # If the original slip reference lacked fingers, the registered pixels
    # are still in the original sensor frame. Set today's measured fingers
    # as identity there. Never zero the existing displacement or count it
    # twice when GraspReference.correct subsequently sees camera motion.
    if tracker.jaw_anchor is None:
        tracker.jaw_anchor = anchor
    job.hand_fit = candidate
    job.cfg.pop('_depth_recovery', None)
    job.cfg.update({k: cfg[k] for k in (*_KEYS, '_grasp_model', '_grasp_blend',
                                       '_grasp_jaw', '_grasp_shoulder')})
    if candidate.initial.paired_group:
        job.cfg['_paired_grip'] = candidate.initial.paired_group
    else:
        job.cfg.pop('_paired_grip', None)
    job.applied_slip = np.asarray(job.slip_mm, float).copy()
    job.grip_origin = candidate.initial.xyz[:2] - job.applied_slip
    job.log('grasp_recovered', stamps=[int(s.wrist.ns) for s in shots],
            before=old, tip=candidate.initial.xyz, metal_xy=measured,
            shift=candidate.initial.xyz - old, min_gap_mm=gap,
            jaw=candidate.initial.jaw, sleeve=candidate.initial.sleeve,
            blend=candidate.initial.blend, confidence=candidate.initial.confidence,
            slip=job.applied_slip, origin=job.grip_origin)
    return True
