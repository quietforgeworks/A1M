"""Single-use hand geometry from a verified extraction. No I/O or motion authority.

The seed is measured at a stationary, seated pull and checked again after
separation. Only the next stationary insert can consume it. Every arm pose
must come from feedback and every optical point from a new exposure.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, replace
import math
import numpy as np

from .geometry_usb import profile, tip_pose
from .insertion_guard import _stationary
from .plug_model import _centres, measure_lip
from .pull_evidence import _separated, _stable
from .removal import loaded

_KEYS = ('tip_mm', 'tip_side_mm', 'tip_cross_mm')
_TTL_NS = 8_000_000_000
_LIMIT_NS = 120_000_000_000
_AUDIT_GAP_NS = 750_000_000
_ATTR = '_usb_regrip_reference'


def discard(desktop):
    """Invalidate on stop, disconnect, jaw operation or any unrelated motion."""
    if getattr(desktop, _ATTR, None) is not None:
        setattr(desktop, _ATTR, None)


def _identity(d):
    cam = getattr(d, 'cam', None)
    arm = getattr(d, 'arm', None)
    tr = getattr(d, 'usb', None)
    if cam is None or arm is None or tr is None:
        return None
    bridge = getattr(getattr(cam, 'controller', None), 'http', None)
    wrist = getattr(bridge, 'wrist', None)
    return (id(arm), id(getattr(arm, '_rt', None)), id(tr), id(cam),
            getattr(cam, 'epoch', 0), id(wrist), getattr(wrist, 'epoch', 0))


def _loaded(g, opening):
    return bool(g and loaded(g) and g.get('speed_percent', 0.) > 0.
                and abs(g.get('dq_rad_s', math.inf)) < .15
                and g.get('stamp_ns', 0) > 0
                and abs(g['opening'] - opening) <= .004)


def _valid_state(state, opening):
    if (not state or state.get('connected') is False or not _stationary(state) or state.get('stop_unconfirmed')
            or state.get('stale_channels') or state.get('startup_recovery')
            or not _loaded(state.get('gripper'), opening)):
        return False
    return all(not j.get('error_code') and math.isfinite(j.get('q_rad', math.inf))
               for j in state['joints'])


def _angles(state):
    return np.degrees([j['q_rad'] for j in state['joints']])


def _steady(slip, stamp):
    return bool(slip is not None and slip.status == 'stable' and slip.stamp_ns == stamp
                and .65 <= slip.confidence <= 1. and abs(slip.rotation_deg) < .65
                and abs(slip.opening_delta) <= .004 and abs(slip.axial_mm) < .35
                and abs(slip.lateral_mm) < .18 and slip.source == 'sleeve')


def _sleeve(s):
    v = getattr(s, 'sleeve', None)
    if (v is None or not v.shoulder_observed or v.bright_transition or not .65 <= v.confidence <= 1.
            or not abs(v.tilt_deg) <= 3. or not 30. < v.width_px < 48.
            or np.shape(v.top) != (2,) or np.shape(v.shoulder) != (2,)):
        return None
    z = np.r_[v.top, v.shoulder, v.width_px, v.tilt_deg]
    if not np.isfinite(z).all() or not 90. < z[3] - z[1] < 118.:
        return None
    return z


def _features(s, lip, cam_id, generation, now):
    f = getattr(s, 'wrist', None)
    if (not f or not 0 <= now - f.ns < 230_000_000 or not 0. <= f.age < .23
            or id(s.cam) != cam_id or getattr(f, 'generation', 0) != generation
            or getattr(getattr(f, 'image', None), 'shape', ()) != (1080, 1920, 3)
            or getattr(s, 'contact_occluded', False) or getattr(s, 'held', None) is None
            or getattr(s.held, 'compact', False) or lip is None or lip.stamp_ns != f.ns
            or lip.source != 'metal_lip' or not .65 <= lip.confidence <= 1. or lip.support < 7
            or np.shape(lip.lip_px) != (2,) or not np.isfinite(lip.lip_px).all()):
        return None
    seat = getattr(s, 'seat', None)
    if seat is not None and (seat.stamp != f.ns or seat.obstructed or seat.hidden
                             or seat.entering or seat.seated or seat.flush or not seat.separation >= .98):
        return None
    z = _sleeve(s)
    if z is None or not 22. < lip.lip_px[1] - z[3] < 40. or abs(lip.lip_px[0] - z[2]) > 5.:
        return None
    return np.r_[z, lip.lip_px]


def _median(rows, now):
    if (len(rows) != 3 or now - rows[0][0] >= 350_000_000 or not 0 <= now - rows[-1][0] < 160_000_000
            or any(not 0 < b[0] - a[0] <= 145_000_000 or b[1] <= a[1] for a, b in zip(rows, list(rows)[1:]))):
        return None
    data = np.stack([r[2] for r in rows])
    if np.any(np.ptp(data, axis=0) > [1.8, 1.8, 1.8, 1.8, 1.5, .65, 1.5, 1.5]):
        return None
    return np.median(data, axis=0)


@dataclass(frozen=True)
class _Proof:
    key: tuple
    generation: int
    issued: int
    revision: int | None
    grip_stamp: int
    opening: float
    q: np.ndarray
    tip: np.ndarray
    image: np.ndarray
    full: bool
    audited: int
    image_ns: int
    joint_stamps: tuple
    jaw_stamp: int


def _same_hold(d, proof, state, now, *, newer):
    if (not isinstance(proof, _Proof) or proof.key != _identity(d)
            or not 0 <= now - proof.issued <= _LIMIT_NS or now < proof.audited
            or (now - proof.issued > _TTL_NS and now - proof.audited > _AUDIT_GAP_NS)
            or not _valid_state(state, proof.opening)):
        return False
    if proof.revision is not None and getattr(d, 'revision', None) not in (proof.revision, proof.revision + 1):
        return False
    dt = state['gripper']['stamp_ns'] - proof.grip_stamp
    if (dt < 0 or (newer and dt == 0) or state['gripper']['stamp_ns'] < proof.jaw_stamp
            or any(j.get('stamp_ns', 0) < t for j, t in zip(state['joints'], proof.joint_stamps))):
        return False
    q = _angles(state)
    if np.max(abs(q - proof.q)) > .25:
        return False
    cfg = dict(zip(_KEYS, proof.tip))
    return bool(np.linalg.norm(tip_pose(q, cfg)[0] - tip_pose(proof.q, cfg)[0]) < .65)


def _timestamps(state):
    return tuple(j.get('stamp_ns', 0) for j in state['joints'])


def _refresh(desktop, p, state, now):
    if (not _same_hold(desktop, p, state, now, newer=True)
            or not 0 < now - p.audited <= _AUDIT_GAP_NS
            or state['gripper']['stamp_ns'] <= p.jaw_stamp
            or any(a <= b for a, b in zip(_timestamps(state), p.joint_stamps))):
        return None
    shot = getattr(desktop.usb, 'latest', None)
    if not shot or not shot.wrist or shot.wrist.ns <= p.image_ns:
        return None
    point = _features(shot, measure_lip(shot, profile()), p.key[3], p.generation, now)
    if point is None or np.any(abs(point - p.image) > [2., 2., 2., 2., 1.5, .65, 1.5, 1.5]):
        return None
    # Update freshness only. Never integrate small shifts into a moving anchor.
    return replace(p, audited=now, image_ns=shot.wrist.ns, joint_stamps=_timestamps(state),
                   jaw_stamp=state['gripper']['stamp_ns'])


def audit_wait(desktop, state, now_ns):
    """Recheck fresh motor, sleeve and metal observations in existing idle telemetry."""
    proof = getattr(desktop, _ATTR, None)
    if proof is None:
        return
    fresh = _refresh(desktop, proof, state, now_ns)
    if getattr(desktop, _ATTR, None) is proof:
        setattr(desktop, _ATTR, fresh)


class _Pull:
    def __init__(self):
        self.key = None
        self.rows = deque(maxlen=3)
        self.clear = False

    def separated(self, job, samples):
        if self.key is None:
            return
        if (self.key != _identity(job.d) or job.start.stamp != self.stamp
                or len(samples) != 3 or not _stable(samples)
                or not all(x.metal and x.stamp > self.stamp and _separated(job, x)
                           and _steady(x.slip, x.stamp) for x in samples)):
            self.key = None
            return
        self.clear = True
        self.last = samples[-1].stamp

    def observe(self, shot, grip, slip, now_ns):
        if self.key is None or not self.clear:
            return
        if (not _loaded(grip, self.opening) or not shot or not shot.wrist
                or not _steady(slip, shot.wrist.ns) or shot.wrist.ns <= self.last):
            self.key = None
            return
        lip = measure_lip(shot, profile())
        current = _features(shot, lip, self.cam_id, self.generation, now_ns)
        if current is None or np.any(abs(current[:6] - self.shape) > [3., 3., 3., 3., 2.5, .8]):
            self.key = None
            return
        self.last = shot.wrist.ns
        self.rows.append((self.last, grip['stamp_ns'], current))

    def publish(self, job, state, height, now_ns):
        if self.key is None or not self.clear:
            return False
        key, self.key = self.key, None
        aggregate = _median(self.rows, now_ns)
        if (aggregate is None or key != _identity(job.d) or not job.clear or not height >= 43.
                or not _valid_state(state, self.opening) or job.effort.error
                or state['gripper']['stamp_ns'] < self.rows[-1][1]
                or not 0 < now_ns - self.stamp <= 20_000_000_000):
            return False
        q = _angles(state)
        for stamp, _, _ in self.rows:
            paired = job.effort.pose_at(stamp)
            if (np.shape(paired) != (7,) or not np.isfinite(paired).all()
                    or np.max(abs(paired - q)) > .25):
                return False
        proof = _Proof(key, self.generation, now_ns, getattr(job.d, 'revision', None),
                       state['gripper']['stamp_ns'], state['gripper']['opening'], q, self.tip, aggregate,
                       self.full, now_ns, self.last, _timestamps(state), state['gripper']['stamp_ns'])
        setattr(job.d, _ATTR, proof)
        job.log('regrip_observed', initial=self.tip, four_marks=self.full, opening=proof.opening, stamps=[r[0] for r in self.rows])
        return True


def begin_pull(job, samples, state, now_ns):
    """Capture only the current measured grip. Unknown seating cannot produce a seed."""
    discard(job.d)
    out = _Pull()
    key = _identity(job.d)
    g = state.get('gripper') or {}
    shot = getattr(job.tr, 'latest', None)
    if (key is None or not job.closed or not job.engaged or job.target is None
            or not _valid_state(state, g.get('opening', -1.)) or job.effort is None or job.effort.error
            or len(samples) != 3 or not _stable(samples)
            or not 0 <= now_ns - samples[-1].stamp < 230_000_000
            or not shot or shot.cam is not job.d.cam or not shot.wrist or shot.wrist.ns != samples[-1].stamp
            or not shot.face or getattr(shot.face, 'measured_marks', 0) < 2
            or getattr(shot.face, 'edge', None) is None or getattr(shot, 'contact_occluded', False)):
        return out
    shape = _sleeve(shot)
    n = np.asarray(job.n, float)
    depth = job.cfg['seat_depth_mm']
    if (shape is None or n.shape != (3,) or not np.isfinite(n).all() or abs(np.linalg.norm(n) - 1.) > 1.e-5
            or n[2] < .96 or not 0. < depth <= 6.5):
        return out
    estimates = []
    for r in samples:
        if (r.metal or not _steady(r.slip, r.stamp) or not abs(r.gap + depth) < 1.
                or not np.linalg.norm(r.face - job.target.xyz) <= 1.5):
            return out
        q = job.effort.pose_at(r.stamp)
        if np.shape(q) != (7,) or not np.isfinite(q).all():
            return out
        p, R = tip_pose(q, job.cfg)
        if (np.linalg.norm(p - r.tool) > .05 or -R[:, 0] @ n < math.cos(math.radians(2.5))):
            return out
        # Subtract the observed displacement to the seated nose in hand coordinates.
        local = np.array([job.cfg[k] for k in _KEYS]) + R.T @ (r.face - depth * n - p)
        estimates.append(local)
    tip, full = _confirmed_plane(job, key, shot, q, samples[-1], R, np.median(estimates, axis=0))
    if (not np.isfinite(tip).all() or np.any(np.ptp(estimates, axis=0) > [.45, .30, .30])
            or not 149. < tip[0] < 159. or abs(tip[1]) > 3.9 or not 2. < tip[2] < 5.1):
        return out
    out.key = key
    out.generation = getattr(shot.wrist, 'generation', 0)
    out.cam_id = id(shot.cam)
    out.tip = tip
    out.full = full
    out.shape = shape
    out.stamp = samples[-1].stamp
    out.opening = g['opening']
    return out


class _Insert:
    def __init__(self, proof=None):
        self.proof = proof
        self.rows = deque(maxlen=3)

    def observe(self, shot, lip, grip, slip, now_ns):
        p = self.proof
        if p is None:
            return
        if (not _loaded(grip, p.opening) or grip['stamp_ns'] <= p.grip_stamp
                or not shot or not shot.wrist or shot.wrist.ns <= max(p.issued, p.image_ns)
                or slip is None or slip.stamp_ns != shot.wrist.ns or slip.status not in ('initializing', 'stable')
                or (slip.status == 'stable' and not _steady(slip, shot.wrist.ns))):
            self.proof = None
            return
        point = _features(shot, lip, p.key[3], p.generation, now_ns)
        if point is None or np.any(abs(point - p.image) > [2., 2., 2., 2., 1.5, .65, 1.5, 1.5]):
            self.proof = None
            return
        self.rows.append((shot.wrist.ns, grip['stamp_ns'], point))

    def apply(self, job, state, now_ns):
        p, self.proof = self.proof, None
        if p is None or not _same_hold(job.d, p, state, now_ns, newer=True):
            return False
        image = _median(self.rows, now_ns)
        fit = job.hand_fit
        if (image is None or fit is None or fit.initial is not None or fit.fit(now_ns) is not None
                or job.cfg.get('_grasp_model') or job.cfg.get('_depth_recovery') is not None
                or not job.free_observation() or job.near or not job.grip_ready()
                or not _steady(job.grip_slip, self.rows[-1][0]) or job.effort is None or job.effort.error
                or fit.last != self.rows[-1][0] or fit.cam is not job.d.cam or fit.generation != p.generation
                or state['gripper']['stamp_ns'] < self.rows[-1][1]):
            return False
        live = _angles(state)
        for stamp, _, _ in self.rows:
            q = job.effort.pose_at(stamp)
            if np.shape(q) != (7,) or not np.isfinite(q).all() or np.max(abs(q - live)) > .25:
                return False
        base = np.array([job.cfg[k] for k in _KEYS], float)
        tip = _on_ray(image[-2:], p.tip, base, job.cfg, p.image[-2:] if p.full else None)
        if tip is None:
            return False
        marker = dict(original=base.tolist(), provisional=tip.tolist(),
                      stamp_ns=self.rows[-1][0], source='verified_extraction')
        job.cfg.update(zip(_KEYS, marker['provisional']))
        job.cfg['_depth_recovery'] = marker
        job.log('regrip_reference', **marker, pull_prior=p.tip, hold_s=(now_ns-p.issued)*1.e-9)
        return True


def _on_ray(lip, prior, old, cfg, high_lip=None):
    if (not np.isfinite([prior, old]).all() or cfg.get('_depth_axis_verified')
            or abs(old[2] - cfg['entrance_reference']['center_mm'][2]) > 1.e-6):
        return None
    start = _centres(lip, (1080, 1920, 3), cfg)
    at_range = _centres(lip, (1080, 1920, 3), dict(cfg, tip_cross_mm=prior[2]))
    unit = _centres(lip, (1080, 1920, 3), dict(cfg, tip_cross_mm=prior[2]+1.))
    if start is None or at_range is None or unit is None:
        return None
    xy, delta = at_range[0], unit[0] - at_range[0]
    if (np.linalg.norm(start[0] - old[:2]) >= .8 or np.any(abs(prior[:2] - xy) > [1.35, .70])):
        return None
    # Weighted projection onto the NEW metal ray. The seated estimate has
    # more uncertainty along the tool than in depth. This ratio describes
    # a regularizer in mm, not a claim of measurement accuracy.
    offset = float(delta @ (prior[:2] - xy) / (delta @ delta + (.8/.30)**2))
    z = prior[2] + offset
    tip = np.r_[xy + delta*offset, z]
    if high_lip is not None:
        # Four real seated marks and a later near pair jointly constrain
        # the in-hand geometry. Use the differential of two separately
        # measured exposed ends; their common projection bias cancels.
        high = _centres(high_lip, (1080, 1920, 3), dict(cfg, tip_cross_mm=prior[2]))
        if high is None or np.any(abs(high[0] - prior[:2]) > [.45, .30]):
            return None
        drift = xy - high[0]
        if np.any(abs(drift) > [.22, .15]):
            return None
        tip = prior + np.r_[drift, 0.]
        z = tip[2]
    if (not np.isfinite(tip).all() or not 149. < tip[0] < 159. or abs(tip[1]) > 3.9
            or not 2. < z < 5.1 or np.any(abs(tip-old) > [2., .70, 2.])):
        return None
    return tip


def take(job, state, now_ns):
    """Consume the pending reference before the first acquisition frame."""
    proof = getattr(job.d, _ATTR, None)
    discard(job.d)
    if not _same_hold(job.d, proof, state, now_ns, newer=True):
        return _Insert()
    return _Insert(proof)


@dataclass(frozen=True)
class _Seated:
    key: tuple
    generation: int
    stamp: int
    normal: np.ndarray
    center: np.ndarray


def observe_seated(job, shot, now_ns):
    """Read a previously verified occupied post before jaw closure.

    The four unoccluded fiducials provide a plane check only. Do not change
    the grasp pose, extrusion axis, jaw commands or any control thresholds.
    """
    from .post_safety import _basis
    from .geometry_usb import camera, project
    key = _identity(job.d)
    f = getattr(shot, 'face', None)
    frame = getattr(shot, 'wrist', None)
    if (key is None or not getattr(job, 'remove', False) or job.effort is None or job.effort.error
            or not frame or not f or shot.cam is not job.d.cam or not 0 <= now_ns - frame.ns < 220_000_000
            or getattr(shot, 'contact_occluded', False) or getattr(f, 'recenter_only', False)
            or getattr(f, 'inferred', False) or getattr(f, 'measured_marks', 0) != 4
            or not getattr(f, 'confidence', 0.) >= .55 or not getattr(f, 'post_error_px', math.inf) < 1.2
            or np.shape(f.corners) != (4, 2)):
        return None
    measured = _basis(f)
    if measured is None:
        return None
    q = job.effort.pose_at(frame.ns)
    if np.shape(q) != (7,) or not np.isfinite(q).all():
        return None
    C, _ = camera(q, frame.image.shape)
    center, _, n = measured
    normal = C[:3, :3] @ n
    marks = f.post_points[:4] @ C[:3, :3].T + C[:3, 3]
    projected = project(q, marks, frame.image.shape)
    if (projected is None or not np.isfinite(projected).all() or not np.isfinite(f.corners).all()
            or np.max(np.linalg.norm(projected - f.corners, axis=1)) > 2.
            or normal[2] < .98 or abs(np.linalg.norm(normal) - 1.) > 1.e-4):
        return None
    return _Seated(key, getattr(frame, 'generation', 0), int(frame.ns),
                   normal, C[:3, 3] + C[:3, :3] @ center)


def _confirmed_plane(job, key, shot, q, sample, R, tip):
    from .geometry_usb import edge_target
    seen = getattr(job, '_seated_reference', None)
    if (not isinstance(seen, _Seated) or seen.key != key
            or seen.generation != getattr(shot.wrist, 'generation', 0)
            or not 0 < sample.stamp - seen.stamp < 3_000_000_000
            or seen.normal @ job.n < math.cos(math.radians(6.))
            or np.linalg.norm(sample.face - seen.center) > 1.5):
        return tip, False
    cfg = dict(job.cfg, _plane_normal=seen.normal)
    live = edge_target(q, [shot.face], shot.wrist.image.shape, cfg, raw=True)
    if live is None or not np.linalg.norm(live.xyz - seen.center) < .45:
        return tip, False
    delta = live.xyz - sample.face - cfg['seat_depth_mm'] * (seen.normal - job.n)
    return tip + R.T @ delta, True
