"""Measured wrist pose at a row of a 1920x1080 HJ camera exposure.

The row model relates presentation time to recorded per-axis feedback in
the same host clock. It does not move a capture timestamp, make a frame
fresher, infer contact, extrapolate a pose or issue any motor commands.
Use only for a confirmed free-space frame after wrist_source(cam, frame).
"""
from dataclasses import dataclass
from pathlib import Path
import math
import numpy as np

# Fitted on outer background tracks in recordings 1-3. Recording 4 was held
# out. These are effective offsets including bus timing, not sensor specs.
_CENTER_NS = 14_000_000
_LINE_NS = 27_000


def wrist_source(cam, frame):
    """Identify the timed HJ stream. Legacy request timestamps are excluded."""
    from ..usb_web_camera import UsbWebCamera
    bridge = getattr(getattr(cam, 'controller', None), 'http', None)
    device = getattr(bridge, 'wrist', None)
    if (not isinstance(device, UsbWebCamera) or device.mock or
            device.role != 'wrist' or device.device != '0c45:636b' or
            not device.helper or Path(device.helper).name != 'R1WristCamera'):
        return False
    ns = getattr(frame, 'ns', None)
    received = getattr(frame, 'received_ns', None)
    return (getattr(frame, 'wrist_pts', False) is True
            and getattr(getattr(frame, 'image', None), 'shape', ()) == (1080, 1920, 3)
            and isinstance(ns, (int, np.integer)) and ns > 0
            and isinstance(received, (int, np.integer))
            and 0 <= int(received) - int(ns) < 400_000_000)


def row_offset_ns(row_px):
    """Return an effective offset inside the calibrated row band only."""
    try:
        y = float(row_px)
    except (ValueError, TypeError, OverflowError):
        return None
    if not math.isfinite(y) or not 245. <= y <= 970.:
        return None
    return _CENTER_NS + round((y - 540.) * _LINE_NS)


def _joints(q):
    if q is None:
        return None
    try:
        values = np.asarray(q, dtype=float)
    except (TypeError, ValueError, OverflowError):
        return None
    if values.shape != (7,) or not np.isfinite(values).all():
        return None
    return values


def paired_pose(trace, stamp_ns, *, row_px=540., camera='wrist', nominal=None, audit=None, weight=1.):
    """Refine an already valid exposure pair with one nonblocking lookup.

    nominal may be the current frame's validated trace.pose_at(stamp_ns),
    in degrees. Missing nominal data cannot be rescued by a later sample.
    The caller owns stage, device and freshness checks. No queue or sleep.
    Reusing audit accumulates attempted and applied counts within a job.
    """
    if audit is not None:
        audit.update(attempts=audit.get('attempts', 0) + 1,
                     used=audit.get('used', 0), applied=False, offset_ms=0.,
                     delta_deg=[0.] * 7, reason='missing_original')
    if (not isinstance(stamp_ns, (int, np.integer)) or stamp_ns <= 0 or
            trace is None or getattr(trace, 'error', None)):
        return None
    stamp_ns = int(stamp_ns)
    base = _joints(trace.pose_at(stamp_ns) if nominal is None else nominal)
    if base is None:
        return None
    delta = row_offset_ns(row_px) if camera == 'wrist' else None
    if (delta is None or not isinstance(weight, (float, int, np.floating))
            or not 0. < weight <= 1. or round(delta * float(weight)) <= 0):
        if audit is not None:
            audit['reason'] = 'outside_model'
        return base
    delta = round(delta * float(weight))
    newer = _joints(trace.pose_at(stamp_ns + delta))
    if newer is None:
        if audit is not None:
            audit['reason'] = 'missing_bracket'
        return base
    if audit is not None:
        audit.update(used=audit['used'] + 1, applied=True, offset_ms=delta / 1.e6,
                     delta_deg=(newer - base).tolist(), reason='paired')
    return newer


@dataclass(frozen=True)
class _Transition:
    key: tuple
    stamp: int
    weight: float = 0.
    base: np.ndarray | None = None
    result: np.ndarray | None = None
    row: float | None = None
    gap: float | None = None


def _source_key(job, shot):
    cam = getattr(shot, 'cam', None)
    frame = getattr(shot, 'wrist', None)
    bridge = getattr(getattr(cam, 'controller', None), 'http', None)
    device = getattr(bridge, 'wrist', None)
    return (id(cam), getattr(cam, 'epoch', None), getattr(frame, 'generation', None),
            id(device), getattr(device, 'epoch', None), id(getattr(job, 'effort', None)))


def transition_reset(job, shot, nominal):
    """Remember that this exposure did not use the row model. Never wait."""
    old = getattr(job, '_wrist_transition', None)
    stamp = getattr(getattr(shot, 'wrist', None), 'ns', None)
    if not isinstance(stamp, (int, np.integer)) or stamp <= 0:
        job._wrist_transition = None
        return nominal
    key = _source_key(job, shot)
    if old is not None and old.key == key and stamp < old.stamp:
        return nominal
    job._wrist_transition = _Transition(key, int(stamp))
    return nominal


def transition_pose(job, shot, nominal, row_px, gap):
    """Taper the lookup time for an eligible four-mark free-space view.

    The caller enforces the face and free-motion conditions. Keep the
    calibrated offset inside the open 18–45 mm band. Taper over 5 mm at
    either end and allow at most half a step between unique observations.
    Only a successful bracket starts the next step. No images are cached.
    """
    frame = getattr(shot, 'wrist', None)
    cam = getattr(shot, 'cam', None)
    trace = getattr(job, 'effort', None)
    base = _joints(nominal)
    if (base is None or trace is None or getattr(trace, 'error', None)
            or cam is not getattr(getattr(job, 'd', None), 'cam', None)
            or not wrist_source(cam, frame) or not 0. <= getattr(frame, 'age', 1.) < .23
            or not isinstance(gap, (float, int, np.floating)) or not 18. < gap < 45.
            or row_offset_ns(row_px) is None):
        return transition_reset(job, shot, nominal)
    stamp = int(frame.ns)
    key = _source_key(job, shot)
    old = getattr(job, '_wrist_transition', None)
    prior = 0.
    if old is not None and old.key == key:
        if stamp < old.stamp:
            return nominal
        if stamp == old.stamp:
            # Re-reading the same physical frame cannot raise its weight,
            # query a later sensor bracket, or apply an offset twice.
            if (old.result is not None and old.row == row_px and old.gap == gap
                    and np.array_equal(base, old.base)):
                return old.result.copy()
            return nominal
        if stamp - old.stamp <= 200_000_000:
            prior = old.weight
    weight = float(min(1., (gap - 18.) / 5., (45. - gap) / 5., prior + .5))
    audit = getattr(job, '_exposure_audit', None)
    if audit is None:
        audit = job._exposure_audit = {}
    corrected = paired_pose(trace, stamp, row_px=row_px, nominal=base,
                            audit=audit, weight=weight)
    applied = bool(audit['applied'] and corrected is not None)
    audit.update(stamp_ns=stamp, row_px=float(row_px), gap_mm=float(gap),
                 weight=weight if applied else 0., raw_offset_ms=row_offset_ns(row_px)/1.e6)
    if not applied:
        return transition_reset(job, shot, nominal)
    audit['tapered'] = audit.get('tapered', 0) + int(weight < 1.)
    audit['max_offset_ms'] = max(audit.get('max_offset_ms', 0.), audit['offset_ms'])
    audit['max_delta_deg'] = max(audit.get('max_delta_deg', 0.), max(map(abs, audit['delta_deg'])))
    job._wrist_transition = _Transition(key, stamp, weight, base.copy(), corrected.copy(),
                                       float(row_px), float(gap))
    return corrected
