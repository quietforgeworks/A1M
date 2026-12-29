"""Current-exposure optical registration. No commands or entry decisions."""

from collections import deque
from dataclasses import asdict, dataclass
import math
import numpy as np
import wrist

from .alignment import axes
from .axis_vision import _image_points, _sample_rim, _edges, _ends, _tool_observation
from .fixed_grip import paint_features, projected_lip
from .grasp_reference import landmarks, predict
from .geometry_usb import camera, delta
from .motion_filter import MotionFilter
from .plug_axis import plug_rotation
from .plug_model import measure_lip, _centres
from .relative_obb import detect_obb
from .wrist_lens import rays


@dataclass(frozen=True)
class RelativeReading:
    stamp_ns: int
    long_mm: float
    short_mm: float
    gap_mm: float
    axis_error_deg: float
    metal_px: float | None
    metal_mm: float | None
    sleeve_gap_mm: float | None
    drift_mm: tuple | None
    descent_mm: float | None
    source: str
    support: int
    reason: str
    steerable: tuple
    raw_mm: tuple
    angle_source: str
    red_visible: bool

    def as_dict(self):
        return asdict(self)


def _intersect(C, K, pixels, point, normal):
    ray = rays(np.asarray(pixels, float).reshape(-1, 2), K, wrist.D)
    if ray is None:
        return None
    direction = np.column_stack((ray, np.ones(len(ray)))) @ C[:3, :3].T
    den = direction @ normal
    if np.any(abs(den) < 0.18):
        return None
    scale = ((point - C[:3, 3]) @ normal) / den
    if np.min(scale) < 25.0 or np.max(scale) > 450.0:
        return None
    return C[:3, 3] + direction * scale[:, None]


def _visible(shot, sleeve, C, K, tip, plug, cfg, lip_observation):
    """Measure a visible shank only between actual image transitions."""
    if sleeve is None:
        return None, None
    seat = getattr(shot, "seat", None)
    length = getattr(seat, "visible_metal_px", None)
    axis = sleeve.shoulder - sleeve.top
    if getattr(seat, "hidden", False):
        return None, None
    if lip_observation is not None and lip_observation.stamp_ns == shot.wrist.ns:
        lip = lip_observation.lip_px
        length = float(np.linalg.norm(lip - sleeve.shoulder))
    elif length is not None and 0.0 < length < 55.0 and seat.stamp == shot.wrist.ns:
        lip = sleeve.shoulder + axis * (length / axis[1])
        length = float(np.linalg.norm(lip - sleeve.shoulder))
    else:
        return None, None
    face = tip + plug[:, 2] * (0.5 * cfg.get("plug_width_mm", 8.25))
    samples = _intersect(C, K, [sleeve.shoulder, lip], face, plug[:, 2])
    if samples is None:
        return float(length), None
    amount = float((samples[1] - samples[0]) @ plug[:, 0])
    return float(length), amount if 0.0 < amount < 8.0 else None


def _shoulder_gap(sleeve, tip, port, plug, B, C, K, cfg):
    if sleeve is None:
        return None
    # Calibrated zero is the measured free-grip shoulder, not the current
    # end of a disappearing metal segment. Keep the same depth plane.
    point = tip - plug[:, 0] * 6.65
    reference = cfg.get("_grasp_shoulder")
    if np.shape(reference) == (2,) and np.isfinite(reference).all():
        if np.linalg.norm(sleeve.shoulder - reference) > 5.0:
            return None
        plane = point + plug[:, 2] * (0.5 * cfg.get("plug_width_mm", 8.25))
        samples = _intersect(C, K, [reference, sleeve.shoulder], plane, plug[:, 2])
        if samples is None:
            return None
        point = point + samples[1] - samples[0]
    return float((point - port) @ B[:, 2])


def _sleeve(shot):
    s = getattr(shot, "sleeve", None)
    if (
        not s
        or not s.shoulder_observed
        or s.confidence < 0.65
        or getattr(s, "bright_transition", False)
        or not np.isfinite([s.top, s.shoulder]).all()
        or not 80.0 < s.shoulder[1] - s.top[1] < 153.0
    ):
        return None
    return s


def _wall_position(shot, target, B, rotation, cfg, C, K):
    """A single visible end never establishes the longitudinal centre."""
    tool = _tool_observation(shot, K, cfg, rotation, B)
    if tool is None:
        return None
    adjust, kind, _, pin, end, slope = tool
    patch = _sample_rim(shot.wrist.image, C, K, target.xyz, B)
    if patch is None:
        return None
    gray, uv, scales = patch
    if min(scales) < 3.6:
        return None
    walls = _edges(gray, uv, (pin, end, slope))
    if walls is None:
        return None
    midpoint, spread, count, covered = walls
    marks = _ends(gray, covered, midpoint)
    if not marks:
        return None
    both = len(marks) == 2 and 5.8 <= marks[1] - marks[0] <= 9.6 and abs(np.mean(marks)) <= 1.0
    offset = np.array([float(np.mean(marks)) if both else 0.0, midpoint])
    return target.xyz + B[:, :2] @ offset, adjust, kind, int(count), (bool(both), True)


def _port(shot, target, C, K, B, outline):
    face = shot.face
    stamp = shot.wrist.ns
    pair = getattr(face, "edge", None)
    complete = (
        face.measured_marks == 4
        and not getattr(face, "inferred", True)
        and getattr(face, "slot", False)
        and getattr(face, "rim", None) is not None
    )
    if complete:
        corners = np.asarray(face.corners, float)
        if corners.shape != (4, 2):
            return None
        if pair is None:
            edges = corners.reshape(2, 2, 2)
            pair = edges[np.argmax(edges[:, :, 1].mean(axis=1))]
    if np.shape(pair) != (2, 2) or not np.isfinite(pair).all():
        return None
    projected = _image_points(C, K, target.points[:4])
    if projected is None:
        return None
    row = projected.reshape(2, 2, 2)
    near = row[np.argmax(row[:, :, 1].mean(axis=1))]
    observed = np.asarray(pair, float)
    error = near[near[:, 0].argsort()] - observed[observed[:, 0].argsort()]
    if np.max(np.linalg.norm(error, axis=1)) > 3.0:
        return None
    if complete:
        box = detect_obb(shot.wrist.image, corners, stamp)
        if box is not None:
            points = _intersect(
                C,
                K,
                [box.center, box.center + box.axis_px * box.length_px * 0.5],
                target.xyz,
                B[:, 2],
            )
            if points is not None and np.linalg.norm(points[0] - target.xyz) < 1.25:
                direction = B.T @ (points[1] - points[0])
                angle = delta(math.atan2(direction[1], direction[0]), 0.0)
                if abs(angle) < math.radians(12.0):
                    return points[0], angle, "obb", box.support, (True, True)
    # A currently measured pair can corroborate the already registered
    # target. Never add a stored outline correction to final_target again.
    if outline is not None and outline.stamp == stamp:
        long = outline.long_source == "registered_rim" and outline.long_correction_mm is not None
        short = (
            getattr(outline, "width_source", "sides") == "sides"
            and outline.side_correction_mm is not None
        )
        if long or short:
            return target.xyz, 0.0, "registered_outline", 2, (long, short)
    return target.xyz, 0.0, "markers", 2, (False, False)


class RelativeServo:
    """Only fresh, measured and directionally corroborated planar innovations."""

    def __init__(self, *, fresh_ms=150):
        self.fresh_ms = fresh_ms
        self.key = None
        self.stamp = 0
        self.used = 0
        self.reading = None
        self._clear()

    def _clear(self):
        self.history = deque(maxlen=3)
        self.filter = None
        self.previous = None
        self.source = None
        self.reference = None

    def observe(self, shot, q, target, tip, rotation, cfg, now_ns, *, free, outline=None):
        w = getattr(shot, "wrist", None)
        stamp = int(getattr(w, "ns", 0))
        key = (id(getattr(shot, "cam", None)), getattr(w, "generation", 0), cfg.get("_paired_grip"))
        if key != self.key:
            self.__init__(fresh_ms=self.fresh_ms)
            self.key = key
        if (
            stamp == self.stamp
            and free
            and 0 <= now_ns - stamp < self.fresh_ms * 1_000_000
            and not getattr(shot, "contact_occluded", False)
            and not getattr(getattr(shot, "seat", None), "obstructed", False)
        ):
            return self.reading
        self.reading = None
        face = getattr(shot, "face", None)
        seat = getattr(shot, "seat", None)
        if (
            stamp <= self.stamp
            or not 0 <= now_ns - stamp < 180_000_000
            or not 0 <= getattr(w, "age", 0.0) < 0.18
            or getattr(getattr(w, "image", None), "shape", None) != (1080, 1920, 3)
            or target is None
            or face is None
            or getattr(face, "measured_marks", 0) < 2
            or getattr(face, "recenter_only", False)
            or getattr(face, "housing", None) is not None
            or getattr(shot, "occupied", False)
            or getattr(shot, "contact_occluded", False)
            or getattr(seat, "obstructed", False)
            or (seat is not None and seat.stamp != stamp)
            or np.shape(q) != (7,)
            or np.shape(tip) != (3,)
            or np.shape(rotation) != (3, 3)
            or not all(np.isfinite(x).all() for x in (q, tip, rotation, target.xyz))
        ):
            self._clear()
            return None
        dt = (stamp - self.stamp) * 1.0e-9
        self.stamp = stamp
        if dt > 0.16:
            self._clear()
        C, K = camera(q, w.image.shape)
        B = axes(target)
        plug = plug_rotation(rotation, cfg)
        raw = B.T @ (tip - target.xyz)
        if (
            not np.isfinite(raw).all()
            or not -9.0 < raw[2] < 32.0
            or np.linalg.norm(raw[:2]) > 22.0
            or -plug[:, 0] @ B[:, 2] < 0.96
        ):
            self._clear()
            return None
        socket = _port(shot, target, C, K, B, outline)
        if socket is None:
            self._clear()
            return None
        port, theta, source, support, valid = socket
        sleeve = _sleeve(shot)
        red = paint_features(shot) if sleeve is not None else None
        exposed = (
            free
            and not getattr(face, "terminal_only", False)
            and not any(getattr(seat, k, False) for k in ("hidden", "entering", "seated"))
        )
        lip = measure_lip(shot, cfg) if exposed and sleeve is not None else None
        metal_px, metal_mm = _visible(shot, sleeve, C, K, tip, plug, cfg, lip)
        point = tip
        evidence = "model"
        if lip is not None and lip.stamp_ns == stamp and lip.confidence >= 0.65:
            # Use the calibrated lip plane. The observed near metal wall
            # and the actual end centre differ by half a shell width.
            change = lip.center_xy_mm - np.array([cfg["tip_mm"], cfg["tip_side_mm"]])
            if np.isfinite(change).all() and abs(change[0]) < 1.3 and abs(change[1]) < 0.75:
                if not cfg.get("_fixed_tip") and not cfg.get("_grasp_model"):
                    point = tip + rotation[:, 1] * change[1]
                evidence = "metal"
        if (
            source != "obb"
            and exposed
            and sleeve is not None
            and 1.0 < raw[2] < 18.0
            and np.linalg.norm(raw[:2]) < 8.0
        ):
            wall = _wall_position(shot, target, B, rotation, cfg, C, K)
            if wall is not None:
                port, adjust, kind, support, seen = wall
                if evidence == "model":
                    point = tip + B[:, :2] @ adjust
                    evidence = "metal" if kind == "lip" else "sleeve"
                valid = (seen[0] or valid[0], True)
                source = "walls_ends" if seen[0] else "walls"
        if red is not None and evidence != "metal" and exposed and cfg.get("_marked_grip"):
            points = landmarks(sleeve)
            fit = predict(points, stamp) if points is not None else None
            pixel = projected_lip(fit, red) if fit is not None else None
            projected = _centres(pixel, w.image.shape, cfg) if pixel is not None else None
            if projected is not None:
                shift = float(projected[0][1] - cfg["tip_side_mm"])
                if abs(shift) < 0.45:
                    point = tip + rotation[:, 1] * shift
                    evidence = "stripe_sleeve"
        if evidence == "model" and sleeve is not None and cfg.get("_fixed_tip"):
            reference = cfg.get("_grasp_shoulder")
            if np.shape(reference) == (2,) and np.linalg.norm(sleeve.shoulder - reference) < 3.0:
                # A shoulder alone can constrain transverse motion only.
                xy = _intersect(C, K, [reference, sleeve.shoulder], tip, B[:, 2])
                if xy is not None:
                    across = float((xy[1] - xy[0]) @ B[:, 1])
                    if abs(across) < 0.5:
                        point = tip + across * B[:, 1]
                        evidence = "sleeve"
        measured = B.T @ (point - port)
        sleeve_gap = _shoulder_gap(sleeve, tip, port, plug, B, C, K, cfg)
        twist = math.radians(cfg.get("plug_twist_deg", 0.0))
        width = plug[:, 2] * math.cos(twist) + plug[:, 1] * math.sin(twist)
        angle = math.degrees(delta(math.atan2(width @ B[:, 1], width @ B[:, 0]), theta))
        provenance = (source, evidence, exposed)
        if self.source != provenance or (
            self.previous is not None
            and (
                self.previous[1][:, 0] @ B[:, 0] < 0.998
                or self.previous[1][:, 2] @ B[:, 2] < 0.999
                or np.linalg.norm(port - self.previous[0]) > 2.0
            )
        ):
            self._clear()
        self.source = provenance
        direct = np.array([valid[0] and evidence == "metal", valid[1] and evidence != "model"])
        if self.filter is None or self.filter.update(measured, dt) is None:
            self.filter = MotionFilter(measured, [0.22, 0.15, 0.32], accel=350.0, max_rate=120.0)
            self.history.clear()
            self.reference = None
        self.previous = (port.copy(), B.copy())
        self.history.append((measured.copy(), direct))
        drift = descent = None
        if evidence != "model":
            if self.reference is None or measured[2] > self.reference[2] + 0.15:
                self.reference = measured.copy()
            travel = float(self.reference[2] - measured[2])
            if travel >= 0.2:
                drift = tuple(map(float, measured[:2] - self.reference[:2]))
                descent = travel
        steerable = np.zeros(2, bool)
        if exposed and 2.4 < raw[2] < 15.0 and abs(angle) < 2.0 and len(self.history) == 3:
            values = np.array([v[:2] for v, _ in self.history])
            steerable = (
                np.all([v for _, v in self.history], axis=0)
                & (np.ptp(values, axis=0) < 0.35)
                & (measured[:2] * raw[:2] > 0)
                & (abs(measured[:2] - raw[:2]) <= 0.55)
                & (self.filter.value[:2] * measured[:2] > 0)
            )
        reason = "" if steerable.any() else "observation_only"
        if not exposed:
            reason = "contact_or_occlusion"
        elif evidence == "model":
            reason = "tip_not_measured"
        elif source == "markers":
            reason = "marker_reference_only"
        self.reading = RelativeReading(
            stamp,
            float(measured[0]),
            float(measured[1]),
            float(measured[2]),
            angle,
            metal_px,
            metal_mm,
            sleeve_gap,
            drift,
            descent,
            source + "+" + evidence,
            support,
            reason,
            tuple(map(bool, steerable)),
            tuple(map(float, raw)),
            "aperture" if source == "obb" else "registered_frame",
            red is not None,
        )
        return self.reading

    def steer(self, a, b, stamp_ns, now_ns):
        obs = self.reading
        if (
            obs is None
            or self.used >= stamp_ns
            or obs.stamp_ns != stamp_ns
            or not 0 <= now_ns - stamp_ns < self.fresh_ms * 1_000_000
            or not any(obs.steerable)
        ):
            return a, b
        self.used = stamp_ns
        result = [a, b]
        for k, current in enumerate((a, b)):
            optical = self.filter.value[k]
            if (
                not obs.steerable[k]
                or not np.isfinite(current)
                or current * optical <= 0
                or abs(current - optical) > 0.55
                or abs(current) < 0.12
            ):
                continue
            # An upstream observation from this same exposure may already
            # have shifted the nominal value. Apply only the remainder.
            raw = obs.raw_mm[k]
            innovation = float(np.clip(0.35 * (optical - raw), -0.10, 0.10))
            applied = current - raw
            if applied * innovation > 0.0:
                if abs(applied) >= abs(innovation):
                    continue
                innovation -= applied
            result[k] = float(current + innovation)
        return tuple(result)
