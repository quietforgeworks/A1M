"""Per-consumer, causal state estimates. No device, dispatch or release interface."""

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import json

import numpy as np
from .motion_filter import MotionFilter


@dataclass(frozen=True)
class Options:
    arm: bool
    images: bool
    relative: bool
    reject_isolated_middle: bool
    lateral_assist: bool


@lru_cache(maxsize=1)
def options():
    path = Path(__file__).resolve().parents[4] / "模块配置" / "kalman.json"
    obj = json.loads(path.read_text())
    if (
        type(obj) != dict
        or set(obj) != set(Options.__annotations__)
        or any(type(v) != bool for v in obj.values())
    ):
        raise ValueError("卡尔曼配置字段或类型无效")
    return Options(**obj)


@dataclass(frozen=True)
class Estimate:
    value: np.ndarray
    sigma: np.ndarray
    stamp: int
    count: int
    state: str

    @property
    def measured(self):
        return self.state in ("start", "track", "reacquired")


class Signal:
    """Stationary/moving Kalman mixture. One correction per distinct exposure.

    A gross outlier cannot reset the track on its own. Rejected observations
    never refresh the last accepted timestamp or uncertainty.
    """

    def __init__(self, noise, accel, rate, still, *, gap_ms=220, hold_ms=90, radius=None):
        self.noise = np.asarray(noise, float)
        self.accel, self.rate, self.still = accel, rate, still
        self.gap = int(gap_ms * 1e6)
        self.hold = int(hold_ms * 1e6)
        self.radius = radius
        self.reset()

    def reset(self):
        self.model = self.pending = self.accepted = None
        self.seen = 0

    def _save(self, stamp, state, count):
        self.pending = None
        self.accepted = Estimate(
            self.model.value.copy(), self.model.sigma.copy(), stamp, count, state
        )
        return self.accepted

    def _start(self, z, stamp, why):
        self.model = MotionFilter(
            z, self.noise, accel=self.accel, max_rate=self.rate, still=self.still
        )
        return self._save(stamp, why, 1)

    def display_only(self, stamp):
        a = self.accepted
        if a is None or not 0 <= stamp - a.stamp <= self.hold:
            return None
        return Estimate(a.value, a.sigma, a.stamp, a.count, "held")

    def push(self, stamp, measurement, *, sd=None):
        if not isinstance(stamp, (int, np.integer)) or stamp <= self.seen:
            return None
        stamp = int(stamp)
        self.seen = stamp
        if measurement is None:
            self.pending = None
            return None
        z = np.asarray(measurement, float)
        if z.shape != self.noise.shape or not np.isfinite(z).all():
            self.pending = None
            return None
        a = self.accepted
        if a is None or stamp - a.stamp >= self.gap:
            return self._start(z, stamp, "start")
        dt = (stamp - a.stamp) * 1.0e-9
        if dt < 0.0001:
            return None
        residual = z - a.value - self.model.speed * dt
        plausible = (
            self.radius is None or np.max(abs(residual)) <= self.radius + 0.5 * self.accel * dt * dt
        )
        if plausible and self.model.update(z, dt, sd) is not None:
            return self._save(stamp, "track", a.count + 1)
        pending = self.pending
        self.pending = (stamp, z.copy())
        if pending is not None and 0 < stamp - pending[0] < min(self.gap, 145_000_000):
            # Two agreeing real observations can establish a new track.
            elapsed = (stamp - pending[0]) * 1.0e-9
            tol = 3 * self.noise + min(0.12 * self.rate * elapsed, 0.5 * self.accel * elapsed**2)
            if np.all(abs(z - pending[1]) <= tol):
                return self._start(z, stamp, "reacquired")
        return None


class EncoderTrack:
    """Kalman joint positions in degrees, transported by measured velocities.

    Independent per-axis reception times, no motor references. The rigid tool
    transform is recomputed by FK, never by smoothing rotation matrix entries.
    """

    def __init__(self):
        self.reset()

    def reset(self):
        self.q = self.stamps = self.v = self.pending = self.seen = None
        self.var = np.full(7, 0.006**2)

    def push(self, stamps, degrees, dps=None):
        t = np.asarray(stamps, np.int64)
        z = np.asarray(degrees, float)
        if (
            z.shape != (7,)
            or t.shape != (7,)
            or t.min() <= 0
            or np.ptp(t) > 45_000_000
            or not np.isfinite(z).all()
        ):
            return None
        if dps is None:
            v = np.zeros(7)
        else:
            v = np.asarray(dps, float)
            if v.shape != (7,) or not np.isfinite(v).all():
                return None
        if self.seen is not None and np.any(t <= self.seen):
            return None
        self.seen = t.copy()
        if self.q is None or np.max(t - self.stamps) > 180_000_000:
            self.reset()
            self.q = z.copy()
        else:
            dt = (t - self.stamps) * 1.0e-9
            prediction = self.q + 0.5 * (self.v + v) * dt
            innovation = z - prediction
            # Display only: one implausible packet cannot teleport an arm.
            limit = (
                0.15 + np.maximum(abs(v), abs(self.v)) * dt + 90.0 * dt * dt
                if dps is not None
                else 0.15 + 90.0 * dt
            )
            if np.any(abs(z - self.q) > limit):
                last = self.pending
                self.pending = (t.copy(), z.copy())
                if (
                    last is None
                    or np.any(t <= last[0])
                    or np.max(t - last[0]) > 100_000_000
                    or np.max(abs(z - last[1])) > 0.1
                ):
                    return None
                self.reset()
                self.q = z.copy()
            else:
                # Increase process uncertainty while moving. Published values
                # stay near current feedback and never override a safety check.
                qvar = (0.0015 * np.sqrt(dt / 0.01)) ** 2 + (0.08 * dt * abs(v - self.v)) ** 2
                prior = self.var + qvar
                gain = prior / (prior + 0.006**2)
                estimate = prediction + gain * innovation
                active = (abs(innovation) > 0.03) | (abs(v) > 0.8)
                self.q = np.where(active, z, estimate)
                self.var = np.where(active, 0.006**2, (1 - gain) * prior)
        self.seen = self.stamps = t.copy()
        self.v = v.copy()
        self.pending = None
        return self.q.copy()


class PixelMotion:
    """Constant velocity Kalman model in pixels and pixels per second.

    Unlike the stationary workpiece model, the camera can move continuously.
    Predict only to the timestamp of a real exposure, never past it.
    """

    def __init__(self, value, sigma, rate):
        self.value = value.copy()
        self.speed = np.zeros_like(value)
        self.sigma = sigma.copy()
        self.rate = rate
        self.p = sigma**2
        self.c = np.zeros_like(value)
        self.v = (sigma * 40.0) ** 2
        self.noise = sigma
        self.raw = value.copy()

    def update(self, z, dt, sd):
        std = self.noise if sd is None else np.broadcast_to(sd, z.shape)
        if not np.isfinite(std).all() or np.min(std) <= 0:
            return None
        pred = self.value + dt * self.speed
        diff = z - pred
        # A change of velocity needs higher process variance. The outer
        # innovation gate has already excluded isolated large displacements.
        turning = np.max(abs(diff) / std) > 3.5
        q = (self.noise * (1200.0 if turning else 120.0)) ** 2
        p = self.p + 2 * dt * self.c + dt**2 * self.v + 0.25 * dt**4 * q
        c = self.c + dt * self.v + 0.5 * dt**3 * q
        v = self.v + dt**2 * q
        den = p + std**2
        kp = p / den
        kv = c / den
        self.value = pred + kp * diff
        self.speed = np.clip(self.speed + kv * diff, -self.rate, self.rate)
        if turning:
            # A sudden start or reversal makes the previous velocity unreliable.
            # Do not let a prior velocity drag the displayed point past this image.
            moving = abs(diff) > 3.5 * std
            self.value[moving] = z[moving]
            self.speed[moving] = np.clip((z - self.raw)[moving] / dt, -self.rate, self.rate)
        self.raw = z.copy()
        self.p = np.maximum((1.0 - kp) * p, 1e-10)
        self.c = (1.0 - kp) * c
        self.v = np.maximum(v - kv * c, 1e-10)
        self.sigma = np.sqrt(self.p)
        return self.value


class PixelSignal(Signal):
    def push(self, stamp, measurement, *, sd=None):
        previous = self.accepted
        pending = self.pending
        seen = self.seen
        result = super().push(stamp, measurement, sd=sd)
        if (
            result is not None
            or stamp <= seen
            or self.pending is None
            or pending is None
            or previous is None
        ):
            return result
        # An actual rapid sweep can exceed a single-frame gate. Two
        # consecutive compatible velocities support a new display-only track.
        dt1 = (pending[0] - previous.stamp) * 1e-9
        dt2 = (stamp - pending[0]) * 1e-9
        if not 0.001 <= min(dt1, dt2) <= max(dt1, dt2) < 0.12:
            return None
        z = self.pending[1]
        v1 = (pending[1] - previous.value) / dt1
        v2 = (z - pending[1]) / dt2
        if (
            np.max(abs(v2)) > self.rate
            or np.max(abs(v1)) > self.rate
            or np.any(
                abs(v1 - v2) > 4 * self.noise / min(dt1, dt2) + 0.5 * self.accel * (dt1 + dt2)
            )
        ):
            return None
        result = self._start(z, int(stamp), "reacquired")
        self.model.speed = (v1 + v2) * 0.5
        return result

    def _start(self, z, stamp, why):
        self.model = PixelMotion(z, self.noise, self.rate)
        return self._save(stamp, why, 1)


class ImageTracks:
    """Display positions in native pixels. No extrapolated detection in Snapshot."""

    def __init__(self):
        self.key = None
        self.scene = PixelSignal([0.9, 0.9], 1600.0, 950.0, 36.0, radius=9.0)
        self.wrist = PixelSignal([1.4, 1.4], 4100.0, 1600.0, 65.0, radius=18.0)
        self.grip = PixelSignal([0.85, 0.85], 1800.0, 750.0, 32.0, radius=8.0)
        self.previous = {}
        self.generation = {}
        self.wrist_source = None

    def observe(self, shot, epoch):
        key = (id(shot.cam), epoch, shot.occupied)
        if key != self.key:
            self.scene.reset()
            self.wrist.reset()
            self.grip.reset()
            self.previous.clear()
            self.generation.clear()
            self.key = key
        out = {}
        hidden = getattr(shot, "contact_occluded", False)
        held = getattr(shot, "held", None)
        face = shot.face
        pixel = None
        raw_edge = None
        if not hidden and face is not None and not getattr(face, "recenter_only", False):
            if not getattr(face, "inferred", False):
                pixel = getattr(face, "center", None)
            elif (
                getattr(face, "measured_marks", 0) >= 2
                and getattr(face, "housing", None) is None
                and np.shape(getattr(face, "edge", None)) == (2, 2)
            ):
                raw_edge = np.asarray(face.edge, float).mean(axis=0)
                pixel = raw_edge
        if pixel is not None:
            source = "edge" if raw_edge is not None else "center"
            if source != self.wrist_source:
                self.wrist.reset()
                self.previous.pop("wrist", None)
                self.wrist_source = source
        for role, frame, point in (
            ("scene", shot.scene, shot.point),
            ("wrist", shot.wrist, pixel),
            ("grip", shot.wrist, None if hidden or held is None else getattr(held, "lip", None)),
        ):
            if frame is None:
                continue
            stamp = getattr(frame, "ns", 0)
            track = getattr(self, role)
            gen = getattr(frame, "generation", 0)
            if self.generation.get(role) != gen:
                track.reset()
                self.previous.pop(role, None)
                self.generation[role] = gen
            if stamp == track.seen and role in self.previous:
                reading = self.previous[role]
            else:
                reading = track.push(stamp, point)
                if reading is None:
                    reading = track.display_only(stamp)
                self.previous[role] = reading
            if reading is not None:
                if role == "wrist" and raw_edge is not None and reading.measured:
                    # Apply the measured pair's translation to the drawing only.
                    reading = Estimate(
                        reading.value - raw_edge + face.center,
                        reading.sigma,
                        reading.stamp,
                        reading.count,
                        reading.state,
                    )
                out[role] = reading
            elif point is not None and track.pending is not None:
                # Hold expired. Never repaint a rejected observation as live.
                out[role + "_rejected"] = True
        return out
