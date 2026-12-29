"""One optical update per exposure for rendering; no controller state."""

from dataclasses import replace
import math

import numpy as np

from .motion_filter import MotionFilter, pack, noise
from .world_model import normalized


def jaw_side(sleeve,cfg):
    """Signed sleeve offset at the intersection with two measured pads.

    A wrist-camera hand-eye bias affects both sides. Intersect the sleeve
    centreline and the pad line in pixels, then compare two rays at the
    same optical plane. Do not infer a missing pad or assume centring.
    """
    from .geometry_usb import grip_sample
    if (sleeve is None or not sleeve.shoulder_observed or sleeve.bright_transition
            or sleeve.confidence<.7 or sleeve.support<9 or sleeve.wall_rms_px>.85
            or getattr(sleeve,'jaw_confidence',0.)<.70):
        return None
    points=[sleeve.jaw_left_px,sleeve.jaw_right_px,sleeve.jaw_center_px,
            sleeve.top,sleeve.shoulder]
    if any(np.shape(v)!=(2,) for v in points) or not np.isfinite(points).all():return None
    left,right,mid,top,shoulder=np.asarray(points,float)
    u=right-left
    span=np.linalg.norm(u)
    if (not 88.<span<119. or abs(u[1])>6. or u[0]<=0. or
            np.linalg.norm(.5*(left+right)-mid)>1. or not 27.<sleeve.width_px<49.):
        return None
    normal=np.array([-u[1],u[0]])/span
    v=shoulder-top
    height=float(v@normal)
    if not 85.<height<145.:return None
    level=float((mid-top)@normal)
    if not 8.<level<height-8.:return None
    axis=top+v*(level/height)
    if np.linalg.norm(axis-mid)>sleeve.width_px*.45:return None
    a,b=(grip_sample(pt,(1080,1920,3),cfg) for pt in (axis,mid))
    if a is None or b is None or not np.isfinite([a,b]).all():return None
    return float(a[1]-b[1])


def place_in_jaws(sample,side):
    """Register the optical assembly in the CAD hand frame for drawing.

    Move the plug and the face *together*. The pad stays at its FK pose.
    Preserve observed eccentricity, tilt, relative position and gap.
    """
    axis=sample.plug[:,2]
    forward=sample.axes[:,2]
    across=sample.axes[:,1]
    denom=float(axis@forward)
    if side is None or not np.isfinite(side) or denom<.96:return sample
    travel=float((sample.pad-sample.tip)@forward)/denom
    at_pad=sample.tip+axis*travel
    measured=float((at_pad-sample.pad)@across)
    correction=across*(side-measured)
    if not np.isfinite(correction).all() or np.linalg.norm(correction)>9.:return sample
    return replace(sample,tip=sample.tip+correction,
                   target=replace(sample.target,center=sample.target.center+correction))


def optical_pose(sample):
    """Read a matching optical residual once. Never substitute optical depth."""
    source = getattr(sample, "display_measurement", None)
    if source is None or source.stamp != sample.stamp:
        return sample.target
    rel = getattr(sample, "display_relative", None)
    if rel is None or getattr(rel, "stamp_ns", None) != sample.stamp:
        return source
    kind, _, tool = rel.source.partition("+")
    if (kind not in ("obb", "walls", "walls_ends") or
            tool not in ("metal", "sleeve", "stripe_sleeve", "model") or
            (tool=="model" and kind!="obb")):
        return source
    B = source.basis
    raw = np.asarray(rel.raw_mm, float)
    measured = np.array([rel.long_mm, rel.short_mm, rel.gap_mm])
    if (raw.shape != (3,) or not np.isfinite([raw, measured]).all()
            or np.linalg.norm(B.T @ (sample.tip-source.center) - raw) > .05):
        return source
    change = raw[:2] - measured[:2]
    # Occluded endpoints systematically alias the metal wall. A sleeve or
    # single wall can only constrain the transverse axis. The full frame
    # already includes the outline correction, so it is never added again.
    if kind=="obb" and getattr(rel,"support",0)>=14 and np.linalg.norm(change)<=1.25:
        # Four observed aperture edges locate the socket even when the
        # plug itself must use its locked transform. Preserve the model
        # provenance and do not change the displayed axial distance.
        pass
    else:
        if tool != "metal" or kind == "walls":
            change[0] = 0.
        change[abs(change) > .50] = 0.
    return replace(source, center=source.center + B[:, :2] @ change)


class DisplayPose:
    """A stationary/translating Kalman mixture in fixed workbench axes.

    Translation and orientation come from real wrist exposures. Arm motion
    is composed *after* this filter from current encoder kinematics, so it
    never lags behind on a slow optical frame rate.
    """

    def __init__(self):
        self.pose = self.filter = self.pending = None
        self.stamp = 0
        self.relocated = False

    def _start(self, pose):
        self.pose = pose
        self.stamp = pose.stamp
        self.pending = None
        self.filter = MotionFilter(pack(pose, None), self._noise(pose),
                                   accel=350., still=4.0, max_rate=300.)

    @staticmethod
    def _noise(pose):
        return np.maximum(noise(pose), [.17, .17, .27, .135, .20, .20])

    def observe(self, sample):
        self.relocated = False
        raw = optical_pose(sample)
        if raw is None or sample.stamp < self.stamp:
            return None
        if self.pose is None:
            self._start(raw)
        elif sample.stamp > self.stamp:
            old = self.pose
            dt = (sample.stamp-self.stamp)*1.e-9
            if raw.long @ old.long < 0.:
                raw = replace(raw, long=-raw.long)
            moved = np.linalg.norm(raw.center - old.center)
            changed = moved > 6. or raw.long @ old.long < .97 or raw.normal @ old.normal < .99
            if changed or dt > .30:
                self.relocated = True
                self._start(raw)
            else:
                z = pack(raw, self.filter.value[3]/16.5)
                value = self.filter.update(z, dt, self._noise(raw))
                if value is None:
                    prior, self.pending = self.pending, raw
                    if (prior is None or not 0 < raw.stamp-prior.stamp <= 150_000_000
                            or np.linalg.norm(raw.center-prior.center) > 2.5):
                        return None
                    self.relocated = True
                    self._start(raw)
                else:
                    self.pending = None
                    self.stamp = sample.stamp
                    x, y = value[4:6]/16.5
                    normal = normalized(np.array([x, y, math.sqrt(max(0., 1.-x*x-y*y))]))
                    yaw = value[3]/16.5
                    axis = np.array([math.cos(yaw), math.sin(yaw), 0.])
                    axis = normalized(axis - normal*(normal @ axis))
                    self.pose = replace(raw, center=value[:3].copy(), long=axis, normal=normal)
        # Marker vectors start at the measured aperture. Filtered optical
        # centre changes must not translate the actual dots a second time.
        marks=sample.marker_vectors
        measured=getattr(sample,"display_measurement",None)
        if measured is not None and measured.stamp==sample.stamp and np.shape(marks)==(4,3):
            marks=marks+(measured.center-self.pose.center)
        return replace(sample, target=self.pose,marker_vectors=marks,
                       distance=float(np.linalg.norm(sample.tip-self.pose.center)))

