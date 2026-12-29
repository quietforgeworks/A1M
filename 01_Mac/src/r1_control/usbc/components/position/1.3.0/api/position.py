"""Exposure-paired measurements in pixels and millimetres. No arm or command API."""

from ..alignment import Fit
from ..relative_servo import RelativeServo
from ..geometry_usb import edge_target, register_edges, tip_pose
from ..shell_model import registered


def create(geometry, options):
    return Fit(geometry, views=options.views, max_rms_px=options.max_rms_px)


def servo(options):
    return RelativeServo(fresh_ms=options.fresh_ms)


def rim(poses, frames, shape, seed, plane, geometry, face_fit, clock):
    q = poses[-1]
    edges = register_edges(poses, frames, shape, seed.xyz[2], plane=plane)
    if len(edges) < 2 or frames[-1].edge is None:
        return edges, None
    measured = edge_target(q, edges, shape, geometry, raw=True)
    if measured is not None:
        if face_fit is None:
            measured = registered(measured, geometry)
        else:
            measured = face_fit.register(measured, tip_pose(q, geometry)[1], clock.monotonic_ns())
    return edges, measured


def paired_track():
    from ..alignment import PairedEstimate
    return PairedEstimate()
