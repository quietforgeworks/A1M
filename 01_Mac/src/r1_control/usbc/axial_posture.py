"""Optional seventh-axis posture selection for a verified rolling USB-C entry.

Keep the requested tool frame, axial depth, start reference, rev488 gains and
all effort guards. An unusable alternative leaves the original route intact.
"""
import math
import numpy as np

from transfer import OBS
from ..rev123 import DT, geometry_core
from ..rev123_path import RobotunePath
from .path_safety import verify_usb_trace


def _null_direction(engine, q, tool):
    # The calibrated rigid transform has six independent components. Central
    # differences on all columns avoid Euler singularities and shared IK state.
    h = 1.e-5
    step = h * np.eye(7)
    poses = engine.batch_fk(np.vstack((q + step, q - step)), OBS, tool)
    derivative = (poses[:7] - poses[7:]).T / (2. * h)
    _, singular, vectors = np.linalg.svd(derivative, full_matrices=False)
    if singular[-2] < .001 or singular[-1] > 1.e-7:
        return None
    return vectors[-1]


def _weighted_nodes(engine, nodes, tool, goal):
    kp = np.asarray(engine.params()['kp'], float)
    if kp.shape != (7,) or not np.isfinite(kp).all() or np.min(kp) <= 0.:
        return None
    d = nodes - nodes[0]
    total = d[-1] @ d[-1]
    if total < 1.e-10:
        return None
    v = _null_direction(engine, nodes[0], tool)
    if v is None:
        return None
    # Minimise ||Kp dq|| over the redundant local direction. This is a
    # posture cost only, never a replacement for measured motor feedback.
    w = v * kp**2
    correction = np.outer((d @ w) / (w @ v), v)
    if np.max(abs(correction)) > .035:
        return None
    seed = nodes - correction
    end = engine.solve(seed[-1], OBS, tool, goal, math.radians(2.65))
    if np.max(abs(end - seed[-1])) > .001:
        return None
    progress = (d @ d[-1]) / total
    if np.min(np.diff(progress)) < -1.e-5:
        return None
    # Carry the second-order endpoint error continuously through the knots.
    alt = seed + np.outer(progress**2, end - seed[-1])
    alt[0] = nodes[0]
    alt[-1] = end
    ratio = np.linalg.norm(kp * (end - alt[0])) / np.linalg.norm(kp * d[-1])
    if not np.isfinite(alt).all() or not 0. < ratio <= .99:
        return None
    return alt, float(ratio)


def _axis_trace(engine, q, tool, reference, goal, normal):
    frames = engine.batch_fk(q, OBS, tool)
    if not np.isfinite(frames).all():
        return None
    delta = (frames[:, :3] - reference[:3, 3]) * 1000.
    advance = -delta @ normal
    sideways = delta + np.outer(advance, normal)
    # A Frobenius rotation distance below .00042 implies a turn below .0003 rad.
    turn = np.linalg.norm(frames[:, 3:] - goal[:3, :3].T.ravel(), axis=1)
    if (np.max(np.linalg.norm(sideways, axis=1)) > .04 or
            np.max(turn) > .00042 or np.min(np.diff(advance)) < -.005 or
            np.min(advance) < -.005 or
            np.linalg.norm(frames[-1, :3] - goal[:3, 3]) > .00004):
        return None
    return frames[:, :3]


def prefer_axial(route, nodes, tool, goal, cfg, velocity, *, withdraw):
    """Return a checked alternative or the same unmodified, preflighted route.

    Called only immediately before attaching the live rolling-entry gate.
    Never use on an already active path, seated continuation or withdrawal.
    """
    gate = cfg.get('_rolling_gate')
    if (withdraw or gate is None or not cfg.get('_grasp_model') or
            route.kind != 'MoveL' or not route.protect or route.axis is None or
            route.micro_step is not None or route.free_alignment or route.departing or
            route.entry_gate is not None or route.entry_rejected is not None or
            route.done or route.elapsed != 0. or route.capture_clock is not None):
        return route
    try:
        normal = route.axis
        nodes = np.asarray(nodes, float)
        goal = np.asarray(goal, float)
        tool = np.asarray(tool, float)
        if (normal.shape != (3,) or not np.isfinite(normal).all() or
                normal[2] < .95 or abs(np.linalg.norm(normal) - 1.) > 1.e-6 or
                nodes.ndim != 2 or nodes.shape[1] != 7 or len(nodes) < 2 or
                goal.shape != (4, 4) or tool.shape != (4, 4) or
                not np.isfinite(nodes).all() or not np.isfinite([goal, tool]).all() or
                not np.array_equal(nodes[0], route.start) or
                not np.array_equal(nodes[-1], route.goal) or
                not 3.5 < gate.gap_mm <= 6. or not gate.command_gap_mm > 2.2 or
                gate.allow_entry or gate.crossed):
            return route
        engine = geometry_core()
        command = engine.fk(route.start + OBS, tool)
        measured = engine.fk(route.measured_start + OBS, tool)
        lead = float((measured[:3, 3] - command[:3, 3]) @ normal * 1000.)
        depth = float((command[:3, 3] - goal[:3, 3]) @ normal * 1000.)
        if (not .30 < lead < 2. or not depth > gate.command_gap_mm or
                not .30 < gate.gap_mm - gate.command_gap_mm < 2.):
            return route
        choice = _weighted_nodes(engine, nodes, tool, goal)
        if choice is None:
            return route
        alt, ratio = choice
        candidate = RobotunePath(alt, route.measured_start, velocity, 'MoveL',
                                 protect=True, axis=normal, minimum=route.duration, c3=bool(getattr(route,'spline',None)))
        if (not np.array_equal(candidate.limits, route.limits) or
                not np.array_equal(candidate.start, route.start) or
                candidate.duration > route.duration * 1.15 or
                not candidate.set_capture_clock(.54 if cfg.get('_slow_entry') else .66)):
            return route
        before = _axis_trace(engine, route.samples[:, 0], tool, command, goal, normal)
        after = _axis_trace(engine, candidate.samples[:, 0], tool, command, goal, normal)
        if before is None or after is None:
            return route
        def peak_speed(x):
            return float(np.max(np.linalg.norm(np.diff(x, axis=0), axis=1))) / DT
        if peak_speed(after) > min(.006, peak_speed(before) + 1.e-6):
            return route
        for trace in candidate.validation_paths():
            verify_usb_trace(trace, 'USB-C 入孔构型')
        candidate.lowest_tip = min(float(route.lowest_tip), 26. + 1000. * float(np.min(after[:, 2])))
        candidate.axial_posture = dict(spring_ratio=ratio, lead_mm=lead)
        return candidate
    except (TypeError, ValueError, RuntimeError, ArithmeticError, np.linalg.LinAlgError, AttributeError):
        return route

