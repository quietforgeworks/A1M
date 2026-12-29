"""Offline candidate wrist poses and exact tip-centered geometry."""
from dataclasses import replace

import numpy as np
from scipy.spatial.transform import Rotation


def dot_postures(held,tip_local,rear_local,tilt):
    """Retain pen-to-jaw geometry when changing paper-side wrist tilt."""
    if not tilt:
        return held
    axis=held@(tip_local-rear_local)
    axis/=np.linalg.norm(axis)
    horizontal=axis.copy()
    horizontal[2]=0.
    n=np.linalg.norm(horizontal)
    if n<1e-5:
        horizontal=np.array([1.,0.,0.])
    else:
        horizontal/=n
    turn_axis=np.cross(axis,horizontal)
    d=np.linalg.norm(turn_axis)
    if d<1e-5:
        return held
    allowable=np.degrees(np.arctan2(abs(axis[2]),n))
    angle=min(float(tilt),allowable)
    return Rotation.from_rotvec(turn_axis/d*np.radians(angle)).as_matrix()@held


def aim_tip(step, rotation, tip_local, paper_xy):
    offset=rotation@tip_local
    xyz=np.r_[np.asarray(paper_xy)-offset[:2],step.grip_mm[2]]
    return replace(step,grip_mm=tuple(xyz),rotation=tuple(map(tuple,rotation)),tip_mm=tuple(xyz+offset))
