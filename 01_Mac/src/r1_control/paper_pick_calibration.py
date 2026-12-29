"""Trial scene-to-wrist alignment for the six-ring pickup cap plane."""

from functools import lru_cache
import json
from pathlib import Path

import numpy as np


@lru_cache(maxsize=1)
def _projection():
    source=Path(__file__).resolve().parents[2]/"相机标定"/"六环取料试验外参.json"
    with source.open() as stream:
        data=json.load(stream)
    matrix=np.asarray(data["camera_projection_P_legacy_world_m"],float)
    if (data["format"]!="640x480" or data["target_plane_height_mm"]!=50.5
            or matrix.shape!=(3,4) or not np.isfinite(matrix).all()):
        raise ValueError("取料试验标定参数无效")
    matrix.setflags(write=False)
    return matrix


def trial_pick_xy(obj, image_size):
    """Project a verified battery cap to tabletop XY in millimetres."""
    cap=np.asarray(obj.get("cap",[]),float)
    if (tuple(image_size)!=(480,640) or cap.shape!=(2,) or not np.isfinite(cap).all()
            or np.any(cap<0.) or np.any(cap>=[640.,480.])
            or not np.isclose(obj.get("z",0.),50.5,atol=.5)):
        raise ValueError("取料试验标定需要 640×480 画面内已确认的电池端帽")
    matrix=_projection()
    homography=np.column_stack((matrix[:,:2],matrix[:,3]+.0505*matrix[:,2]))
    ray=np.linalg.solve(homography,np.r_[cap,1.])
    if not np.isfinite(ray).all() or ray[2]<=1.e-8:
        raise ValueError("电池顶面交点无效")
    return ray[:2]/ray[2]*1000.
