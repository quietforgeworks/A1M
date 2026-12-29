"""Parallel equivalent of the original full-path joint limit / singular value checks."""
import numpy as np
from transfer import OBS
from ..rev123 import geometry_core

def verify_usb_trace(qpath,tag):
    data=np.asarray(qpath,dtype=float)
    if data.ndim!=2 or data.shape[1]!=7:raise RuntimeError(tag+' 关节曲线无效')
    reason=geometry_core().path_check(np.radians(data),OBS)
    if reason:
        raise RuntimeError(tag+'：'+{1:'关节曲线无效',2:'关节曲线不连续',3:'关节路径余量不足',4:'路径接近奇异位'}[reason])
    return {}
