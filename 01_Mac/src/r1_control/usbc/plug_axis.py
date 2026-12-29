"""Per-grasp orientation of the *connector* in the fixed gripper frame.

X runs toward the lip. Positive yaw about the local Z axis tips X toward Y.
The second tilt is not observable from successive identical in-hand views.
"""
from collections import deque
import math
import numpy as np

def local_rotation(cfg):
    a=float(cfg.get('_plug_tilt_deg',0.))
    # An unmeasured component is a geometric prior, not a vision result.
    b=cfg.get('_plug_depth_deg')
    b=float(b) if b is not None and cfg.get('_depth_axis_verified',False) else 0.
    if not math.isfinite(a+b) or abs(a)>5. or abs(b)>5.:
        raise ValueError('插头倾角超出已验证范围，重新夹持')
    a,b=math.radians(a),math.radians(b)
    c,s=math.cos(a),math.sin(a)
    h,v=math.cos(b),math.sin(b)
    return np.array([[c*h,-s,-c*v],[s*h,c,-s*v],[v,0.,h]])

def plug_rotation(hand_R,cfg):
    return np.asarray(hand_R)@local_rotation(cfg)

def hand_rotation(plug_R,cfg):
    return np.asarray(plug_R)@local_rotation(cfg).T

class PlugAxisFilter:
    """Estimate only during free observation; freeze from approach until separation."""
    def __init__(self):
        self.rows=deque(maxlen=7)
        self.last_ns=0
        self.ready=False
        self.estimate=None
        self.previous=None
        self.logged=None
        self.sigma=None

    def add(self,shot):
        frame=getattr(shot,'wrist',None)
        stamp=int(getattr(frame,'ns',0))
        if stamp<=self.last_ns:return False
        if stamp-self.last_ns>320_000_000:self.rows.clear()
        self.last_ns=stamp
        s=getattr(shot,'sleeve',None)
        seat=getattr(shot,'seat',None)
        if (not 0<=getattr(frame,'age',1.)<.23 or s is None or getattr(shot,'held',None) is None
            or not getattr(s,'shoulder_observed',False) or getattr(s,'bright_transition',False)
            or (seat and (seat.obstructed or seat.hidden or seat.seated))
            or getattr(s,'confidence',0.)<.65 or getattr(s,'support',0)<6
            or getattr(s,'wall_rms_px',10.)>.90):
            self.rows.clear();return False
        theta=float(s.tilt_deg);width=float(s.width_px)
        if not np.isfinite([theta,width]).all() or not 27.<width<57.:
            self.rows.clear();return False
        self.rows.append((stamp,theta,width,float(s.confidence)))
        return True

    def commit(self,cfg,log):
        if len(self.rows)<3:return False
        valid=[x for x in self.rows if self.last_ns-x[0]<350_000_000]
        if len(valid)<3:return False
        ts,a,w,confidence=map(np.asarray,zip(*valid))
        median=float(np.median(a))
        mad=float(1.4826*np.median(abs(a-median)))
        good=(abs(a-median)<=.42)&(abs(w-np.median(w))<=1.5)
        if not good[-1] or good.sum()<3 or np.ptp(a[good])>.65 or mad>.30:return False
        observed=float(np.median(a[good]))
        if abs(observed)>5.:raise RuntimeError('插头在爪内明显歪斜，请重新夹持后再继续')
        # Avoid chasing a fraction of a pixel. Limit a new free-space
        # orientation update to an independently stable change of grip.
        deadband=max(.25,1.4*mad)
        aim=0. if abs(observed)<deadband else observed
        current=float(cfg.get('_plug_tilt_deg',0.))
        if self.ready and abs(aim-current)<.38:aim=current
        self.ready=True;self.sigma=max(.06,mad);self.estimate=observed
        cfg['_plug_angle_observed']=True
        cfg['_plug_tilt_deg']=aim
        cfg['_plug_axis_scatter_deg']=self.sigma
        cfg['_plug_depth_deg']=None
        cfg['_depth_axis_verified']=False
        note=round(aim,2)
        if self.logged!=note:
            log('plug_axis',estimate_deg=observed,applied_deg=aim,scatter_deg=self.sigma,
                orthogonal_deg=None,support=int(good.sum()),confidence=float(np.median(confidence[good])),
                last_ns=int(ts[-1]))
            self.logged=note
        return abs(aim-current)>1.e-8
