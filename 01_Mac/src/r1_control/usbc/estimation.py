"""Per-consumer, causal state estimates. No device, dispatch or release interface."""
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import json
import math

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
    path=Path(__file__).resolve().parents[4]/"模块配置"/"kalman.json"
    obj=json.loads(path.read_text())
    if type(obj)!=dict or set(obj)!=set(Options.__annotations__) or any(type(v)!=bool for v in obj.values()):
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
        return self.state in ("start","track","reacquired")


class Signal:
    """Stationary/moving Kalman mixture. One correction per distinct exposure.

    A gross outlier cannot reset the track on its own. Rejected observations
    never refresh the last accepted timestamp or uncertainty.
    """
    def __init__(self, noise, accel, rate, still, *, gap_ms=220, hold_ms=90, radius=None):
        self.noise=np.asarray(noise,float)
        self.accel,self.rate,self.still=accel,rate,still
        self.gap=int(gap_ms*1e6)
        self.hold=int(hold_ms*1e6)
        self.radius=radius
        self.reset()

    def reset(self):
        self.model=self.pending=self.accepted=None
        self.seen=0

    def _save(self,stamp,state,count):
        self.pending=None
        self.accepted=Estimate(self.model.value.copy(),self.model.sigma.copy(),stamp,count,state)
        return self.accepted

    def _start(self,z,stamp,why):
        self.model=MotionFilter(z,self.noise,accel=self.accel,max_rate=self.rate,still=self.still)
        return self._save(stamp,why,1)

    def display_only(self,stamp):
        a=self.accepted
        if a is None or not 0<=stamp-a.stamp<=self.hold:return None
        return Estimate(a.value,a.sigma,a.stamp,a.count,"held")

    def push(self,stamp,measurement,*,sd=None):
        if not isinstance(stamp,(int,np.integer)) or stamp<=self.seen:return None
        stamp=int(stamp)
        self.seen=stamp
        if measurement is None:
            self.pending=None
            return None
        z=np.asarray(measurement,float)
        if z.shape!=self.noise.shape or not np.isfinite(z).all():
            self.pending=None
            return None
        a=self.accepted
        if a is None or stamp-a.stamp>=self.gap:
            return self._start(z,stamp,'start')
        dt=(stamp-a.stamp)*1.e-9
        if dt<.0001:return None
        residual=z-a.value-self.model.speed*dt
        plausible=(self.radius is None or np.max(abs(residual))<=self.radius+.5*self.accel*dt*dt)
        if plausible and self.model.update(z,dt,sd) is not None:
            return self._save(stamp,'track',a.count+1)
        pending=self.pending
        self.pending=(stamp,z.copy())
        if pending is not None and 0<stamp-pending[0]<min(self.gap,145_000_000):
            # Two agreeing real observations can establish a new track.
            elapsed=(stamp-pending[0])*1.e-9
            tol=3*self.noise+min(.12*self.rate*elapsed, .5*self.accel*elapsed**2)
            if np.all(abs(z-pending[1])<=tol):
                return self._start(z,stamp,'reacquired')
        return None


class EncoderTrack:
    """Kalman joint positions in degrees, transported by measured velocities.

    Independent per-axis reception times, no motor references. The rigid tool
    transform is recomputed by FK, never by smoothing rotation matrix entries.
    """
    def __init__(self):
        self.reset()

    def reset(self):
        self.q=self.stamps=self.v=self.pending=None
        self.var=np.full(7,.006**2)

    def push(self,stamps,degrees,dps=None):
        t=np.asarray(stamps,np.int64)
        z=np.asarray(degrees,float)
        if (z.shape!=(7,) or t.shape!=(7,) or t.min()<=0 or np.ptp(t)>45_000_000
                or not np.isfinite(z).all()):return None
        if dps is None:
            v=np.zeros(7)
        else:
            v=np.asarray(dps,float)
            if v.shape!=(7,) or not np.isfinite(v).all():return None
        if self.stamps is not None and np.any(t<=self.stamps):return None
        if self.q is None or np.max(t-self.stamps)>180_000_000:
            self.reset()
            self.q=z.copy()
        else:
            dt=(t-self.stamps)*1.e-9
            prediction=self.q+.5*(self.v+v)*dt
            innovation=z-prediction
            # Display only: one implausible packet cannot teleport an arm.
            if np.any(abs(z-self.q) > .15+np.maximum(abs(v),90.)*dt):
                last=self.pending
                self.pending=(t.copy(),z.copy())
                if (last is None or np.any(t<=last[0]) or np.max(t-last[0])>100_000_000
                        or np.max(abs(z-last[1]))>.1):return None
                self.reset()
                self.q=z.copy()
            else:
                # Increase process uncertainty while moving. Published values
                # stay near current feedback and never override a safety check.
                qvar=(.0015*np.sqrt(dt/.01))**2+(.08*dt*abs(v-self.v))**2
                prior=self.var+qvar
                gain=prior/(prior+.006**2)
                estimate=prediction+gain*innovation
                active=(abs(innovation)>.03)|(abs(v)>.8)
                self.q=np.where(active,z,estimate)
                self.var=np.where(active,.006**2,(1-gain)*prior)
        self.stamps=t.copy()
        self.v=v.copy()
        self.pending=None
        return self.q.copy()


class ImageTracks:
    """Display positions in native pixels. No extrapolated detection in Snapshot."""
    def __init__(self):
        self.key=None
        self.scene=Signal([.9,.9],1600.,950.,36.,radius=9.)
        self.wrist=Signal([1.4,1.4],4100.,1600.,65.,radius=18.)
        self.grip=Signal([.85,.85],1800.,750.,32.,radius=8.)
        self.previous={}

    def observe(self,shot,epoch):
        key=(id(shot.cam),epoch,getattr(shot.scene,'generation',0),getattr(shot.wrist,'generation',0),shot.occupied)
        if key!=self.key:
            self.scene.reset();self.wrist.reset();self.grip.reset()
            self.previous.clear()
            self.key=key
        out={}
        hidden=getattr(shot,'contact_occluded',False)
        held=getattr(shot,'held',None)
        face=shot.face
        for role,frame,point in (
            ('scene',shot.scene,shot.point),
            ('wrist',shot.wrist,None if hidden or face is None or getattr(face,'recenter_only',False)
                 or getattr(face,'inferred',False) else getattr(face,'center',None)),
            ('grip',shot.wrist,None if hidden or held is None else getattr(held,'lip',None))):
            if frame is None:continue
            stamp=getattr(frame,'ns',0)
            track=getattr(self,role)
            if stamp==track.seen and role in self.previous:
                reading=self.previous[role]
            else:
                reading=track.push(stamp,point)
                if reading is None:reading=track.display_only(stamp)
                self.previous[role]=reading
            if reading is not None:out[role]=reading
        return out
