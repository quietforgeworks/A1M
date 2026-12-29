"""Two-mode interacting Kalman filter for a single measured rigid body.

The still model damps velocity during contact-free stationary observation.
The translating model follows movement with acceleration process noise.
Both share positions and velocities, including angle components after
unwrapping. No motor interface; prediction is never a measurement.
"""
from __future__ import annotations
import math
import numpy as np

class MotionFilter:
    def __init__(self,sample,noise,*,accel=650.,max_rate=220.,still=9.):
        sample=np.asarray(sample,float)
        scale=np.broadcast_to(np.asarray(noise,float),sample.shape)
        if (sample.ndim!=1 or not np.isfinite(sample).all() or not np.all(scale>0)
            or not np.isfinite(scale).all()):raise ValueError('跟踪输入无效')
        self.initial=scale.copy()
        self.x=np.vstack([sample,sample])
        self.v=np.zeros_like(self.x)
        self.p=np.vstack([scale**2,scale**2])
        self.c=np.zeros_like(self.x)
        self.r=np.vstack([(scale*2.)**2,(scale*70.)**2])
        self.weights=np.array([.9,.1])
        self.accel=np.array([still,accel])[:,None]
        self.max_rate=max_rate
        self.value=sample.copy()
        self.speed=np.zeros_like(sample)
        self.sigma=scale.copy()
        self.distance=0.
    def update(self,measurement,dt,noise=None):
        y=np.asarray(measurement,float)
        if (y.shape!=self.value.shape or not np.isfinite(y).all()
            or not .0001<=dt<=.4):return None
        sd=self.initial if noise is None else np.asarray(noise,float)
        if not np.isfinite(sd).all() or np.min(sd)<=0.:return None
        # Continuous-time switching probabilities, independent of FPS.
        leave=1.-math.exp(-dt*.97)
        settle=1.-math.exp(-dt*3.8)
        probs=np.array([[1.-leave,leave],[settle,1.-settle]])
        transition=self.weights[:,None]*probs
        prior=np.sum(transition,axis=0)
        mix=(transition/np.maximum(prior,1.e-12)).T
        x=mix@self.x
        v=mix@self.v
        p=mix@(self.p+self.x*self.x)-x*x
        c=mix@(self.c+self.x*self.v)-x*v
        r=mix@(self.r+self.v*self.v)-v*v
        keep=np.array([math.exp(-dt/.020),math.exp(-dt/.78)])[:,None]
        flow=.5*dt*(1.+keep)
        q=self.accel**2
        px=np.maximum(1.e-10,p+2.*flow*c+flow**2*r+q*(.25*dt**4))
        pc=(c+flow*r)*keep+q*(.5*dt**3)
        pv=r*keep**2+q*(dt**2)
        projected=x+flow*v
        predicted_velocity=v*keep
        error=y-projected
        variance=px+sd**2
        distance=np.sum(error**2/variance,axis=1)
        self.distance=float(np.min(distance))
        # No covariance update on a rejected observation.
        if self.distance>max(26.,7.*len(y)):return None
        logp=np.log(np.maximum(prior,1.e-12))-.5*(distance+np.log(variance).sum(axis=1))
        weights=np.exp(logp-np.max(logp))
        weights=np.maximum(weights/np.sum(weights),.001)
        weights/=np.sum(weights)
        kp=px/variance;kv=pc/variance
        pos=projected+kp*error
        vel=np.clip(predicted_velocity+kv*error,-self.max_rate,self.max_rate)
        pp=np.maximum(px*(1.-kp),1.e-10)
        cc=pc*(1.-kp)
        rr=np.maximum(pv-pc*kv,1.e-10)
        if not np.isfinite(pos).all() or not np.isfinite(vel).all():return None
        self.x,self.v,self.weights=pos,vel,weights
        self.p,self.c,self.r=pp,cc,rr
        self.value=weights@pos
        self.speed=weights@vel
        self.sigma=np.sqrt(np.maximum(0.,weights@(pp+(pos-self.value)**2)))
        return self.value.copy()

def noise(pose):
    std={'rim':.092,'marks':.135,'housing':.205,'outline':.52}.get(pose.source,.30)
    k=std*min(1.55,max(1.,1.4-pose.confidence*.47))
    return k*np.array([1.,1.,1.75,1.6,1.9,1.9])

def pack(pose,axis):
    # Angles expressed in equivalent displacement at the end-face edge.
    angle=math.atan2(pose.long[1],pose.long[0])
    if axis is not None:angle=axis+((angle-axis+math.pi/2.)%math.pi)-math.pi/2.
    return np.array([*pose.center,16.5*angle,16.5*pose.normal[0],16.5*pose.normal[1]])

