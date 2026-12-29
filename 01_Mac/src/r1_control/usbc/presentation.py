"""Presentation only, after metric reconstruction.

The assembled connector and pads undergo the same change of reference.
A rejected pose, repeated exposure, or predicted frame can never become a
new observation by being presented here.
"""
import math
import numpy as np

class AssemblyView:
    def __init__(self):
        self.stamp=0
        self.center=None
        self.velocity=np.zeros(3)
        self.previous=None
        self.last_packet=None

    def update(self,packet,stamp):
        row=packet.get('modelPose') if packet else None
        if not row or len(row)!=27 or stamp<=0:return packet
        data=np.asarray(row,float)
        p=data[:3]
        if not np.isfinite(data).all():return packet
        dt=(stamp-self.stamp)*1.e-9
        if dt<=0 and self.stamp and self.last_packet is not None:
            return dict(self.last_packet)
        if self.center is None or dt>.36 or dt<=0:
            self.center=p.copy();self.velocity=np.zeros(3)
            self.previous=p.copy();self.stamp=stamp
            self.last_packet=dict(packet)
            return packet
        mag=float(np.linalg.norm(p-self.previous))
        distance=float(np.linalg.norm(p-self.center))
        # Retain the true high-frequency pose for the controller. The
        # 3-D viewer has separate dynamics, and a strict reset on lost views.
        low=abs(p[2])<8.
        speed=55. if low else 145.
        response=.080 if low else .039
        if mag<=.12 and distance<.24:response=.043
        blend=1.-math.exp(-dt/response)
        if distance<.018:blend=1.
        delta=blend*(p-self.center)
        scale=min(1.,dt*speed/max(1.e-10,np.linalg.norm(delta)))
        desired=delta*scale/dt
        dv=desired-self.velocity
        dv*=min(1.,(1120. if low else 2200.)*dt/max(1.e-10,np.linalg.norm(dv)))
        step=(self.velocity+dv)*dt
        if step@(p-self.center)<=0.:step=delta*scale*.40
        # No interpolation past the current measurement. This includes
        # quick direction reversals and the first full image after dropout.
        for k in range(3):
            d=p[k]-self.center[k]
            step[k]=np.clip(step[k],min(0.,d),max(0.,d))
        self.velocity=step/dt;self.stamp=stamp
        self.previous=p.copy();self.center+=step
        shift=self.center-p
        if np.linalg.norm(shift)<.003:
            self.last_packet=dict(packet)
            return packet
        # Apply exactly the same translation to the plug and both fingers.
        out=data.copy();out[:3]+=shift;out[14:17]+=shift
        result=dict(packet,modelPose=out.round(6).tolist())
        if np.linalg.norm(shift)>.36:
            result.update(modelLive=False,modelSource='跟踪估计')
        self.last_packet=dict(result)
        return result
