"""Isolated, in-memory reference consumers. No device connection or real settings."""
from __future__ import annotations
import numpy as np

from ..rev123 import make_core
from .host import LineCancelled
from .identify import gravity, NOMINAL
from .rev488_adapter import Rev488

# Historical fixture posture. This virtual seed is never a real command.
VIRTUAL_Q = np.deg2rad([44.66091421485741,100.20344287483941,45.167981863548185,
                        92.99448789650339,-54.6149099896652,14.349727979051469,-47.45236459273478])


class Plant:
    """R1Line test fixture. Rev488 uses the real SDK memory integrator.

    'legacy' uses a simple position/velocity lag model. Both are simulations.
    """
    def __init__(self,backend,profile,cancelled,*,q=None,watch=None,extra=None):
        self.backend=backend
        self.cancelled=cancelled
        self.watch=watch
        self.q=VIRTUAL_Q.copy() if q is None else np.array(q,float)
        self.command=self.q.copy()
        self.dq=np.zeros(7)
        self.tau=np.zeros(7)
        self.stamp=0.
        self.load=np.array(profile.load)
        self.extra=np.array([.73,.00365,-.07154,.00511] if extra is None else extra)
        self.rng=np.random.default_rng(22)
        if backend=='robotune_rev488':
            self.core=make_core()
            self.core.reset(self.q,False,False,False)
            self.driver=Rev488(self.core)
            self.f=np.zeros((7,10))
            self.f[:,4]=1.
            self.f[:,7:9]=25.
            self.f[:,9]=48.
            self.f[:,0]=self.q
            self.driver.command(self.f,np.stack([self.q,self.dq,self.dq]),NOMINAL,1000.,moving=False)

    def read(self):
        if self.cancelled():raise LineCancelled('离线回放已停止')
        return dict(q=self.q.copy(),dq=self.dq.copy(),tau=self.tau.copy(),stamp=self.stamp,
                    command=self.command.copy(),dt=.01)

    def preview(self,nodes,phase):
        if not np.isfinite(nodes).all():raise ValueError('仿真轨迹无效')
        return self.read()

    def tick(self,reference,load,dt,phase):
        if self.cancelled():raise LineCancelled('离线回放已停止')
        if self.watch:self.watch()
        self.load=np.array(load)
        self.command=reference[0].copy()
        self.stamp+=dt
        actual=gravity(self.q,self.extra)
        if self.backend=='robotune_rev488':
            cmd=self.driver.command(self.f,reference,self.load,1000.+self.stamp,
                                    dt,moving=np.any(reference[1]!=0))
            extra=gravity(self.q,NOMINAL)-actual
            self.f[:,:3]=self.core.integrate(self.q,self.dq,cmd,dt,1.,extra).T
            self.q,self.dq,self.tau=self.f[:,:3].T.copy()
        else:
            difference=gravity(self.q,self.load)-actual
            self.dq=(self.command-self.q+difference/[370,400,218,392,200,122,74])/[.022,.08,.028,.045,.024,.02,.02]
            self.q+=dt*self.dq
            self.tau=gravity(self.q,self.extra)+self.rng.normal(0.,.003,7)+np.linspace(-.02,.02,7)
        return self.read()

    def finish(self):
        pass

    def abort(self,old_profile):
        self.load=np.asarray(old_profile.load).copy()
        self.command=self.q.copy()
