"""Optional bridge to the workbench's in-memory rev488 Core; never opens a port."""
import numpy as np
from .identify import NOMINAL,gravity_terms
from .core import vec

class Rev488:
    def __init__(self,core,nominal=NOMINAL):
        # Use the already initialized core, without resetting live controller state.
        self.core=core
        self.nominal=vec(nominal,4)
        params=core.params()
        self.cap=vec(params['tau_ff_max'],7)
        self.ratio=float(params['gravity_ratio'])
    def command(self,feedback,ref,load,now,dt=.01,moving=True):
        f=np.ascontiguousarray(feedback,dtype=float)
        ref=np.ascontiguousarray(ref,dtype=float)
        if f.shape!=(7,10) or ref.shape!=(3,7) or not np.isfinite(f).all() or not np.isfinite(ref).all():
            raise ValueError('expected feedback[7,10] and reference[3,7]')
        if not np.isclose(dt,.01,rtol=0,atol=1e-7):raise ValueError('rev488 expects 100 Hz')
        # Preserve the existing controller's gravity scale and all non-gravity terms.
        delta=gravity_terms(f[:,0])[1]@(vec(load,4)-self.nominal)
        cmd=self.core.step(f,ref,float(now),dt,bool(moving),True,np.empty(0)).copy()
        cmd[:,2]=np.clip(cmd[:,2]+self.ratio*delta,-self.cap,self.cap)
        return cmd
