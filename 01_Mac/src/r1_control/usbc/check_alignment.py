"""Calibrated synthetic reprojection test only. No controller or hardware."""
import numpy as np
from scipy.spatial.transform import Rotation
from .geometry_usb import project,profile,Face,Target
from .alignment import Fit,axes,errors,tool_rotation

def run():
    rng=np.random.default_rng(923)
    cfg=profile();measure=[]
    center=np.array([-68,-307,74.])
    shape=(1080,1920)
    for az in range(0,360,15):
        for tilt in [-10,0,10]:
            fit=Fit(cfg)
            R=Rotation.from_euler("zyx",[az,tilt,4],degrees=True).as_matrix()
            actual=fit.obj@R.T+center
            for degrees in [[18,108,10,95,-82,-5,-77],[17,107,10,91,-82,-5,-73],[18,109,10,87,-81,-5,-69]]:
                q=np.array(degrees,float)
                uv=project(q,actual,shape)
                frames=[]
                for _ in range(3):
                    noisy=uv+rng.normal(0,.45,uv.shape)
                    idx=rng.choice([[0,1,2,3],[2,3,0,1],[1,0,3,2],[3,2,1,0]])
                    frames.append(Face(noisy[idx],noisy[-1],True,.1))
                seed=Target.observe(q,frames[-1],shape,cfg)
                assert seed is not None
                est=fit.solve(q,frames,seed)
            offset=R.T@(est.xyz-center)
            angle=np.degrees(np.arccos(np.clip(axes(est)[:,2]@R[:,2],-1,1)))
            tool=tool_rotation(est,np.eye(3),cfg)
            assert np.max(abs(errors(est,est.xyz+axes(est)[:,2]*2,tool,cfg)-[0,0,2,0,0]))<1.e-6
            measure.append([az,tilt,*offset,angle,fit.rms])
    data=np.array(measure)
    np.savetxt('../几何拟合.csv',data,delimiter=',',header='az_deg,tilt_deg,along_mm,across_mm,axial_mm,normal_deg,rms_px')
    print(len(data),np.percentile(abs(data[:,2:]),[50,95,100],axis=0))
if __name__=='__main__':run()
