"""Metric port frame. X along slot, Y across slot, Z pointing out."""
from collections import deque
import cv2 as cv
import numpy as np
from scipy.optimize import least_squares
from .geometry_usb import Target,camera,delta
from .port_frame import axes, unit, errors as errors, tool_rotation as tool_rotation
import wrist

class Fit:
    def __init__(self,cfg,*,views=9,max_rms_px=4.):
        self.max_rms_px=max_rms_px
        self.cfg=cfg
        self.views=deque(maxlen=views)
        self.normals=deque(maxlen=6)
        self.latest=None
        w=cfg['dot_width_mm']/2;h=cfg['dot_length_mm']/2
        self.obj=np.array([[-h,-w,0],[-h,w,0],[h,-w,0],[h,w,0],[0,0,0]])
    def clear(self):
        self.latest=None;self.views.clear();self.normals.clear()
        self.cfg.pop('_plane_normal',None)
        self.rms=None

    def update_plane(self,poses,frames,shape):
        """Only real, unoccluded corners contribute. Keep the normal during occlusion."""
        from .plane import planar_pose
        for q,f in zip(poses,frames):
            if not f.slot or f.quality==.33 or f.inferred or getattr(f,"recenter_only",False):continue
            C,K=camera(q,shape)
            world=planar_pose(C,K,wrist.D,f,self.cfg)
            if world is None:continue
            target=Target(world,True)
            n=axes(target)[:,2]
            if self.normals:
                _,center,old,angle=self.normals[-1]
                if np.linalg.norm(center-target.xyz)>9 or abs(delta(angle,target.angle))>.16:
                    self.clear()
                elif old@n<.985:
                    # Do not average two contradictory planar branches.
                    self.normals.clear()
                    self.cfg.pop('_plane_normal',None)
            self.normals.append((C[:3,3].copy(),target.xyz,n,target.angle))
        if len(self.normals)<2:return
        normals=np.stack([a[2] for a in self.normals])
        positions=np.stack([a[0] for a in self.normals])
        if np.max(np.linalg.norm(positions-positions[-1],axis=1))<4:return
        n=unit(np.median(normals,axis=0))
        if np.min(normals@n)>.995:self.cfg['_plane_normal']=n.tolist()

    def solve(self,q,frames,seed,*,poses=None,shape=(1080,1920)):
        """Fit a single port to the measured camera pose of each exposure.

        The moving wrist must not average pixels in one camera and project them
        with a different pose. Poses and frames must already be time-paired.
        The old single-pose API is retained for stationary replay fixtures.
        """
        if poses is None:
            poses=[q]*len(frames)
        elif len(poses)!=len(frames) or len(poses)==0 or not np.allclose(poses[-1],q,atol=1e-8,rtol=0):
            raise ValueError("腕部图像与拍摄姿态不一致")
        if (self.latest is not None
            and (np.linalg.norm(self.latest.xyz-seed.xyz)>9 or abs(delta(self.latest.angle,seed.angle))>.16)):
            self.clear()
        base=axes(seed if self.latest is None else self.latest)
        if not np.isfinite(base).all() or not frames:
            self.clear()
            return seed
        C,K=camera(q,shape)
        cameras=[];measurements=[]
        for pose,face in zip(poses,frames):
            if not face.slot or face.quality==.33 or face.inferred or getattr(face,"recenter_only",False):continue
            corners=np.asarray(face.corners,dtype=float)
            if corners.shape!=(4,2) or not np.isfinite(corners).all() or not np.isfinite(face.center).all():continue
            # Never share a transform between calls. Only the very same
            # measured joint vector can reuse the current exposure's FK.
            same = pose is q or (isinstance(pose,np.ndarray) and isinstance(q,np.ndarray)
                and pose.dtype == q.dtype and np.array_equal(pose,q))
            view=C if same else camera(pose,shape)[0]
            bundle=np.empty((4,3),dtype=np.float64)
            bundle[:,:2]=cv.undistortPoints(corners.reshape(-1,1,2),K,wrist.D).reshape(4,2)
            bundle[:,2]=1.
            rays=bundle@view[:3,:3].T
            den=rays@base[:,2]
            if np.any(den>-.1):continue
            planar=-rays/den[:,None]
            if (planar[2]-planar[0])@base[:,0]<0:corners=corners[[2,3,0,1]]
            if (planar[1]-planar[0])@base[:,1]<0:corners=corners[[1,0,3,2]]
            cameras.append(view)
            measurements.append(np.vstack([corners,face.center]))
        if not measurements:
            if not self.latest:return seed
            # A hidden port provides no new plane. Use only the latest pixel
            # and matching camera pose to update position on the previous one.
            n=base[:,2]
            uv=np.asarray(frames[-1].center,dtype=float)
            ray=C[:3,:3]@np.r_[cv.undistortPoints(uv[None,None],K,wrist.D).ravel(),1.]
            if abs(n@ray)<1.e-6:return seed
            pt=C[:3,3]+ray*((self.latest.xyz-C[:3,3])@n)/(ray@n)
            old=self.latest
            return Target(old.points+pt-old.xyz,False)
        # Keep nine *distinct viewpoints*. Each group gets its own camera
        # matrix per exposure, even if the motion between them is very small.
        if self.views and np.linalg.norm(self.views[-1][0][-1,:3,3]-cameras[-1][:3,3])<1:
            self.views.pop()
        self.views.append((np.stack(cameras),np.stack(measurements)))
        views=np.concatenate([v for v,_ in self.views])
        pixels=np.concatenate([p for _,p in self.views])
        rotations=views[:,:3,:3]; centers=views[:,:3,3]
        model=self.obj@base.T
        def points(x):
            return model@cv.Rodrigues(x[3:])[0].T+x[:3]
        def both(x):
            # One batched projection and an analytic Jacobian. This avoids
            # six full re-projections per finite-difference iteration.
            rot,dr=cv.Rodrigues(x[3:])
            xyz=model@rot.T+x[:3]
            local=(xyz-centers[:,None,:])@rotations
            uv,jac=cv.projectPoints(local.reshape(-1,3),np.zeros(3),np.zeros(3),K,wrist.D)
            diff=uv.reshape(-1,5,2)-pixels
            # d(image)/d(camera coordinates) is the translation part.
            world_jac=jac[:,3:6].reshape(-1,10,3)@rotations.transpose(0,2,1)
            angle_jac=(dr.reshape(3,3,3)@model.T).transpose(2,1,0)
            J=np.empty((*diff.shape,6))
            J[:,:,:,:3]=world_jac.reshape(-1,5,2,3)
            J[:,:,:,3:]=J[:,:,:,:3]@angle_jac
            diff[:,-1]*=2;J[:,-1]*=2
            return diff.ravel(),J.reshape(-1,6)
        cache=[None,None]
        def evaluate(x):
            if not np.array_equal(x,cache[0]):
                cache[:]=x.copy(),both(x)
            return cache[1]
        result=least_squares(lambda x:evaluate(x)[0].copy(),np.r_[seed.xyz,np.zeros(3)],
            jac=lambda x:evaluate(x)[1].copy(),loss='soft_l1',f_scale=1.25,max_nfev=25)
        world=points(result.x)
        if not np.isfinite(world).all() or np.linalg.norm(world[-1]-seed.xyz)>18:
            self.clear()
            return seed
        error=evaluate(result.x)[0].reshape(-1,10)
        self.rms=float(np.sqrt(np.mean(error**2)))
        # A long history must never hide a recent port displacement.
        if self.rms>self.max_rms_px or np.sqrt(np.mean(error[-1]**2))>self.max_rms_px:
            self.clear()
            return seed
        self.latest=Target(world,True)
        return self.latest
