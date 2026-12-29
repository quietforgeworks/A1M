"""Use verified opposite end marks to check the near pair's 3-D plane.

Near and far rows need not have identical *effective* pitch. A width
alternative is used only if the observed corners prefer it to the nominal
rectangle. Never estimate physical shell clearances from the dot spacing.
"""
from __future__ import annotations
from collections import deque
from dataclasses import dataclass
import cv2 as cv
import numpy as np
import wrist
from .geometry_usb import Target,project,camera,delta,edge_target
from .alignment import axes
from .plane import unit_normal
from .rim_model import measured_corners,RimTracker
from .pair_rim import PairRim
from .shell_model import bind_rim,registered,reset_registration

@dataclass(frozen=True)
class PlaneView:
    stamp:int
    face:Target
    width:float
    rms:float
    nominal_rms:float|None
    normal:np.ndarray

def fit_corners(q,pixels,cfg,stamp,*,pitch=None):
    """Input order near first, each row in the same left/right order."""
    uv=np.asarray(pixels,dtype=float)
    if uv.shape!=(4,2) or not np.isfinite(uv).all():return None
    if uv[0:2,1].mean()-uv[2:4,1].mean()<65:return None
    u=uv[1]-uv[0];v=uv[3]-uv[2]
    if (not 70<np.linalg.norm(u)<224 or not 45<np.linalg.norm(v)<208 or
        np.dot(u,v)<.93*np.linalg.norm(u)*np.linalg.norm(v) or
        abs(u[1])>.53*np.linalg.norm(u)):return None
    C,K=camera(q,(1080,1920))
    h=.5*cfg['dot_length_mm'];w=.5*cfg['dot_width_mm']
    def candidate(width):
        y=.5*width
        obj=np.array([[-h,-w,0.],[-h,w,0.],[h,-y,0.],[h,y,0.]])
        try:
            ok,r,t=cv.solvePnP(obj,uv,K,wrist.D,flags=cv.SOLVEPNP_ITERATIVE)
            if not ok:return None
            local=obj@cv.Rodrigues(r)[0].T+t.ravel()
            if not np.isfinite(local).all() or local[:,2].min()<35.:return None
            reprojected=cv.projectPoints(obj,r,t,K,wrist.D)[0].reshape(4,2)
        except cv.error:return None
        dist=np.linalg.norm(reprojected-uv,axis=1)
        world=np.vstack([local,t.ravel()])@C[:3,:3].T+C[:3,3]
        face=Target(world,False)
        n=axes(face)[:,2]
        # The two-marker and four-marker solvers share the same search
        # interval. Outside the usual band require a high-quality projection.
        elevation=abs(float(face.xyz[2])-cfg['face_z_mm'])
        if (elevation>18. or not n[2]>.975 or (C[:3,3]-face.xyz)@n<26.
            or (elevation>10. and (dist.max()>.90 or np.mean(dist**2)>.23))):return None
        return (float(np.sqrt(np.mean(dist**2))),float(dist.max()),width,face,n)
    nom=candidate(2*w)
    if nom is None:
        # A wrong far-side pitch can fail the tighter outer-band fit.
        # Only a single, well-constrained alternative can replace it.
        outer=[a for a in (candidate(2*w-1.),candidate(2*w+1.)) if a is not None
               and a[0]<.42 and a[1]<.85 and abs(a[3].xyz[2]-cfg['face_z_mm'])>10.]
        if len(outer)!=1:return None
        best=outer[0]
        return PlaneView(stamp,best[3],best[2],best[0],None,best[4])
    best=nom
    if nom[0]>.52:
        # Test both orderings, including the reverse orientation.
        for width in (2*w-1.,2*w+1.):
            alt=candidate(width)
            if (alt and alt[0]<best[0] and alt[0]+.45<nom[0]
                    and alt[0]<.69*nom[0] and alt[0]<1.2):best=alt
    if (pitch is not None and pitch.stamp==stamp and abs(pitch.near_mm-2*w)<.001
        and 0.<abs(pitch.far_mm-2*w)<=1.01 and best[2]!=pitch.far_mm):
        alt=candidate(pitch.far_mm)
        if (alt and alt[0]<.70 and alt[0]+.14<best[0]
            and alt[4]@np.asarray(pitch.normal)>.9998):best=alt
    if best[0]>1.20 or best[1]>2.20:return None
    return PlaneView(stamp,best[3],best[2],best[0],nom[0],best[4])


class FaceFit:
    """A single approach, with local registration before contact only."""
    def __init__(self,cfg):
        self.cfg=cfg
        self.rim=RimTracker()
        self.pair=PairRim()
        self.rows=deque(maxlen=5)
        self.pitch_samples=deque(maxlen=3)
        self.clear()
    def clear(self):
        self.rows.clear()
        self.pitch_samples.clear()
        self.last_pitch=None
        self.rim.clear()
        self.pair.clear()
        self.stamp=0
        self.plane=None
        self.last_full=0
        self.rim_seen=None
        self.rim_expired=False
        self.key=None
        self.cfg.pop('_far_width_mm',None)
        reset_registration(self.cfg)

    def observe(self,shot,q,nominal,now):
        frame=shot.wrist
        stamp=int(frame.ns)
        if stamp<=self.stamp or not 0<=now-stamp<250_000_000:return
        key=(id(getattr(shot,'cam',None)),getattr(frame,'generation',0))
        if self.key is not None and (key!=self.key or stamp-self.stamp>1_000_000_000):
            self.clear()
        self.stamp=stamp;self.key=key
        f=shot.face
        if (nominal is None or f is None or getattr(f,'recenter_only',False)
            or getattr(f,'plugged',False) or not np.isfinite(nominal.xyz).all()):return
        uv=project(q,nominal.points[:4],frame.image.shape)
        if uv is None or not np.isfinite(uv).all():return
        pts=measured_corners(shot,uv)
        view=None
        if pts is not None:
            if pts[:2,1].sum()<pts[2:,1].sum():pts=pts[[2,3,0,1]]
            # Check printed pitch against independent side seams using
            # observations already in flight. Do not spend a frame waiting.
            from .marker_pitch import observe_pitch,consistent_pitch
            vote=None
            if self.cfg.get('use_symmetry',True) and np.min(pts[:,0])>65.:
                vote=observe_pitch(q,pts,self.cfg,stamp,image=frame.image)
            if vote is None:self.pitch_samples.clear()
            else:self.pitch_samples.append(vote)
            self.last_pitch=consistent_pitch(self.pitch_samples)
            view=fit_corners(q,pts,self.cfg,stamp,pitch=self.last_pitch)
        else:
            self.pitch_samples.clear();self.last_pitch=None
        target=nominal
        if view is not None and (np.linalg.norm(view.face.xyz-nominal.xyz)<8.
                                 and abs(delta(view.face.angle,nominal.angle))<.14):
            if self.rows:
                prev=self.rows[-1]
                if (prev.width!=view.width or stamp-prev.stamp>190_000_000
                    or np.linalg.norm(prev.face.xyz-view.face.xyz)>3.
                    or prev.normal@view.normal<.99925
                    or abs(delta(view.face.angle,prev.face.angle))>.08):
                    self.rows.clear()
            self.rows.append(view)
            target=view.face
            if len(self.rows)>=3 and stamp-self.rows[-3].stamp<360_000_000:
                n=unit_normal(np.median([x.normal for x in self.rows],axis=0))
                self.plane=PlaneView(stamp,target,view.width,view.rms,view.nominal_rms,n)
                self.last_full=stamp
        local=dict(self.cfg)
        if target is not nominal:local['_far_width_mm']=view.width
        out=self.rim.update(shot,q,target,local,now)
        if out is not None:self.rim_seen=out
        if (getattr(f,'edge',None) is not None and getattr(f,'measured_marks',0)>=2
            and getattr(f,'housing',None) is None and not getattr(shot,'contact_occluded',False)):
            self.pair.observe(stamp,nominal,self.rim.visible)

    def select_plane(self,current,now):
        """Only a fresh normal is used. The tip-to-face distance is re-solved
        from the actual pair at each exposure, including in the contact zone.
        """
        view=self.plane
        if view is None:return False
        if (not 0<=now-view.stamp<2_500_000_000 or current is None
            or np.linalg.norm(current.xyz-view.face.xyz)>7.
            or abs(delta(current.angle,view.face.angle))>.12):
            self.cfg.pop('_far_width_mm',None)
            return False
        self.cfg['_plane_normal']=view.normal.tolist()
        self.cfg['_far_width_mm']=view.width
        return True

    def register(self,mark,hand,now):
        current=self.pair.current(mark,now)
        if current is None:current=self.rim.current(mark,now)
        cfg=self.cfg
        if current is not None and current.confidence>=.70 and current.source!='occluded_registered':
            self.rim_expired=False
            return bind_rim(mark,current,hand,cfg)
        # Do not switch the goal to zero on a single obscured frame.
        old=cfg.get('_rim_anchor')
        if old is not None:
            kept=registered(mark,cfg)
            if (hasattr(kept,'registration_mm') and 0<=now-old['stamp']<400_000_000):
                return kept
            self.rim_expired=hasattr(kept,'registration_mm') and np.linalg.norm(old['offset'])>.12
            reset_registration(cfg)
        return mark

