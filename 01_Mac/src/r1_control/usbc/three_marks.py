"""Partial A2244 observation with an explicitly missing far fiducial.

A candidate needs three *current* corners, two of them on the near edge.
It must agree with both the actual shell profiles and the 3-D cable post.
Never manufacture a fourth observation, including in downstream overlays.
"""
from __future__ import annotations
import cv2 as cv
import numpy as np
from .wrist_lens import rays, pixels,normalized,radius
from .wrist_outline import _edges
from .edge import refine_marks
import wrist

def near_triples(pts):
    for i,a in enumerate(pts):
        for j,b in enumerate(pts):
            w=b-a
            dd=w@w
            if not (78**2<dd<220**2 and w[0]>.85*np.sqrt(dd)
                    and min(a[1],b[1])>493 and max(a[1],b[1])<820):continue
            for k,c in enumerate(pts):
                if k==i or k==j:continue
                along=(c-a)@w/dd
                h=(w[1]*(c-a)[0]-w[0]*(c-a)[1])/dd
                if not (1.02<h<1.85 and min(abs(along),abs(1.-along))<.36):continue
                yield np.stack([a,b,c]),(2 if along<.5 else 3)

def recover(gray,dots,K,D,prior):
    from .occupied import MARKS,_post
    from .vision import Face,classify_face
    if gray.shape!=(1080,1920) or dots is None:return None
    pts=dots[(dots[:,0]>580)&(dots[:,0]<1280)&(dots[:,1]>241)&(dots[:,1]<820)]
    if not 3<=len(pts)<=7:return None
    pts=refine_marks(gray,pts)
    if not 3<=len(pts)<=6:return None
    choices=[]
    for tri,corner in near_triples(pts):
        if np.max(radius(normalized(tri,K)))>.60:continue
        p=rays(tri,K,D)
        if p is None:continue
        idx=[0,1,corner]
        try:_,rs,ts=cv.solveP3P(MARKS[idx],p,np.eye(3),None,flags=cv.SOLVEPNP_AP3P)
        except cv.error:continue
        for rot,pos in zip(rs,ts):
            R=cv.Rodrigues(rot)[0]
            center=pos.ravel()
            if not (np.isfinite(center).all() and 57.<center[2]<166.):continue
            n=R[:,2].copy()
            if n@center>0:n=-n
            # Do not resolve a P3P ambiguity by how well the goal aligns
            # with the fingers. Check optical incidence and physical edges.
            if (wrist.A[:3,:3]@n)[0]>-.98:continue
            xyz=MARKS@R.T+center
            if xyz[:,2].min()<43.:continue
            uv=pixels(xyz,K,D)
            missing=5-corner
            if not np.isfinite(uv).all() or np.max(radius(uv[idx]-tri))>.95:continue
            # An incompatible nearby fourth dot is a contradiction.
            far=np.linalg.norm(pts-uv[missing],axis=1)
            if np.any(far<24.):continue
            extra=np.min(np.linalg.norm(pts[:,None]-tri[None,:],axis=2),axis=1)>.8
            if np.any(extra & (np.linalg.norm(pts-uv.mean(0),axis=1)<np.linalg.norm(tri[0]-tri[1]))):continue
            support=_edges(gray,center,R,False)
            if support is None or support[0]<38:continue
            post=_post(gray,center,n,R,K,D)
            if post is None:continue
            pixel,top,confidence,lines=post
            if confidence<.68 or lines<8 or np.linalg.norm(pixel-[930,510])>177.:continue
            if prior is not None and np.linalg.norm(pixel-prior.center)>70.:continue
            uv[idx]=tri
            f=Face(uv,pixel,False,.32,inferred=True,edge=tri[:2].copy(),confidence=confidence,measured_marks=3)
            f.post_indices=tuple(idx);f.plugged=True;f.post_axis=n
            f.post_top=top;f.post_support=lines
            f.post_points=np.vstack((xyz,center))
            f.post_error_px=float(np.max(radius(pixels(xyz[idx],K,D)-tri)))
            f.outline_px=support[1];f.outline_support=support[0]
            choices.append((support[0]+4.*confidence,f))
    if not choices:return None
    choices.sort(key=lambda x:-x[0]);f=choices[0][1]
    if any(np.linalg.norm(f.center-y.center)>2.5 or np.linalg.norm(f.post_points[-1]-y.post_points[-1])>1.4
           for _,y in choices[1:]):return None
    return classify_face(f,gray.shape)

def supported(f):
    return (getattr(f,'plugged',False) and not getattr(f,'recenter_only',False)
            and getattr(f,'measured_marks',0)==3 and getattr(f,'inferred',False)
            and getattr(f,'post_indices',None) in ((0,1,2),(0,1,3))
            and f.edge is not None and f.confidence>=.68 and f.post_support>=8
            and f.outline_support>=38 and f.post_error_px<.95)

def confirm(shots,targets,now):
    """Independent observations, paired world geometry. No additional dwell."""
    if len(shots)<2 or len(shots)!=len(targets):return None
    a,b=shots[-2:];x,y=targets[-2:]
    if not (supported(b.face) and a.cam is b.cam and getattr(a.wrist,'generation',0)==getattr(b.wrist,'generation',0)
            and 0<b.wrist.ns-a.wrist.ns<135_000_000 and 0<=now-b.wrist.ns<175_000_000
            and (supported(a.face) or (getattr(a.face,'plugged',False) and a.face.measured_marks==4))
            and not any(getattr(getattr(s,'seat',None),'obstructed',False) for s in (a,b))
            and np.linalg.norm(x.xyz-y.xyz)<.7 and abs(np.sin(x.angle-y.angle))<.022
            and np.linalg.norm(a.face.center-b.face.center)<4.):return None
    return id(b.cam),getattr(b.wrist,'generation',0),b.wrist.ns,b.face.center.copy()

def current(proof,shot,now):
    if proof is None or not shot or not shot.wrist or not supported(shot.face):return False
    return (proof[0]==id(shot.cam) and proof[1]==getattr(shot.wrist,'generation',0)
            and 0<=shot.wrist.ns-proof[2]<130_000_000 and 0<=now-proof[2]<200_000_000
            and np.linalg.norm(shot.face.center-proof[3])<=2.5
            and not getattr(getattr(shot,'seat',None),'obstructed',False))

