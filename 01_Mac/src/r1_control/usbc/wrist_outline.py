"""High-view A2244 end-face registration. Independent of the opening.

Only the observed shell and four real printed marks support a coarse camera
bearing. No corner from this path is a near-edge pair or a seating cue.
"""
import numpy as np
import cv2 as cv
import wrist
from .wrist_lens import rays, pixels, normalized, radius, METRIC_RADIUS
from .occupied import rectangles,_real_dots
from .edge import refine_marks,marks
from .plate_pose import _OBJECTS,_K,_A

# The grey insert lies inside the white rounded body. Allow bevel and
# manufacturing variation along each normal, retaining observed edge pixels.
_BODY=(27.1,42.25)
_FACE=np.array(_BODY)*.5-.98
_NORMALS=np.array([[1.,0.],[-1.,0.],[0.,1.],[0.,-1.]])
_U=np.linspace(-.70,.70,15)
_OFF=np.linspace(-2.6,2.6,17)
_GRID=(_NORMALS[:,None,None,:]*(_FACE+_OFF[None,None,:,None])
       +np.abs(_NORMALS[:,None,None,::-1])*_U[None,:,None,None]*_FACE)
_POINTS=np.c_[_GRID.reshape(-1,2),np.zeros(_GRID.size//2)]
_THETA=np.linspace(0.,2*np.pi,65)
_ARC=np.column_stack((np.cos(_THETA),np.sin(_THETA)))
_RADIUS=4.1
_OUTLINE=np.c_[np.sign(_ARC)*(_FACE-_RADIUS)+_RADIUS*_ARC,np.zeros(len(_ARC))]

def _fit(corners,extended):
    points=rays(corners,_K,wrist.D,search=extended)
    if points is None:return None
    best=None
    for obj in _OBJECTS:
        try:
            ok,rot,pos,_=cv.solvePnPGeneric(obj,points,np.eye(3),None,flags=cv.SOLVEPNP_IPPE)
        except cv.error:continue
        if not ok:continue
        for rv,p in zip(rot,pos):
            center=p.ravel()
            if not np.isfinite(center).all() or not 68.<center[2]<345.:continue
            R=cv.Rodrigues(rv)[0]
            if abs(center@R[:,2])<.34*np.linalg.norm(center):continue
            local=obj@R.T+center
            if local[:,2].min()<42.:continue
            delta=radius(pixels(local,_K,wrist.D,extended)-corners)
            if np.max(delta)>2.25:continue
            err=float(np.sqrt(np.mean(delta**2)))
            if err<=1.35 and (best is None or err<best[0]):best=(err,center,R,extended)
    return best

# Sparse checks of plate occupancy, independent of the location of the
# inferred hole. Reject a plain, uniformly bright marked card. A sleeve, a
# visible part of a slit or a shadow with an abrupt edge can support search.
_UV=np.stack(np.meshgrid([-7.4,-6.2,-1.25,-.5,0.,.5,1.25,6.2,7.4],np.linspace(-6.,6.,17)),axis=-1)
_SURFACE=np.c_[_UV.reshape(-1,2),np.zeros(_UV.size//2)]
def _nonuniform(gray,center,R,extended):
    uv=pixels(_SURFACE@R.T+center,_K,wrist.D,extended).reshape(17,9,2)
    if not np.isfinite(uv).all() or uv.min()<1. or (uv>np.array(gray.shape[::-1])-2).any():return False
    sample=cv.remap(gray,uv.astype('f'),None,cv.INTER_LINEAR).astype(float)
    base=np.median(sample[:,[0,1,7,8]],axis=1)
    diff=np.max(abs(sample[:,2:7]-base[:,None]),axis=1)
    return int(np.count_nonzero(diff>np.maximum(9.,base*.10)))>=5

def _edges(gray,center,R,extended):
    uv=pixels(_POINTS@R.T+center,_K,wrist.D,extended).reshape(4,15,17,2)
    if not np.isfinite(uv).all():return None
    keep=np.all((uv>2)&(uv<np.array(gray.shape[::-1])-3),axis=(2,3))
    tile=cv.remap(gray,uv.astype('f').reshape(-1,17,2),None,cv.INTER_LINEAR).reshape(4,15,17).astype(float)
    contrast=tile[:,:,4:]-tile[:,:,:-4]
    # One consistent grey-to-white transition at the expected shell scale.
    k=np.argmax(contrast,axis=2)
    ix=np.arange(4)[:,None];row=np.arange(15)[None,:]
    gradient=contrast[ix,row,k]
    strong=keep & (gradient>=8.) & (k>=1) & (k<=11) & (tile[:,:,1]>=34)
    support=[]
    for i in range(4):
        good=k[i,strong[i]]
        if len(good)<7:support.append(0);continue
        distance=abs(k[i]-np.median(good))
        indices=np.flatnonzero((distance<=2)&strong[i])
        support.append(len(indices) if len(indices) and np.ptp(indices)>=7 else 0)
    if np.count_nonzero(np.array(support)>=7)<3 or sum(support)<29:return None
    return sum(support),pixels(_OUTLINE@R.T+center,_K,wrist.D,extended)

def observe(gray,dots,Face,previous=None):
    if gray is None or gray.shape!=(1080,1920) or dots is None:return None
    if len(dots)<4:
        level=float(np.median(gray[::48,::48]))
        if not 25.<level<96.:return None
        contrast=cv.convertScaleAbs(gray,alpha=min(2.4,120./level))
        dots=marks(contrast)
    else:contrast=gray
    if not 4<=len(dots)<=11:return None
    if len(dots)>7:
        # Only try spatially isolated marks. Prevent a dense field of
        # speckles from spawning a large number of unrelated poses.
        radii=radius(dots[:,None,:]-dots[None,:,:])
        keep=(radii<20.).sum(1)==1
        if not 4<=np.sum(keep)<=7:return None
        dots=dots[keep]
    # Candidates must form two approximately parallel rows. Solid colour,
    # a single edge, an anticipated location or a cable cannot create a pose.
    hypotheses=[]
    for raw in rectangles(dots):
        a,b=raw[1]-raw[0],raw[3]-raw[2]
        w,h=np.linalg.norm(a),np.linalg.norm(b)
        if not 32.<w<205. or not .53<h/w<1.55 or a@b<.74*w*h:continue
        long=np.linalg.norm(np.mean(raw[:2]-raw[2:],axis=0))
        if not .65<long/w<3.5:continue
        if previous is not None and np.linalg.norm(raw.mean(0)-previous.center)>150.:continue
        if not _real_dots(gray,raw):continue
        points=refine_marks(contrast,raw)
        if len(points)!=4:continue
        rd=radius(normalized(points,_K))
        variants=(True,) if rd.max()>1.10 else ((False,True) if rd.max()>1.0 else (False,))
        fits=[fit for far in variants if (fit:=_fit(points,far)) is not None]
        if not fits:continue
        error,center,R,far=min(fits,key=lambda x:x[0])
        uv=pixels(center[None,:],_K,wrist.D,far)[0]
        r=float(radius(normalized(uv,_K)))
        if not np.isfinite(r) or r>1.67:continue
        # Near a possible engagement the independent registration with
        # the last actual aperture is required instead.
        # When the plate is oblique its apparent size is an unreliable
        # range test. Compute the plane-to-tool separation instead.
        hand=_A[:3,:3]@center+_A[:3,3]
        normal=_A[:3,:3]@R[:,2]
        if r<.70 and abs((hand-[9.2,0.,3.65])@normal)<33.:continue
        if not _nonuniform(gray,center,R,far):continue
        outline=_edges(gray,center,R,far)
        if outline is None:continue
        votes,border=outline
        face=Face(points,uv,False,.49,inferred=True,confidence=min(.76,.41+.006*votes),
                  measured_marks=4,recenter_only=bool(far or r>=METRIC_RADIUS or rd.max()>1.07))
        face.outline_only=True
        face.outline_px=border
        face.outline_support=votes
        hypotheses.append((error-.015*votes,face))
        if len(hypotheses)>4:return None
    if not hypotheses:return None
    hypotheses.sort(key=lambda h:h[0])
    if len(hypotheses)>1 and hypotheses[1][0]-hypotheses[0][0]<.3 and np.linalg.norm(
            hypotheses[1][1].center-hypotheses[0][1].center)>6.:return None
    return hypotheses[0][1]
