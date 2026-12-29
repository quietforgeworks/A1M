"""A2244 near-view reacquisition from four live dots, two shell edges and a slit.

Metric candidates require actual observations on this exposure. The shoulder
can be hidden or beyond the supported grip range. Never invent a fifth dot,
supply a tool pose, declare engagement or approve a movement here.
"""
import cv2 as cv
import numpy as np
from .edge import marks,refine_marks,_rim_support
from .axis_vision import _sample_rim,_edges,_ends
from .occupied import rectangles,_real_dots
from .outlines import aperture
import wrist

_A=wrist.A
_K=wrist.K.copy()
_K[:2]*=3.
_ORIGIN=np.array([598,236])
# Match face_fit.fit_corners. The far row can have a different effective
# spacing. These correspond to the printed fiducials, not the port width.
_OBJECTS=tuple(np.array([[-9.75,-16.5,0.],[9.75,-16.5,0.],[-a,16.5,0.],[a,16.5,0.]])
               for a in (9.75,9.25,10.25))

def _solve(corners):
    candidates=[]
    for obj in _OBJECTS:
        try:
            ok,r,p=cv.solvePnP(obj,corners,_K,wrist.D,flags=cv.SOLVEPNP_ITERATIVE)
            if not ok:continue
            pc=p.ravel()
            if not np.isfinite(pc).all() or not 60.<pc[2]<150.:continue
            M=_A[:3,:3]@cv.Rodrigues(r)[0]
            if not (M[0,2]<-.977 and M[1,0]>.87 and M[2,1]<-.87):continue
            center=_A[:3,3]+_A[:3,:3]@pc
            if not (-4.<center[0]<50. and abs(center[1])<17. and abs(center[2])<19.):continue
            px=cv.projectPoints(obj,r,p,_K,wrist.D)[0].reshape(4,2)
            err=np.linalg.norm(px-corners,axis=1)
            if err.max()>1.65 or np.mean(err)>.88:continue
            uv=cv.projectPoints(np.zeros((1,3)),r,p,_K,wrist.D)[0].reshape(2)
            if np.linalg.norm(uv-[930.,511.])>142.:continue
            candidates.append((float(err.mean()),center,M,uv))
        except cv.error:continue
    if not candidates:return None
    return min(candidates,key=lambda z:z[0])

def _candidates(dots,gray):
    # Limit both the runtime and the number of plausible alternative faces.
    if not 4<=len(dots)<=9:return
    for corners in rectangles(dots):
        near,far=corners[1]-corners[0],corners[3]-corners[2]
        span=np.linalg.norm(near)
        if (not 96.<span<205. or near[0]<.86*span or
            not .6*span<np.linalg.norm(far)<1.03*span or
            (corners[:2,1]<495).any() or (corners[:2,1]>810).any() or
            not .77*span<corners[:2,1].mean()-corners[2:,1].mean()<1.83*span or
            near@far<.942*np.linalg.norm(far)*span):continue
        if not _real_dots(gray,corners):continue
        pose=_solve(corners)
        if pose is not None:yield corners,pose

def reacquire(im,gray,Face,previous=None,held=None):
    if gray is None or im.shape!=(1080,1920,3) or gray.shape!=(1080,1920):return None
    crop=gray[236:843,598:1280]
    dots=marks(crop)
    if len(dots)<4:
        # Photometric normalization is for finding the dots only. The
        # original image must still verify the surrounding shell and slit.
        level=float(np.median(crop[210:482:8,248:422:8]))
        if not 26.<level<96.:return None
        boosted=cv.convertScaleAbs(crop,alpha=min(2.4,122./level))
        dots=marks(boosted)
        if not 4<=len(dots)<=9:return None
        refined=refine_marks(boosted,dots)
    elif len(dots)<=9:refined=refine_marks(crop,dots)
    else:return None
    observations=[]
    for corners,(_,center,M,uv) in _candidates(refined+_ORIGIN,gray):
        if previous is not None and np.linalg.norm(uv-previous.center)>75:continue
        if _rim_support(gray,center,M[:,0],M[:,1],_A,_K,wrist.D)<2:continue
        basis=np.column_stack([M[:,1],M[:,0]])
        sample=_sample_rim(im,_A,_K,center,basis)
        if sample is None:continue
        tile,coords,_=sample
        guard=(-500.,-500.,0.)
        if held is not None:guard=(*np.asarray(held[1],float),0.)
        walls=_edges(tile,coords,guard)
        if walls is None:continue
        lateral,spread,count,masked=walls
        if abs(lateral)>.74 or spread>.42 or count<15:continue
        ends=_ends(tile,masked,lateral)
        if not any(-5.1<end<-3.1 for end in ends):continue
        if len(ends)==2 and not 7.<ends[1]-ends[0]<9.8:continue
        # A partial rim never supplies an optical centre or depth. The only
        # metric data returned are the real corners. Their near edge must
        # be paired again with FK before a planner can use them.
        face=Face(corners,uv,True,.25,edge=corners[:2].copy(),
                  measured_marks=4,inferred=True,confidence=.75)
        face.rim=aperture(im,face) if len(ends)==2 else None
        face.slot=face.rim is not None
        face.plate_recovered=True
        observations.append(face)
        if len(observations)>1:return None
    return observations[0] if observations else None
