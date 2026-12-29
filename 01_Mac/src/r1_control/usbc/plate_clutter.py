"""Local mark association after ordinary wrist detection failed in clutter.

Only current pixels can support a pair. No synthetic dot, depth estimate,
contact or release is produced here. The in-hand and seated cases retain
the existing independent downstream geometry and temporal checks.
"""
from __future__ import annotations

import cv2 as cv
import numpy as np
import wrist
from .wrist_lens import rays

_K=wrist.K.copy()
_K[:2]*=3.
_THETA=np.arange(20)*(2.*np.pi/20.)
_CIRCLE=np.column_stack((np.cos(_THETA),np.sin(_THETA)))


def _groups(dots,origin):
    """Group current candidates by a possible lower 19.5 mm marker chord."""
    if dots is None or not 5<=len(dots)<=40:return
    points=np.asarray(dots,float)
    if points.shape!=(len(points),2) or not np.isfinite(points).all():return
    near=points[(points[:,1]>495.)&(points[:,1]<810.)&
                (np.abs(points[:,0]-origin[0])<165.)]
    if len(near)<2:return
    i,j=np.triu_indices(len(near),k=1)
    l,r=np.where(near[i,0]<near[j,0],(i,j),(j,i))
    v=near[r]-near[l]
    w=np.linalg.norm(v,axis=1)
    m=(near[l]+near[r])*.5
    offset=np.abs(np.sum((m-origin)*v,axis=1))
    keep=(w>92.)&(w<184.)&(v[:,0]>.968*w)&(offset<.215*w*w)
    ids=np.flatnonzero(keep)
    if not 1<=len(ids)<=12:return
    for k in ids:
        u=(points-m[k])@v[k]/w[k]**2
        y=(points-m[k])@np.array([v[k,1],-v[k,0]])/w[k]**2
        # The physical face half-width is 13.55/19.5 chord lengths.
        # Keep a margin for tilt. Anything *inside* competes, even when
        # the other side of the image contains dozens of distractors.
        inside=(np.abs(u)<.795)&(y>-.28)&(y<1.98)
        if inside.sum()>6 or (~inside).sum()<2:continue
        yield np.array([near[l[k]],near[r[k]]]),points[inside]


def _port(pair):
    """Test the plane implied by these two near marks against the tool."""
    xy=rays(pair,_K,wrist.D)
    if xy is None:return None
    ray=np.c_[xy,np.ones(2)]@wrist.A[:3,:3].T
    if ray[:,0].min()<.30:return None
    ray/=ray[:,:1]
    scale=19.50/np.linalg.norm(ray[1]-ray[0])
    pts=wrist.A[:3,3]+scale*ray
    axis=(pts[1]-pts[0])/19.50
    if axis[1]<.96:return None
    centre=pts.mean(0)-16.5*np.cross([1.,0.,0.],axis)
    if (not -3.<centre[0]<76. or abs(centre[1])>9. or abs(centre[2]-3.08)>10.):return None
    return centre


def _isolated(gray,pair):
    scale=np.linalg.norm(pair[1]-pair[0])/19.5
    xy=pair[:,None,None,:]+scale*np.array([.28,1.70,2.15])[None,:,None,None]*_CIRCLE
    patch=cv.remap(gray,xy.reshape(2,-1,2).astype('f'),None,cv.INTER_LINEAR)
    patch=patch.reshape(2,3,-1).astype(float)
    dark=np.median(patch[:,0],axis=1)
    exterior=patch[:,1:].reshape(2,-1)
    contrast=exterior-dark[:,None]
    return bool(np.min(np.median(contrast,axis=1))>32. and
                np.min(np.sum(contrast>18.,axis=1))>=32 and
                np.max(np.abs(np.diff(dark)))<55.)


def _unique(choices):
    if not choices:return None
    candidate=choices[0]
    if any(np.max(np.linalg.norm(other.edge-candidate.edge,axis=1))>2.
           for other in choices[1:]):return None
    return candidate


def recover(im,gray,dots,held,previous=None):
    """Last-resort recovery only; never promote a pair to a four-dot pose."""
    if (gray is None or gray.shape!=(1080,1920) or im.shape!=(1080,1920,3)
        or dots is None or len(dots)<5):return None
    from .vision import Face,skin_on_target
    from .edge import visible_edge,supported_pair
    from .grip_pose import measure_sleeve
    from .post_safety import hand_at_contact
    sleeve=held
    if held is None:
        if previous is None:return None
        sleeve=measure_sleeve(im)
        if not sleeve or not sleeve.shoulder_observed or sleeve.bright_transition:return None
    if (getattr(sleeve,'confidence',0.)<.65 or getattr(sleeve,'wall_rms_px',10.)>.90
            or abs(getattr(sleeve,'tilt_deg',90.))>5.):return None
    shoulder=np.asarray(sleeve.shoulder,float)
    if shoulder.shape!=(2,) or not np.isfinite(shoulder).all():return None
    choices=[]
    for pair,local in _groups(dots,shoulder):
        # A current, independently visible ferrule can be segmented as
        # a small dark island. Do not exclude any other candidate.
        if held is not None:
            local=local[np.linalg.norm(local-held.lip,axis=1)>14.]
        if len(local) not in (2,4):continue
        found=visible_edge(im,pair,previous,Face)
        if found is None or not _isolated(gray,found.edge):continue
        port=_port(found.edge)
        if port is None:continue
        if len(local)==4:
            if not supported_pair(found.edge,gray,local):continue
        else:
            # When the plate is distant, a hidden rear row cannot be
            # assumed: require the complete calibrated rectangle above.
            if port[0]>30. or abs(port[1])>5.5 or abs(port[2]-3.08)>6.:continue
            if previous is not None:
                corners=np.asarray(getattr(previous,'corners',None),float)
                if corners.shape!=(4,2) or not np.isfinite(corners).all():continue
                residual=np.linalg.norm(found.edge[:,None]-corners[None,:],axis=2)
                if residual.min(1).max()>14.:continue
            else:
                # Two initially isolated marks on a crowded surface are
                # indistinguishable from a coincidental pair of fasteners.
                # Only a matching prior can establish their identity.
                continue
        if hand_at_contact(im,sleeve,*found.edge):continue
        x,y=np.rint(found.center).astype(int)
        if skin_on_target(im[y-18:y+19,x-25:x+26]):continue
        found.measured_marks=2
        choices.append(found)
    return _unique(choices)


def recover_post(gray,dots,K,D,previous=None):
    """Keep only isolated subsets, then invoke the original three-mark proof."""
    if (gray is None or gray.shape!=(1080,1920) or dots is None or len(dots)<=7):return None
    from .three_marks import recover as recover_three, supported
    choices=[]
    for pair,local in _groups(dots,K[:2,2]):
        if len(local)!=3 or not _isolated(gray,pair) or _port(pair) is None:continue
        f=recover_three(gray,local,K,D,previous)
        if f is not None and supported(f) and np.max(np.linalg.norm(f.edge-pair,axis=1))<2.:
            choices.append(f)
    return _unique(choices)

def ambiguous_slit(gray,dots,face,held):
    """An isolated round point can become a false 'slit' after a bad warp.
    Ignore unrelated out-of-face clutter. Ask for an actual A2244 contour
    or physically projectable pose only in an ambiguous central grouping.
    """
    if (face is None or face.rim is None or not face.slot or face.edge is not None
        or dots is None or len(dots)<6 or gray is None):return False
    c=np.asarray(face.corners,float)
    if c.shape!=(4,2) or not np.isfinite(c).all():return True
    size=float(np.mean(np.linalg.norm(c[[0,2]]-c[[1,3]],axis=1)))
    if not 30.<size<240.:return False
    spacing=np.linalg.norm(dots-face.center,axis=1)
    # Two unrelated islands can merge after perspective rectification.
    # Their centroid lies between both actual observations. Restrict this
    # check to the putative aperture and test independent housing support.
    twin=bool(np.min(spacing)<.12*size and np.count_nonzero(spacing<.19*size)>=2)
    if not twin and np.min(spacing)>max(3.,.045*size):return False
    H=cv.getPerspectiveTransform(c.astype('f'),np.float32([[-.5,-.5],[.5,-.5],[-.5,.5],[.5,.5]]))
    x=cv.perspectiveTransform(dots[None],H)[0]
    near=((abs(x)<[.70,.63]).all(axis=1)
          &(np.linalg.norm(np.abs(x)-.5,axis=1)>.085)&(np.abs(x[:,0])>.14))
    if held is not None and isinstance(held,(list,tuple)) and len(held)>1:
        near&=np.linalg.norm(dots-held[1],axis=1)>18.
    if not twin and not near.any():return False
    from .occupied import _projection,_real_dots
    from .wrist_outline import _edges
    from .vision import wrist_calibration
    K,D=wrist_calibration(gray.shape[1])
    for center,_,rot,_,err,far in _projection(c,K,D):
        if err<1.5 and _real_dots(gray,c):return False
        if _edges(gray,center,rot,far) is not None:return False
    return True

# 4 px/mm in the rectified 19.5 x 33 marker rectangle. Observe only
# the end facing away from the obscuring fingers. A physical 8.34 mm
# port does not extend as a constant-width strip to 7 mm from centre.
_BAR_POINTS=np.float32([[0,0],[78,0],[0,132],[78,132]])
_BAR_STRIP=np.stack(np.meshgrid(np.arange(19,60),np.arange(37,58)),axis=2).astype('f')
def linear_extension(image,corners):
    c=np.asarray(corners,'f')
    if c.shape!=(4,2) or not np.isfinite(c).all():return False
    if c[:2,1].mean()<c[2:,1].mean():c=c[[2,3,0,1]]
    grid=cv.perspectiveTransform(_BAR_STRIP,cv.getPerspectiveTransform(_BAR_POINTS,c))
    if (not np.isfinite(grid).all() or grid.min()<2. or
            np.any(grid.max(axis=(0,1))>=np.asarray(image.shape[1::-1])-2)):return False
    gray=cv.cvtColor(cv.remap(image,grid,None,cv.INTER_LINEAR),cv.COLOR_BGR2GRAY)
    bg=np.minimum(gray[:,:7].mean(1),gray[:,-7:].mean(1))
    ink=gray<.62*bg[:,None]
    first=ink.argmax(1);last=40-ink[:,::-1].argmax(1)
    width=last-first+1
    ok=(bg>50.)&(width>=4)&(width<=11)&(abs(first+last-40)<=9)&(ink.sum(1)>=width-1)
    if np.sum(ok)<18 or not ok[:3].any() or not ok[-3:].any():return False
    return bool(np.ptp(width[ok])<=3 and np.ptp((last+first)[ok])<=5)

