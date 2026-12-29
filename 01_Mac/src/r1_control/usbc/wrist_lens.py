"""Wrist-only calibrated rays. Millimetre transforms stay in geometry_usb.

The recorded radial polynomial has a maximum well before the corners.
The tangent continuation is an image search prior, never a metric ray.
"""
import numpy as np
import cv2 as cv

METRIC_RADIUS=.94
DIRECTION_RADIUS=1.10
TANGENT=1.05
_EPS=1.e-11

def radius(xy):
    return np.sqrt(np.sum(xy*xy,axis=-1))

def normalized(uv,K):
    return (np.asarray(uv,float)-K[:2,2])/K.diagonal()[:2]

def radial(r,D,extended=False):
    a,b=np.asarray(D).reshape(-1)[:2]
    term=r*(1.+r*r*(a+b*r*r))
    if extended:
        limit=TANGENT
        base=limit*(1.+limit**2*(a+b*limit**2))
        slope=1.+3.*a*limit**2+5.*b*limit**4
        term=np.where(r>limit,base+slope*(r-limit),term)
    return term

def rays(uv,K,D,*,search=False):
    uv=np.asarray(uv,float)
    if uv.ndim!=2 or uv.shape[1]!=2 or not len(uv) or not np.isfinite(uv).all():return None
    xy=normalized(uv,K)
    rd=radius(xy)
    if not np.isfinite(rd).all() or np.max(rd)>(1.85 if search else DIRECTION_RADIUS):return None
    # Full measured tangential terms, should later profiles provide them, are
    # never extrapolated using an assumed radial-only approximation.
    D=np.asarray(D,float).ravel()
    if not np.isfinite(D).all():return None
    if len(D)!=5 or np.any(D[2:]):
        if search:return None
        ans=cv.undistortPointsIter(uv[:,None,:],K,D,None,None,(3,40,1.e-9)).reshape(-1,2)
        v=cv.projectPoints(np.c_[ans,np.ones(len(ans))],np.zeros(3),np.zeros(3),K,D)[0].reshape(-1,2)
        if not np.isfinite(v).all() or np.max(radius(v-uv))>.03:return None
        return ans
    # calib 1.0.3, derivative remains positive up to 1.406178. Reject the
    # folded branch and validate the result against the original pixels.
    a,b=D[:2]
    lim=TANGENT if search else 1.27
    if min(1.,1.+3*a*lim**2+5*b*lim**4)<.1:return None
    r=np.minimum(rd,lim).copy()
    for _ in range(6):
        rr=r*r
        r=np.clip(r-(r*(1.+rr*(a+b*rr))-rd)/(1.+rr*(3*a+5*b*rr)),0.,lim)
    if search:
        boundary=radial(lim,D)
        r=np.where(rd>boundary,lim+(rd-boundary)/(1.+3*a*lim**2+5*b*lim**4),r)
    if np.max(abs(radial(r,D,search)-rd))>1.e-8:return None
    return xy*(r/np.maximum(rd,_EPS))[:,None]

def pixels(xyz,K,D,extended=False):
    if not extended:
        return cv.projectPoints(xyz,np.zeros(3),np.zeros(3),K,D)[0].reshape(-1,2)
    ray=xyz[:,:2]/xyz[:,2:]
    r=radius(ray)
    return ray*(radial(r,D,True)/np.maximum(_EPS,r))[:,None]*K.diagonal()[:2]+K[:2,2]
