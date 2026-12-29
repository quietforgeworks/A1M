"""640×480 RGB coarse search for an upright, *plugged* USB-C charger.

This is an observation hint only. It supplies no pose, distance, contact, jaw
or release information. It never returns a bare receptacle as a fallback.
"""
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import cv2 as cv
import numpy as np

_MODEL=Path(__file__).with_name("occupied_global.npz")
_SHA256="38cf4d82e3f87040d55f8fedb878bc713b4c1c70361f3c6108e0e575c21699b5"
_H,W=480,640
_X=np.arange(18,622,2)
_Y=np.arange(242,454,2)
_THRESH=.996
def _candidates(image):
    """Find neutral housing footprints with upper cable and joint contrast."""
    if image is None or image.shape!=(_H,W,3) or image.dtype!=np.uint8:return None,None
    frame=image[219:473]
    gray=cv.cvtColor(frame,cv.COLOR_BGR2GRAY)
    smooth=cv.GaussianBlur(gray,(3,3),.55)
    b,g,r=cv.split(frame)
    color=cv.subtract(cv.max(b,cv.max(g,r)),cv.min(b,cv.min(g,r)))
    # The white housing below the sleeve has to be bright, fairly uniform
    # and nearly achromatic. The white cable can be darker than the desk.
    mean=cv.blur(gray,(9,7))
    colorlevel=cv.blur(color,(9,9))
    spread=cv.morphologyEx(smooth,cv.MORPH_GRADIENT,np.ones((7,7),np.uint8))
    shell=np.s_[32:244:2,18:622:2]
    port=np.s_[23:235:2,18:622:2]
    neck=np.s_[17:229:2,18:622:2]
    mask=((mean[shell]>=56)&(colorlevel[shell]<=26)&(colorlevel[port]<=26)&
        (mean[port]>=48)&(spread[shell]<85)&(spread[neck]>=9)&(spread[port]>=12))
    y,x=np.nonzero(mask)
    if not 1<=len(x)<=7500:return None,None
    return smooth,np.c_[_X[x],_Y[y]-219]

def _features(gray,uv):
    """Illumination-normalised context and high-resolution sleeve region."""
    x,y=uv.T
    patches=np.lib.stride_tricks.sliding_window_view(gray,(33,25))[y-16,x-12]
    coarse=patches[:,::2,::2].reshape(len(uv),-1).astype(np.float32)
    middle=patches[:,2:21,7:18].reshape(len(uv),-1).astype(np.float32)
    mean=coarse.mean(axis=1,keepdims=True)
    sigma=np.maximum(10.,coarse.std(axis=1,keepdims=True))
    X=np.concatenate(((coarse-mean)/sigma,(middle-mean)/sigma),axis=1)
    return np.clip(X,-4.,4.,out=X)

def _predict(X,params):
    a,b,c,d,e,f=params
    h=np.maximum(X@a+b,0.)
    k=np.maximum(h@c+d,0.)
    return (1./(1.+np.exp(np.clip(-(k@e+f),-40,40)))).ravel()

@lru_cache(maxsize=1)
def _load():
    raw=_MODEL.read_bytes()
    if sha256(raw).hexdigest()!=_SHA256:raise ValueError("带线全局模型校验失败")
    with np.load(BytesIO(raw),allow_pickle=False) as data:
        params=tuple(data[f'w{i}'].astype(np.float32) for i in range(6))
    if (tuple(x.shape for x in params)!=((430,64),(64,),(64,24),(24,),(24,1),(1,))
            or not all(np.isfinite(x).all() for x in params)):
        raise ValueError("带线全局模型格式不符")
    return params

def _peaks(image,model=None):
    gray,uv=_candidates(image)
    if gray is None:return np.empty((0,2)),np.empty(0)
    prob=_predict(_features(gray,uv),_load() if model is None else model)
    return uv+[0,219],prob

def _select(uv,score):
    if not len(score) or not np.isfinite(score).all():return None
    i=score.argmax()
    if score[i]<_THRESH:return None
    d=np.linalg.norm(uv-uv[i],axis=1)
    if np.any((d>9.)&(score>.92)):return None
    near=(d<=4.)&(score>.78)
    if near.sum()<2:return None
    return np.average(uv[near],weights=score[near]**3,axis=0)

def _measurement(im):
    """Demand a two-dimensional response, not an isolated peak on a cable."""
    gray,uv=_candidates(im)
    if gray is None:return None,np.empty((0,2)),np.empty(0)
    model=_load()
    score=_predict(_features(gray,uv),model)
    screen=uv+[0,219]
    if _select(screen,score) is None:return None,screen,score
    # Rescan at native resolution around the strongest coarse response.
    # A thin ridge or a point-like reflection cannot provide this support.
    centre=uv[score.argmax()]
    probes=centre+_FINE
    strong=_predict(_features(gray,probes),model)>.96
    if np.count_nonzero(strong)<7:return None,screen,score
    support=probes[strong]
    mean=support.mean(axis=0)
    residual=support-mean
    variance=np.linalg.eigvalsh(residual.T@residual/len(support))
    if variance[0]<.30:return None,screen,score
    return mean+[0.,219.],screen,score

_FINE=np.mgrid[-3:4,-3:4].reshape(2,-1).T.copy()

def locate_plugged_global(im):
    """Return the approximate sleeve root in the original 640×480 frame."""
    return _measurement(im)[0]
