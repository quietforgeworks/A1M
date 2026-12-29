"""Optional second view of each global USB-C slit and its local housing.

Uses only image patches centred on the current proposal. A model read
failure disables both the supplemental stage and its light correction.
"""
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import cv2 as cv
import numpy as np

_MODEL=Path(__file__).with_name('global_appearance.npz')
_DIGEST='cbdbac6f217bd82d7d7a961d1eeef74a22835fcca74d343e9c6c8ff499077105'
_SHAPES=((345,32),(32,),(32,12),(12,),(12,1),(1,))

@lru_cache(maxsize=1)
def load_weights():
    try:
        raw=_MODEL.read_bytes()
    except OSError:
        return None
    if sha256(raw).hexdigest()!=_DIGEST:return None
    with np.load(BytesIO(raw),allow_pickle=False) as z:
        weights=tuple(z[f'w{i}'] for i in range(6))
    if tuple(w.shape for w in weights)!=_SHAPES:return None
    if not all(w.dtype==np.float32 and np.isfinite(w).all() for w in weights):return None
    return weights

# Local coordinates are markers on the face and visible upper housing,
# never tabletop or fixed world coordinates.
yy,xx=np.mgrid[-7:14,-8:9]
valid=((yy>=-6)&(yy<=6)&(abs(xx)<=7))|((yy>=7)&(abs(xx)<=5))
_y=yy[valid];_x=xx[valid]
core=(abs(_x)<=4)&(abs(_y)<=3)
body=(_y>=7)&(abs(_x)<=4)
flank=(abs(_y)<=3)&(abs(_x)>=5)
left=flank&(_x<0);right=flank&(_x>0)
def describe(values,depth,chroma):
    lum=values.astype('f');holes=depth.astype('f')
    mu=lum.mean(1);width=np.maximum(lum.std(1),8.)
    raw=(lum-mu[:,None])/width[:,None]
    norm=holes/np.maximum(12.,holes.max(axis=1,keepdims=True))
    block=lum[:,body]
    c=lum[:,core]
    stats=np.column_stack((mu/120.-1.,width/32.,c.std(1)/22.,c.min(1)/128.-1.,
             block.mean(1)/120.-1.,block.std(1)/18.,chroma.mean(1)/12.,
             holes.max(1)/64.,lum[:,left].mean(1)/128.-1.,lum[:,right].mean(1)/128.-1.))
    f=np.concatenate([raw,norm*1.5,stats],axis=1).astype('f')
    return np.clip(f,-4.,4.,out=f)
def score(matrix,params):
    a,b,c,d,e,f=params
    h=np.maximum(matrix@a+b,0.)
    g=np.maximum(h@c+d,0.)
    return 1./(1.+np.exp(-np.clip((g@e+f).ravel(),-40,40)))
def predict(gray,valley,uv,chroma,params):
    x,y=uv.T
    j=y[:,None]+_y;i=x[:,None]+_x
    return score(describe(gray[j,i],valley[j[:,core],i[:,core]],chroma[j,i]),params)

def normalize_light(im):
    # A global cast may be estimated only from many spatially distributed,
    # unsaturated, mutually consistent light patches.
    if im is None or im.shape!=(480,640,3) or im.dtype!=np.uint8:return im
    grid=im[13::34,12::32]
    # Apply a bounded global gain in a uniformly underexposed scene.
    if np.count_nonzero(grid[:,:,1]>142)<.075*grid.shape[0]*grid.shape[1]:
        level=float(np.percentile(grid[:,:,1],90))
        if 48.<=level<135.:
            im=cv.convertScaleAbs(im,alpha=min(1.64,165./level))
            grid=im[13::34,12::32]
    delta=grid[:,:,2].astype(np.int16)-grid[:,:,0]
    if np.count_nonzero(abs(delta)>15)<delta.size*.30:return im
    good=(grid.min(axis=2)>92)&(grid.max(axis=2)<252)&(np.ptp(grid,axis=2)<47)
    if np.count_nonzero(good)<grid.shape[0]*grid.shape[1]*.28:return im
    x=grid[good].astype(np.float32);x-=x.mean(1,keepdims=True)
    center=np.median(x,axis=0)
    if np.ptp(center)<14 or np.ptp(center)>44:return im
    if np.max(np.median(abs(x-center),axis=0))>4.5:return im
    if np.count_nonzero(np.max(abs(x-center),axis=1)<8)<.28*delta.size:return im
    out=cv.add(im,tuple([-float(c) for c in center]+[0.]))
    return out

def consistent(gray,uv,primary,secondary):
    if secondary<.10 or (primary<.945 and secondary<.5):return False
    if secondary>=.90:return True
    x,y=uv
    wall=gray[y+6:y+12,x-4:x+5]
    flank=.5*(int(gray[y,x-6])+int(gray[y,x+6]))
    return not (gray[y,x]<.455*wall.mean() and wall.std()<3.5 and abs(flank-wall.mean())<8.)


def _ray_indices():
    # 36 directions, nine possible lateral offsets, nine pixels outwards.
    # Test both flanks of each line to reject a broad shadow or casing edge.
    angle = np.arange(36) * np.pi / 18.
    direction = np.stack((np.cos(angle), np.sin(angle)), axis=1)
    perpendicular = direction[:, ::-1] * [-1, 1]
    distance = np.arange(3, 12).reshape(1, 1, 1, -1, 1)
    offsets = (np.arange(-4, 5).reshape(1, -1, 1, 1, 1)
               + np.array([-2.5, 0., 2.5]).reshape(1, 1, -1, 1, 1))
    points = (direction[:, None, None, None] * distance
              + perpendicular[:, None, None, None] * offsets)
    points = np.rint(points.reshape(-1, 3, 9, 2)).astype(np.intp)
    return points[..., 1], points[..., 0]


_Y, _X = _ray_indices()
# Quantized oblique rays may revisit a pixel. Count each position only once.
_UNIQUE = np.ones_like(_X[:, 1], dtype=bool)
_UNIQUE[:, 1:] = ((np.diff(_Y[:, 1], axis=1) != 0) |
                  (np.diff(_X[:, 1], axis=1) != 0))


_ON_AXIS = abs(np.arange(len(_X)) % 9 - 4) <= 1

def cable_line(gray, xy, *, independent_slit=False):
    """Veto a new lock on a cord without modifying the measured location."""
    x, y = np.rint(xy).astype(np.intp)
    y -= 220
    if x < 13 or x+13 >= gray.shape[1] or y < 13 or y+13 >= gray.shape[0]:
        return False
    wall = gray[y+6:y+12, x-4:x+5]
    level = max(75., float(wall.mean()))
    a, line, b = np.moveaxis(gray[y+_Y, x+_X].astype(np.float32), 1, 0)
    side = np.minimum(a, b)
    contrast = side - line
    clear = (contrast > .17*level) & (side > .48*level) & (line < .77*level)
    dark = (contrast > .15*level) & (.5*(a+b)-line > .235*level) & (line < .63*level)
    # Require one coherent profile over the ray. Mixing isolated dark
    # patches with a bright rim can otherwise mimic a long cable.
    rays = ((np.count_nonzero(clear & _UNIQUE, axis=-1) >= 7)
            | (np.count_nonzero(dark & _UNIQUE, axis=-1) >= 7))
    # Keep a clear directly observed slot when another cable passes
    # nearby. A line crossing the central three pixels still vetoes it.
    return bool(np.any(rays & _ON_AXIS) if independent_slit else np.any(rays))
