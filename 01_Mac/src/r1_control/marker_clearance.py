"""Conservative clearance certification for the marker's existing sweep samples."""
from functools import lru_cache
import ctypes
from pathlib import Path

import numpy as np

EPS = 1e-5


@lru_cache(maxsize=1)
def rig_numpy():
    from clearance import _rig
    result=[]
    for parent,offset,rotation,axis in _rig():
        if axis is None:
            result.append((parent,offset,rotation,None,None,None))
            continue
        x,y,z=axis
        cross=np.array([[0.,-z,y],[z,0.,-x],[-y,x,0.]])
        result.append((parent,offset,rotation,axis,np.outer(axis,axis),cross))
    return result


def batch_poses(path, gap):
    n=len(path)
    rotation=np.empty((n,12,3,3))
    position=np.empty((n,12,3))
    eyes=np.eye(3)
    for i,(parent,offset,relative,axis,square,cross) in enumerate(rig_numpy()):
        if parent < 0:
            rotation[:,i]=relative
            position[:,i]=offset+[0.,0.,.026]
        else:
            base=rotation[:,parent]
            rotation[:,i]=base@relative
            position[:,i]=position[:,parent]+base@offset
        if i in (10,11):
            position[:,i]+=(rotation[:,i]@axis)*(gap*.0005+.001)
        elif axis is not None:
            a=path[:,i-1,None,None]
            cosine=np.cos(a)
            rotation[:,i]=rotation[:,i]@(cosine*eyes+(1.-cosine)*square+np.sin(a)*cross)
    return rotation,position*1000.


def jacobians(rotation,position):
    axes=np.array([entry[3] for entry in rig_numpy()[1:8]])
    direction=np.einsum("njkl,jl->njk",rotation[:,1:8],axes)
    tcp=position[:,7]*.001+rotation[:,7]@np.array([0.,-.12,0.])
    linear=np.cross(direction,tcp[:,None,:]-position[:,1:8]*.001)
    return np.concatenate((linear,direction),axis=2).transpose(0,2,1)


@lru_cache(maxsize=1)
def _aabb_backend():
    try:
        library=ctypes.CDLL(str(Path(__file__).with_name("marker_forecast.dylib")))
        mark=library.marker_aabb_candidates
    except (OSError,AttributeError):
        return None
    floats=np.ctypeslib.ndpointer(dtype=np.float64,flags="C_CONTIGUOUS")
    ints=np.ctypeslib.ndpointer(dtype=np.int32,flags="C_CONTIGUOUS")
    output=np.ctypeslib.ndpointer(dtype=np.uint8,flags="C_CONTIGUOUS")
    mark.argtypes=[floats,floats,ints,floats,ctypes.c_int,ctypes.c_int,ctypes.c_int,output]
    mark.restype=None
    return mark


def aabb_candidates(centers,extents,pairs):
    pair_array=np.array(pairs)
    ab=np.ascontiguousarray(pair_array[:,:2],dtype=np.int32)
    threshold=(pair_array[:,2]+EPS)**2
    native=_aabb_backend()
    if native:
        result=np.empty((len(centers),len(pairs)),dtype=np.uint8)
        native(np.ascontiguousarray(centers),np.ascontiguousarray(extents),ab,threshold,
               centers.shape[0],centers.shape[1],len(pairs),result)
        return result.view(np.bool_)
    left,right=ab.T
    lower=np.maximum(np.abs(centers[:,left]-centers[:,right])-extents[:,left]-extents[:,right],0.)
    return np.einsum("nki,nki->nk",lower,lower)<=threshold


def certify_clearance(path,gap,env,limits,poll=lambda:None):
    """Return True only when every original threshold is proven clear.

    For uncertain or failing inputs the caller runs the existing exact sweep.
    """
    from clearance import coal, _bounds, _fixed_shapes, dist, IDENT, LOW, HIGH
    q=np.asarray(path,dtype=float)
    if (q.ndim!=2 or q.shape[1]!=7 or not len(q) or not np.isfinite(q).all()
            or not np.isfinite(gap) or any(not isinstance(shape,coal.Convex) for shape in env.values())):
        return False
    margin=np.minimum(HIGH-np.degrees(q),np.degrees(q)-LOW)
    if np.min(margin)<=limits["margin"]+EPS:
        return False
    rotations, positions=batch_poses(q,gap)
    jac=jacobians(rotations,positions)
    try:
        # Positive definiteness of JJ^T - threshold² I proves the same
        # singular-value inequality; uncertain cases fall back to old SVD.
        np.linalg.cholesky(jac @ jac.transpose(0,2,1) - (limits["sv"]+1e-8)**2*np.eye(6))
    except np.linalg.LinAlgError:
        return False
    fixed,axes,body_pairs,(local_centers,local_extents),outer=_fixed_shapes()
    n=len(fixed)
    r=rotations[:,axes]
    p=positions[:,axes]
    shapes=fixed+list(env.values())
    if env:
        center,extent=_bounds(list(env.values()))
        local_centers=np.vstack((local_centers,center))
        local_extents=np.vstack((local_extents,extent))
        r=np.concatenate((r,np.broadcast_to(np.eye(3),(len(q),len(env),3,3))),axis=1)
        p=np.concatenate((p,np.zeros((len(q),len(env),3))),axis=1)
    centers=p+(r@local_centers[...,None])[...,0]
    extents=(np.abs(r)@local_extents[...,None])[...,0]
    pairs=[(a,b,limits["self"]) for a,b,_ in body_pairs]
    pairs.append((0,2,limits["shoulder"]))
    for j,key in enumerate(env):
        first=2 if key in ("bin","foam","carton","desk") else 1
        pairs.extend((i,n+j,limits.get(key,12.)) for i in range(first,12+outer) if i!=9)
    active=aabb_candidates(centers,extents,pairs)
    for index in np.flatnonzero(np.any(active,axis=0)):
        poll()
        aa,bb,limit=pairs[index]
        # Describe the second shape in the first shape's local frame.
        ids=np.flatnonzero(active[:,index])
        inv=r[ids,aa].transpose(0,2,1)
        rel_r=inv@r[ids,bb]
        rel_p=(inv@(p[ids,bb]-p[ids,aa])[...,None])[...,0]
        rel_center=rel_p+rel_r@local_centers[bb]
        radius=float(np.linalg.norm(local_extents[bb]))
        pending=np.arange(len(ids))
        while pending.size:
            mid=pending[len(pending)//2]
            distance=float(dist(shapes[aa],IDENT,shapes[bb],coal.Transform3s(rel_r[mid],rel_p[mid])))
            if not np.isfinite(distance) or distance<=limit+EPS:
                return False
            # The Frobenius norm bounds rotation's spectral norm. By the
            # triangle inequality, these displacements can only reduce
            # clearance by the conservative amount calculated here.
            travel=np.linalg.norm(rel_center[pending]-rel_center[mid],axis=1)
            travel+=radius*np.linalg.norm(rel_r[pending]-rel_r[mid],axis=(1,2))
            pending=pending[travel>=distance-limit-EPS]
    return True
