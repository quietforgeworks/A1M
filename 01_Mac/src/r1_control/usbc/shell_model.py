"""3-D USB-C shell swept through the locally registered entrance, in mm.

The mating dimensions in profile.json are nominal mechanical priors. They
are deliberately distinct from the width of a dark optical feature. The
shell is an extrusion of a stadium (line segment plus disk). Its intersection
with a tilted plane is the same convex section under a 2x2 linear map.
Positive support distances are free space. The model does not authorize
a stroke, determine a force or claim a hardware-tolerance measurement.
"""
from __future__ import annotations
from dataclasses import asdict, dataclass
from functools import lru_cache
import math
import numpy as np

from .alignment import axes
from .geometry_usb import Target
from .plug_axis import plug_rotation

# Principal normals are indices 0,16,32,48. Curves matter in diagonal
# offset and yaw, even when the four supporting sides look well aligned.
_ANGLE=np.arange(64)*math.tau/64.
_DIR=np.column_stack([np.cos(_ANGLE),np.sin(_ANGLE)])
_CARD=[32,0,48,16]

@dataclass(frozen=True)
class SectionFit:
    # Minus long, plus long, minus short, plus short. Always in socket axes.
    mouth_mm:tuple
    body_mm:tuple
    minimum_mm:float
    worst_normal_deg:float
    limiting_end:str
    balance_mm:tuple
    runout_mm:tuple
    gap_mm:float
    low_lip_gap_mm:float
    model_ok:bool

    def as_dict(self):return asdict(self)


def _dimensions(cfg):
    a=float(cfg['plug_width_mm']);b=float(cfg.get('plug_thickness_mm',2.40))
    c,d=map(float,cfg.get('socket_shell_mm',(8.34,2.56)))
    chamfer=float(cfg.get('plug_chamfer_mm',.1));depth=float(cfg['seat_depth_mm'])
    if not (8.0<a<8.5 and 2.15<b<2.55 and a<c<8.65 and b<d<2.85
            and 0.<=chamfer<=.20 and 0.<depth<=6.5):
        raise ValueError("插头与孔口截面尺寸不一致")
    return a,b,c,d,chamfer,depth

def _local(R,cfg):
    plug=plug_rotation(R,cfg)
    angle=math.radians(cfg['plug_twist_deg'])
    long=plug[:,2]*math.cos(angle)+plug[:,1]*math.sin(angle)
    short=plug[:,1]*math.cos(angle)-plug[:,2]*math.sin(angle)
    return plug[:,0],np.column_stack([long,short])

def _support(direction,width,thickness):
    return (.5*(width-thickness)*abs(direction[:,0])+
            .5*thickness*np.hypot(direction[:,0],direction[:,1]))

def section_fit(target,tip,rotation,cfg,*,in_flight=False):
    """Compare opposing walls, the entry chamfer, and the swept full shank.

    At final depth D, the axis crosses the entrance at tip_xy - D*e_xy/k,
    with k=-e.n. Between the nose and the mouth every support is affine
    in depth on the cylindrical shank, so checking both ends is sufficient.
    The nose chamfer is evaluated separately. With an oblique axis the
    projected full-section envelope is a conservative bound near the ends.
    """
    B=axes(target)
    p=B.T@(np.asarray(tip,float)-target.xyz)
    axis,section=_local(rotation,cfg)
    e=B.T@axis;U=B.T@section
    k=-e[2]
    if not (np.isfinite(p).all() and np.isfinite(U).all() and .95<k<1.000001):return None
    a,b,c,d,chamfer,depth=_dimensions(cfg)
    slope=-e[:2]/k
    M=U[:2]-np.outer(slope,U[2])
    # Transform the support directions into the plane of the metal.
    uv=_DIR@M
    clearance=_support(_DIR,c,d)-_support(uv,a,b)
    near=clearance-_DIR@p[:2]
    mouth=near+chamfer*np.hypot(uv[:,0],uv[:,1])
    run=slope*depth
    end=near-_DIR@run
    worst=np.minimum(near,end)
    i=int(np.argmin(worst))
    dz=.5*((a-b)*abs(U[2,0])+b*math.hypot(*U[2]))
    # Equalise opposite *worst* clearances. This centers the swept body
    # when the actual grip axis is tilted, not just its visible front edge.
    balance=.5*np.array([worst[32]-worst[0],worst[48]-worst[16]])
    # This is a pose residual test with a bounded optical allowance. A
    # negative nominal clearance is not proof of contact. The original
    # alignment, independent views, fresh feedback and load checks remain.
    # Apply the operator's radial capture tolerance to the entire *swept*
    # silhouette, not a per-axis box which admits excessive diagonal error.
    # A tilted or twisted shell can exceed the envelope with its centre inside.
    limit=min(.50,float(cfg.get('trial_entry_mm',.50)))
    if in_flight:limit=min(.60,limit+.10)
    reference=_support(_DIR,c,d)-_support(_DIR,a,b)
    ok=bool(limit>0. and np.linalg.norm(p[:2])<=limit+1.e-8
            and np.max(reference-worst)<=limit+1.e-8)
    return SectionFit(tuple(map(float,mouth[_CARD])),tuple(map(float,worst[_CARD])),
        float(worst[i]),float(i*360./len(_DIR)),'mouth' if end[i]<near[i] else 'nose',
        tuple(map(float,balance)),tuple(map(float,run)),float(p[2]),float(p[2]-dz),ok)


def reset_registration(cfg):
    cfg.pop('_rim_anchor',None)
    cfg.pop('_rim_tool_yz_mm',None)

def bind_rim(target,estimate,hand,cfg):
    """Record a *local* offset, never an old world-coordinate motion goal."""
    reset_registration(cfg)
    if (target is None or estimate is None or estimate.confidence<.70
        or not any(estimate.valid) or estimate.source=='occluded_registered'):return target
    v=np.asarray(estimate.offset_mm,float)
    if v.shape!=(2,) or np.shape(estimate.valid)!=(2,):return target
    limits=[.65,.68 if estimate.source=='local_walls' else .48]
    usable=np.asarray(estimate.valid,bool)&np.isfinite(v)&(np.abs(v)<=limits)
    if not usable.any():return target
    v=np.where(usable,v,0.)
    B=axes(target)
    cfg['_rim_anchor']=dict(mark=target.xyz.tolist(),basis=B.tolist(),offset=v.tolist(),
                            stamp=int(estimate.stamp_ns),source=estimate.source,valid=usable.tolist())
    # Marker projections for a centred connector must subtract this offset.
    cfg['_rim_tool_yz_mm']=((plug_rotation(hand,cfg).T@(B[:,:2]@v))[1:]).tolist()
    return registered(target,cfg)

def registered(target,cfg):
    anchor=cfg.get('_rim_anchor')
    if anchor is None or target is None or hasattr(target,'registration_mm'):return target
    B=axes(target)
    ref=np.asarray(anchor['basis'])
    v=np.array(anchor['offset'],float)
    # Transport the measured bias using the current marker axes. A new
    # object, an ambiguous normal or another observation side invalidates it.
    if (np.linalg.norm(target.xyz-np.asarray(anchor['mark']))>6.
        or abs(float(B[:,0]@ref[:,0]))<.991 or B[:,2]@ref[:,2]<.996):return target
    if B[:,0]@ref[:,0]<0.:v=-v
    points=target.points.copy()
    points[-1]+=B[:,:2]@v
    out=Target(points,target.slot,recenter_only=getattr(target,'recenter_only',False))
    out.registration_mm=v
    return out

@lru_cache(maxsize=6)
def stadium(width,thickness):
    """Ordered contour, including the two straight tangents."""
    a=np.linspace(-math.pi*.5,math.pi*.5,25)
    arc=np.column_stack([.5*(width-thickness)+.5*thickness*np.cos(a),
                         .5*thickness*np.sin(a)])
    pts=np.vstack([arc,-arc,arc[:1]])
    pts.flags.writeable=False
    return pts

def view_sections(q,target,tip,rotation,cfg,shape):
    """Show the aperture and shell in the SAME rim plane.

    The plug is translated only along the port normal for preview. No image
    centroid, exposed-end pixel or hidden lip can become an XY setpoint.
    """
    from .geometry_usb import project
    B=axes(target)
    axis,U=_local(rotation,cfg)
    n=B[:,2];k=-axis@n
    if k<.95:return None
    a,b,c,d,_,depth=_dimensions(cfg)
    # At the current insertion depth, show the cross-section at the rim.
    s=float(np.clip((target.xyz-tip)@n,0.,depth))
    contour=tip+stadium(a,b)@U.T
    contour=contour-n*((contour-target.xyz)@n)[:,None]-np.outer(((contour-tip)@n-s)/(-k),axis+n*k)
    port=target.xyz+stadium(c,d)@B[:,:2].T
    pixels=project(q,np.vstack([port,contour]),shape)
    if pixels is None or not np.isfinite(pixels).all():return None
    return tuple(np.split(pixels,2))

