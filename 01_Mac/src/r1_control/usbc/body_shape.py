"""Timestamped A2244 outer-face constraints, independent of aperture visibility.

Only a rigid change from a previously observed shell can contribute a small
lateral innovation. The unknown manufacturing and printing offsets are fitted
on this object. A missing side contributes no measurement on its axis.
"""
from dataclasses import dataclass
import math
import numpy as np
import cv2 as cv
from .axis_vision import _image_points
from .rail_geometry import RailTrack, measure as measure_rails

# +/- X are the short ends. +/- Y are the long sides. The grey insert is
# inside a 42.25 x 27.10 body. The caliper dimensions guide a search band.
_RADIUS=4.1
_EXTENT=np.array([42.25/2.-.98,27.10/2.-.98])
_SIDES=np.array([[-1.,0.],[1.,0.],[0.,-1.],[0.,1.]])
_RANGE=np.arange(-2.72,2.73,.16)
def _grid():
    p=[];n=[];side=[]
    for k,v in enumerate(_SIDES):
        for a in np.linspace(-1.,1.,21):
            p.append(v*_EXTENT+np.abs(v[::-1])*a*(7.05 if k<2 else 13.5));n.append(v);side.append(k)
    for k in range(4):
        for a in np.linspace(.10,math.pi*.5-.10,8)+k*math.pi*.5:
            normal=np.array([math.cos(a),math.sin(a)])
            p.append(np.sign(normal)*(_EXTENT-_RADIUS)+normal*_RADIUS)
            n.append(normal);side.append(4+k)
    return np.asarray(p),np.asarray(n),np.asarray(side)
_P,_N,_GROUP=_grid()
_I=np.arange(len(_P))
_J=np.column_stack((_N,_P[:,0]*_N[:,1]-_P[:,1]*_N[:,0]))
_NORM=_J[:,2]/16.
_TRANSLATION=np.column_stack((_N,_NORM))

@dataclass(frozen=True)
class Edges:
    distance:np.ndarray
    weight:np.ndarray
    pixels:np.ndarray
    side_counts:tuple

@dataclass(frozen=True)
class Constraint:
    stamp:int
    delta:np.ndarray
    angle:float
    support:tuple
    measured:tuple
    residual:float
    edges:Edges

def extract(image,C,K,center,B,offset=(0.,0.)):
    if (not isinstance(image,np.ndarray) or image.dtype!=np.uint8 or image.ndim!=3
        or image.shape[2]!=3 or not np.isfinite(center).all() or not np.isfinite(B).all()):return None
    # Project actual metric profiles through the calibrated lens. Quadratic
    # interpolation of the short (5.44 mm) cross-section saves thousands of
    # projections. The two tips and centre remain exact.
    origin=center+_P@B[:,:2].T;normals=_N@B[:,:2].T
    pts=_image_points(C,K,np.concatenate([origin,origin-2.72*normals,origin+2.72*normals]))
    if pts is None or not np.isfinite(pts).all():return None
    roots,low,high=pts.reshape(3,-1,2)
    scale=np.linalg.norm(high-low,axis=1)/5.44
    mask=(scale>2.6)&(scale<14.)
    if not mask.any():return None
    u=_RANGE[None,:,None]/2.72
    grid=roots[:,None,:]+.5*u*((high-low)[:,None,:]+u*(high+low-2.*roots)[:,None,:])
    relative=grid-offset
    mask&=np.all((relative>2)&(relative<np.asarray(image.shape[1::-1])-3),axis=(1,2))
    tile=cv.remap(image,relative.astype('f'),None,cv.INTER_LINEAR)
    g=cv.GaussianBlur(cv.cvtColor(tile,cv.COLOR_BGR2GRAY),(5,1),.80).astype('f')
    gradient=g[:,4:]-g[:,:-4]
    candidates=np.arange(3,gradient.shape[1]-3)
    ix=candidates[np.argmax(gradient[:,candidates]-.85*np.abs(_RANGE[candidates+2]),axis=1)]
    a=gradient[_I,ix-1];b=gradient[_I,ix];d=gradient[_I,ix+1]
    sub=np.clip(.5*(a-d)/np.minimum(a-2*b+d,-1.e-5),-.5,.5)
    distance=_RANGE[ix+2]+.16*sub
    start=g[_I,ix-2];end=g[_I,ix+6]
    channel=tile[_I,ix+2].astype(float)
    red=channel[:,2]
    mask&=((start>=39)&(start<246)&(end>55)&(end-start>=5.)&
           (b>4.5)&(b<160.)&(abs(distance)<1.82)&
           ~((red-channel[:,0]>35)&(red-channel[:,1]>14)&(red>65)))
    # Retain a side only when several neighboring rays see the same surface.
    head=distance[:84].reshape(4,21)
    visible=mask[:84].reshape(4,21)
    sorted_dist=np.sort(np.where(visible,head,10.),axis=1)
    mid=sorted_dist[np.arange(4),np.maximum(0,visible.sum(1)-1)//2]
    visible&=abs(head-mid[:,None])<.62
    visible&=(visible.sum(1)>=5)[:,None]
    counts=tuple(int(x) for x in visible.sum(1))
    # Corner residuals are separate redundant constraints. A missing
    # corner cannot reject evidence measured along another edge.
    corner=mask[84:].reshape(4,8)
    corner&=(corner.sum(1)>=4)[:,None]
    if not max(counts) and not corner.any():return None
    weight=mask.astype(float)*np.clip(b/26.,.24,1.)
    weight[84:]*=.62
    pixels=grid[_I,ix+2]+(high-low)*(.16/5.44*sub[:,None])
    return Edges(distance,weight,pixels,counts)

def solve(anchor,current,stamp):
    active=np.minimum(anchor.weight,current.weight)
    error=current.distance-anchor.distance
    active[abs(error)>1.1]=0.
    counts=np.bincount(_GROUP,weights=(active>0).astype('i'),minlength=8)
    support=tuple(int(k) for k in counts[:4])
    xok=max(support[:2])>=5
    yok=max(support[2:])>=5
    if not (xok or yok):return None
    use=np.array([xok,yok,sum(support)>=15 and max(support)>=9])
    # Rank preservation: only axes with real side support enter the solve.
    # If scale cannot be observed, use the registration for that component.
    for k in range(4):
        if counts[k]<5:active[_GROUP==k]=0.
    A=_TRANSLATION[:,use]
    base=active.copy()
    if not (xok and yok):base[84:]=0.
    if np.count_nonzero(base)<5:return None
    weight=base
    for step in range(3):
        h=A.T@(weight[:,None]*A)
        if np.linalg.cond(h)>140.:return None
        coeff=np.linalg.solve(h,A.T@(weight*error))
        residual=abs(error-A@coeff)
        weight=base*np.minimum(1.,.105/np.maximum(residual,1.e-7))
    selected=(weight>.1)&(residual<.27)
    if np.count_nonzero(selected)<5:return None
    all_coef=np.zeros(3);all_coef[use]=coeff
    rms=math.sqrt(float(np.average(residual[selected]**2,weights=weight[selected])))
    if not np.isfinite(all_coef).all() or rms>.16:return None
    # Dissociate a gross error on one axis from valid evidence on the other.
    trusted=np.bincount(_GROUP,weights=selected.astype(float),minlength=8)
    xok=xok and max(trusted[:2])>=5 and abs(all_coef[0])<=.62
    yok=yok and max(trusted[2:4])>=5 and abs(all_coef[1])<=.62
    if not(xok or yok):return None
    if not xok:all_coef[0]=0.
    if not yok:all_coef[1]=0.
    if (not xok and use[0]) or (not yok and use[1]):all_coef[2]=0.
    # A one-sided constraint is deliberately weaker than an opposing pair.
    for k in range(2):
        if min(trusted[2*k:2*k+2])<5:all_coef[k]*=.50
    correction=np.clip(all_coef[:2],-.18,.18)
    return Constraint(stamp,correction,float(np.clip(all_coef[2]/16.,-.007,.007)),
                      support,(bool(xok),bool(yok)),rms,current)

class ShellTrack:
    def __init__(self):
        self.reset()
    def reset(self):
        self.reference=None;self.last=0;self.metrics=None;self.valid=0
        self.last_result=None
        self.rails=RailTrack()
    def update(self,stamp,origin,B,edges,*,direct):
        if stamp==self.last:return self.last_result
        if stamp<self.last:return None
        self.last=stamp;self.last_result=None;self.metrics=None
        if edges is None:return None
        self.metrics=edges
        base=self.reference
        if (base is None or stamp-base[0]>950_000_000 or np.linalg.norm(origin-base[1])>3.
            or B[:,0]@base[2][:,0]<.994 or B[:,2]@base[2][:,2]<.998):
            self.reference=None
            if direct:self.reference=(stamp,origin.copy(),B.copy(),edges)
            return None
        result=solve(base[3],edges,stamp)
        if result is not None:self.valid+=1
        self.last_result=result
        # The anchor is never generated from an estimate. Refresh on a
        # better-supported direct view, not by chaining predicted movement.
        if direct and (sum(edges.side_counts)>sum(base[3].side_counts)+10
                       or stamp-base[0]>520_000_000 and sum(edges.side_counts)>=18):
            self.reference=(stamp,origin.copy(),B.copy(),edges)
        return result

def applied(cue):
    # Temporal transfer on clips 1-3 favours half the observed short-axis
    # innovation. A single side has already been attenuated in solve().
    if cue is None:return np.zeros(2)
    return np.clip(cue.delta*[.34,.50],-.08,.08)

def steer(job,target,long,short,stamp,now):
    """Minor precontact adjustment when independent rim evidence is missing.
    The authority of this function starts and ends with lateral steering.
    """
    cue=getattr(getattr(job,'_shell_track',None),'last_result',None)
    sample=getattr(getattr(job,'tr',None),'world_sample',None)
    if (cue is None or sample is None or sample.stamp!=stamp or cue.stamp!=stamp
        or not 0<=now-stamp<150_000_000 or sample.target.source not in ('marks','rim')
        or getattr(job,'_world_key',None)!=(sample.camera,sample.generation)
        or sample.target.sigma>.48 or getattr(job,'axis_eligible',True)
        or getattr(job,'prepare_tweak',False) or not getattr(job,'cfg',{}).get('use_symmetry',True)):return long,short
    from .alignment import axes
    B=axes(target)
    # Model continuity may choose the other signed branch of a 180°-symmetric
    # port. Convert the scan to the current goal axes, not the displayed branch.
    basis=getattr(job,'_shell_basis',None)
    if (basis is None or abs(B[:,0]@basis[:,0])<.9998 or B[:,2]@basis[:,2]<.9998
        or np.linalg.norm(target.xyz-sample.target.center)>.75):return long,short
    d=applied(cue)*(1. if B[:,0]@basis[:,0]>0 else -1.)
    rails=getattr(job._shell_track,'rails',None)
    if (rails is not None and rails.stamp==stamp and rails.delta is not None
        and job.free_observation() and not getattr(job,'engaged',False)
        and not getattr(job,'contact_sent',False) and not getattr(job,'hold_for_contact',False)):
        # An independent, consistent rail fit may refine the existing lateral
        # innovation, never create a missing axis or change any depth target.
        shift=rails.delta*(1. if B[:,0]@basis[:,0]>0 else -1.)
        for k in range(2):
            if (d[k]*shift[k]>0 and abs(shift[k]-cue.delta[k]*np.sign(B[:,0]@basis[:,0]))<.18
                    and shift[k]*job.axis_geometric[k]>0):
                d[k]=.75*d[k]+.25*shift[k]*(.34 if k==0 else .50)
    current=[long,short]
    evidence=getattr(job,'axis_evidence',None)
    for k,name in enumerate(('long','short')):
        if (not cue.measured[k] or abs(current[k])<.16
            or getattr(getattr(evidence,name,None),'error_mm',None) is not None
            or k==1 and getattr(job,'symmetry_cue',None) is not None):continue
        if current[k]*job.axis_geometric[k]>.0:
            current[k]=float(current[k]-np.clip(d[k],-.055,.055))
    return tuple(current)

def observe(job,shot,sample,target):
    """One profile per exposure. No pose, no useful edge or stale frame is a no-op."""
    from .geometry_usb import camera
    from dataclasses import replace
    tr=job._shell_track
    stamp=sample.stamp
    if stamp<=tr.last:return sample.target
    img=getattr(shot.wrist,'image',None)
    if (not isinstance(img,np.ndarray) or img.shape!=(1080,1920,3) or sample.distance>60.
        or getattr(shot,'contact_occluded',False) or sample.target.source not in ('marks','rim')
        or getattr(shot.face,'measured_marks',0)<2):return sample.target
    B=sample.target.basis
    origin=np.mean(target.points[:4],axis=0)
    C,K=camera(sample.q,img.shape)
    edges=extract(img,C,K,origin,B)
    direct=(getattr(shot.face,'edge',None) is not None or getattr(shot.face,'measured_marks',0)==4)
    cue=tr.update(stamp,origin,B,edges,direct=direct)
    rails=None
    if (direct and edges is not None and tr.reference is not None
        and getattr(shot.wrist,'ns',None)==stamp and not getattr(shot.face,'terminal_only',False)
        and not getattr(shot.face,'recenter_only',False) and not getattr(shot,'occupied',False)
        and not getattr(getattr(shot,'seat',None),'obstructed',False)
        and not getattr(getattr(shot,'seat',None),'entering',False)
        and not getattr(getattr(shot,'seat',None),'hidden',False)
        and getattr(job,'free_observation',lambda: False)()
        and job.cfg.get('use_symmetry',True)):
        rails=measure_rails(edges,getattr(shot.face,'edge',None),_GROUP,C,K,B,stamp,
                            job.cfg.get('dot_width_mm',19.5))
    tr.rails.update(rails,tr.reference[0] if tr.reference is not None else None)
    job._shell_basis=B
    if edges is not None:
        job.tr.body_preview=(sample.camera,sample.generation,stamp,edges)
    if cue is None or not getattr(job,'cfg',{}).get('use_symmetry',True):return sample.target
    translation=B[:,:2]@applied(cue)
    a=float(np.clip(cue.angle*.20,-.001,.001))
    direction=B[:,0]*math.cos(a)+B[:,1]*math.sin(a)
    return replace(sample.target,center=sample.target.center+translation,long=direction)

def paint(image,shot,preview):
    if preview is None:return
    cam,generation,stamp,edges=preview
    if ((cam,generation,stamp)!=(id(shot.cam),getattr(shot.wrist,'generation',0),shot.wrist.ns)
        or not 0<=shot.wrist.age<.23):return
    # Draw only actually sampled segments. Never close a missing side.
    pos=np.rint(edges.pixels).astype(np.int32)
    connect=(_GROUP[1:]==_GROUP[:-1])&(edges.weight[1:]>0)&(edges.weight[:-1]>0)
    links=np.flatnonzero(connect)
    if links.size:
        pairs=np.stack((pos[links],pos[links+1]),axis=1)
        cv.polylines(image,pairs,False,(240,201,72),2,cv.LINE_AA)

