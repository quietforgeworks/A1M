"""A currently visible metal lip and the inferred centre of its end face.

The visible point is a near-edge observation, never a port centre or a
measurement of insertion. No prior frame is propagated by this module.
"""
from __future__ import annotations

from dataclasses import dataclass
import cv2 as cv
import numpy as np

from .geometry_usb import grip_sample
from .plug_axis import local_rotation


@dataclass(frozen=True)
class LipMeasurement:
    center_xy_mm:np.ndarray
    lip_px:np.ndarray
    center_px:np.ndarray
    confidence:float
    stamp_ns:int
    span_px:float
    support:int
    row_scatter_px:float
    source:str='metal_lip'

    def as_dict(self):
        return dict(center_xy_mm=self.center_xy_mm.tolist(),lip_px=self.lip_px.tolist(),
                    center_px=self.center_px.tolist(),confidence=self.confidence,
                    stamp_ns=self.stamp_ns,span_px=self.span_px,support=self.support,
                    row_scatter_px=self.row_scatter_px,source=self.source)


def _centres(lip,shape,cfg):
    """Keep the existing taught near plane as the zero of tool X and Y."""
    import wrist
    try:axis=local_rotation(cfg)[:,2]
    except (ValueError,TypeError):return None
    half=.5*float(cfg['plug_width_mm'])
    z=float(cfg['tip_cross_mm'])
    if not np.isfinite([half,z]).all() or half<=0.:return None
    measured=grip_sample(lip,shape,cfg)
    if measured is None:return None
    k=wrist.K.copy()
    k[:2]*=shape[1]/640.
    A=wrist.A
    # grip_sample has already accounted for a nominal half width. Only
    # adjust for the DIFFERENCE in depth and any verified inclination.
    offset=half*axis
    dz=z+offset[2]-(cfg['entrance_reference']['center_mm'][2]+half)
    if abs(dz)>1.e-9:
        ray=cv.undistortPoints(lip.reshape(1,1,2),k,wrist.D).reshape(2)
        ray=A[:3,:3]@np.r_[ray,1.]
        if abs(ray[2])<.05:return None
        measured+=dz*ray[:2]/ray[2]
    measured-=offset[:2]
    center=np.array([measured[0]-143.3,measured[1],z])
    points=(np.array([center,center+offset])-A[:3,3])@A[:3,:3]
    if points[:,2].min()<=1. or not np.isfinite(points).all():return None
    uv=cv.projectPoints(points,np.zeros(3),np.zeros(3),k,wrist.D)[0].reshape(2,2)
    # Preserve the observed pixel anchor. Only the relative projection is
    # needed, so a hand-eye/reprojection zero is never added a second time.
    return measured,lip+(uv[0]-uv[1])


def _peaks(signal,indices):
    """Subpixel extrema for independent, uniformly spaced profiles."""
    i=np.arange(len(indices))
    a,b,c=signal[i,indices-1],signal[i,indices],signal[i,indices+1]
    return indices+np.clip(.5*(a-c)/np.minimum(a+c-2.*b,-1.e-6),-.5,.5)


def _wall_center(profile,pos,walls):
    """Locate both outside boundaries across multiple contrast levels.

    A bright stripe inside one wall can have the largest derivative. Only a
    boundary connected to the exterior across the entire profile is usable.
    """
    p=round(pos)
    core=float(np.median(profile[p-3:p+4]))
    if min(walls)-core<11.:return None
    levels=core+(walls[:,None]-core)*np.array([.45,.60,.75])
    x=np.arange(19)
    sides=profile[p+np.array([[-1],[1]])*x]
    inside=sides[:,None,:]<levels[:,:,None]
    last=18-np.argmax(inside[:,:,::-1],axis=2)
    if (last>=18).any() or (last<2).any():return None
    a=np.take_along_axis(sides,last,axis=1)
    b=np.take_along_axis(sides,last+1,axis=1)
    crossing=last+(levels-a)/np.maximum(b-a,1.e-6)
    center=p+.5*(crossing[1]-crossing[0])
    if np.ptp(center)>2.5:return None
    return float(np.median(center))


def _split_exit(g,pos,span,left,core,right,seed_row):
    """A single background boundary may continue *past* a free metal end.

    Check both independently signed terminal transitions, then follow the
    same two exterior intensities across a monotone step below the lip.
    A second dark lane, cable, clipped wall or occluding edge is ambiguous.
    """
    if abs(left-right)<65. or not 15.<=span<=24.:return None
    sign=1 if right>left else -1
    low,high=min(left,right),max(left,right)
    j=round(seed_row)
    if not 24<=j<=43:return None
    offset=np.arange(-17,18)
    after=g[j+5:j+11,pos+sign*offset]
    profile=after.mean(0)
    if (abs(profile[:4].mean()-low)>14. or abs(profile[-4:].mean()-high)>14.
        or np.min(np.diff(profile))< -3.):return None
    halves=after>(low+high)*.5
    if np.any(halves[:,:4]) or not np.all(halves[:,-4:]):return None
    split=halves.argmax(1)-17
    if np.ptp(split)>3 or abs(np.median(split))>.35*span:return None
    # Probe just inside each of the metal walls. The dark side must really
    # become darker while the light side becomes brighter on the same row.
    d=int(np.clip(round(.34*span),5,8))
    cols=pos+sign*np.array([-d,-d+1,d-1,d])
    signals=(g[:,cols-1]+g[:,cols]+g[:,cols+1]).T/3.
    signs=np.array([-1.,-1.,1.,1.])
    before=signals[:,j-7:j-3].mean(1)
    beyond=signals[:,j+5:j+9].mean(1)
    if (min(signs*(beyond-before))<12. or
        max(abs(before-core))>max(25.,.19*(high-low))):return None
    dv=np.gradient(signals,axis=1)*signs[:,None]
    idx=18+dv[:,18:46].argmax(axis=1)
    peaks=_peaks(dv,idx)
    if (min(dv[np.arange(4),idx])<2.2 or np.ptp(peaks)>2.6
        or np.max(abs(peaks-seed_row))>2.4):return None
    return float(np.mean(peaks)),float(np.ptp(peaks))


def _mixed_lip(g,slope,shoulder,seed,y0):
    """Two strong metal walls on opposite backgrounds and a clear bright exit."""
    stop=min(23,int(seed[1]-y0)-5)
    if stop<18:return None
    side=g[6:stop]
    left,core,right=[float(np.median(a)) for a in (side[:,3:9],side[:,23:28],side[:,42:48])]
    sign=1. if right>left else -1.
    if min(sign*(core-left),sign*(right-core))<19.:return None
    # Both gradients now face the same way. They must enclose a physically
    # consistent band over consecutive rows, independently of the sleeve.
    dx=sign*np.gradient(side,axis=1)
    li=10+dx[:,10:22].argmax(1);ri=29+dx[:,29:41].argmax(1)
    a=_peaks(dx,li);b=_peaks(dx,ri)
    m=(a+b)/2;w=b-a
    y=np.arange(len(side))
    valid=((dx[y,li]>3.)&(dx[y,ri]>3.)&(w>=13.)&(w<=24.)&(abs(m-25.)<3.))
    if valid.sum()<.82*len(valid):return None
    mid=float(np.median(m[valid]));span=float(np.median(w[valid]))
    good=valid&(abs(m-mid)<1.25)&(abs(w-span)<2.)
    n=int(good.sum())
    if n<max(11,.80*len(side)) or not good[:3].any() or not good[-3:].any():return None
    pos=round(mid)
    probes=np.array([pos-3,pos,pos+3])
    profiles=(g[:,probes-1]+g[:,probes]+g[:,probes+1]).T/3.
    dv=np.gradient(profiles,axis=1)
    end=18+dv[:,18:46].argmax(axis=1)
    peaks=_peaks(dv,end)
    scatter=float(np.ptp(peaks))
    if min(dv[np.arange(3),end])<3. or scatter>2.8:return None
    center=.25*peaks[0]+.5*peaks[1]+.25*peaks[2]
    j=round(center)
    after=profiles[:,j+6:j+11].mean(1)
    before=profiles[:,j-7:j-3].mean(1)
    width=int(np.ceil(span*.56))
    exit_band=g[j+6:j+11,pos-width:pos+width+1].mean(0)
    if (min(after-before)<17. or np.ptp(after)>12. or min(exit_band)<core+14.
        or min(exit_band)<.84*max(left,right) or np.ptp(exit_band)>24.):
        split=_split_exit(g,pos,span,left,core,right,seed[1]-y0+.48)
        if split is None:return None
        center,scatter=split
    v=y0+center-.48
    u=shoulder[0]+slope*(v-shoulder[1])+mid-25.
    if not 23.<v-shoulder[1]<44. or abs(v-seed[1])>3. or abs(u-seed[0])>2.6:return None
    return np.array([u,v],float),span,n,scatter


def _reflected_end(g,slope,shoulder,seed,y0,pos,span,n,stop,walls):
    """A specular stripe is useful only inside two measured dark lanes.

    In free air, the four lane profiles must all end on the same row and
    the *entire* exit band must recover the local background, including the
    centre stripe. A slot, wire or continued highlight fails this check.
    """
    if n<max(11,.8*(stop-6)) or not 14.<span<25. or abs(pos-25.)>2.5:return None
    p=round(pos)
    section=g[6:stop]
    profile=np.median(section,axis=0)
    w=int(np.clip(round(span*.30),4,7))
    probes=np.array([p-w-1,p-w+1,p+w-1,p+w+1])
    levels=profile[probes]
    if (min(walls)-max(levels)<24. or profile[p]-max(levels)<25.
        or abs(walls[0]-walls[1])>25.):return None
    lanes=section[:,probes]
    if np.sum((min(walls)-lanes.max(1)>14.)&(section[:,p]-lanes.max(1)>16.))<.60*len(section):
        return None
    signals=(g[:,probes-1]+g[:,probes]+g[:,probes+1]).T/3.
    dv=np.gradient(signals,axis=1)
    idx=18+dv[:,18:46].argmax(axis=1)
    peaks=_peaks(dv,idx)
    scatter=float(np.ptp(peaks))
    if scatter>2.6 or min(dv[np.arange(4),idx])<3.2:return None
    end=float(np.mean(peaks));j=round(end)
    v=y0+end-.48
    u=shoulder[0]+slope*(v-shoulder[1])+pos-25.
    if not 24.<v-shoulder[1]<44. or abs(v-seed[1])>3.2 or abs(u-seed[0])>2.6:return None
    pad=int(np.ceil(span*.6))
    after=g[j+5:j+11,p-pad:p+pad+1].mean(0)
    if (np.ptp(after)>20. or abs(after.mean()-np.mean(walls))>18.
        or min(after)-max(signals[:,j-7:j-3].mean(axis=1))<19.):return None
    return np.array([u,v],float),span,n,scatter,'metal_lip_reflected'


def _edge(image,shoulder,top,seed,weak,allow_mixed=False,short=False,adjacent=0):
    # Unroll the sleeve axis. Use signed wall gradients and require their
    # joint support up to the end, independent of the sleeve's drawn polygon.
    slope=(shoulder[0]-top[0])/(shoulder[1]-top[1])
    y0=round(float(shoulder[1]))
    yy=np.arange(58,dtype=np.float32)+y0
    xx=np.float32(shoulder[0])+(yy-np.float32(shoulder[1]))*np.float32(slope)
    uu=xx[:,None]+np.arange(-25,26,dtype=np.float32)
    if uu.min()<2 or uu.max()>image.shape[1]-3 or y0<2 or yy[-1]>image.shape[0]-3:return None
    crop=cv.remap(image,uu,np.broadcast_to(yy[:,None],uu.shape),cv.INTER_LINEAR)
    g=cv.GaussianBlur(cv.cvtColor(crop,cv.COLOR_BGR2GRAY),(5,5),.9).astype(np.float32)
    stop=min(24,int(seed[1]-y0)-5)
    if stop<16 and not (short and stop>=15):return None
    dx=np.gradient(g[6:stop],axis=1)
    li=10+(-dx[:,10:22]).argmax(1);ri=29+dx[:,29:41].argmax(1)
    i=np.arange(len(dx))
    left=_peaks(-dx,li)
    right=_peaks(dx,ri)
    width=right-left
    mid=.5*(right+left)
    ok=((width>=10.)&(width<=26.)&(abs(mid-25.)<4.5)&
        (-dx[i,li]>1.55)&(dx[i,ri]>1.55))
    if ok.sum()<max(7,.65*len(ok)):
        # In free air the two backgrounds can straddle the metal level.
        # Do not relax the ordinary wall, confidence or immersion tests.
        if allow_mixed:
            mixed=_mixed_lip(g,slope,shoulder,seed,y0)
            if mixed is not None:return (*mixed,'metal_lip_mixed')
        return None
    pos=float(np.median(mid[ok]));span=float(np.median(width[ok]))
    good=ok&(abs(mid-pos)<1.45)&(abs(width-span)<3.)
    n=int(good.sum())
    if n<max(7,.6*len(good)) or not good[:4].any() or not good[-4:].any():return None
    pos=float(np.median(mid[good]))
    span=float(np.median(width[good]))
    # Confirm a dark metal body against BOTH flanks. This rejects one-sided
    # port walls that happen to terminate close to the predicted tip row.
    p=round(pos)
    s=g[6:stop][good]
    metal=float(np.median(s[:,p-2:p+3]))
    walls=np.median(np.stack((s[:,3:9],s[:,-9:-3])),axis=(1,2))
    if allow_mixed and g[6:stop,p].mean()>min(walls)-12.:
        reflected=_reflected_end(g,slope,shoulder,seed,y0,pos,span,n,stop,walls)
        if reflected is not None:return reflected
    if min(walls)-metal<11.:return None
    flank=_wall_center(s.mean(0),pos,walls)
    if flank is not None:
        if abs(flank-pos)>2.8:return None
        pos=flank
        p=round(pos)
    if weak and (flank is None or min(walls)-metal<16. or n<11):return None
    # Measure three separate terminal transitions. A centreline glare,
    # bright tongue, short seam, or continued dark slot cannot close the lip.
    d=int(np.clip(round(.23*span),3,5))
    probes=np.array([p-d,p,p+d])
    profiles=(g[:,probes-1]+g[:,probes]+g[:,probes+1]).T/3.
    dv=np.gradient(profiles,axis=1)
    where=18+dv[:,18:46].argmax(axis=1)
    peaks=_peaks(dv,where)
    if dv[np.arange(3),where].min()<1.7 or np.ptp(peaks)>3.6:return None
    end=float(.25*peaks[0]+.5*peaks[1]+.25*peaks[2])
    # Preserve the existing grip_pose._lip subpixel row convention.
    # Keep the taught entrance reference independent of this fit.
    v=end+y0-.48
    u=shoulder[0]+slope*(v-shoulder[1])+pos-25.
    if short:
        if (not 20.<v-shoulder[1]<25. or abs(v-seed[1])>1.5 or abs(u-seed[0])>1.8
            or np.ptp(peaks)>1.8 or n<9 or flank is None or min(walls)-metal<20.):return None
    elif not 22.<v-shoulder[1]<45. or abs(v-seed[1])>4.5 or abs(u-seed[0])>4.:return None
    j=round(end)
    before=profiles[:,j-7:j-3].mean(1)
    after=profiles[:,j+5:j+10].mean(1)
    if min(after-before)<(16. if weak else 10.) or min(after)<.74*min(walls):return None
    footprint=int(np.ceil(span*.58))
    continuation=g[j+5:j+10,p-footprint:p+footprint+1].mean(0)
    if continuation.min()<.69*min(walls):
        # At acquisition an offset port may cover one outside corner.
        # It may not substitute for a transverse end: all three interior
        # transitions, both longitudinal walls and the clear half must agree.
        if (not adjacent or short or weak or n<12 or not 27.<v-shoulder[1]<41.
                or np.ptp(peaks)>1.6 or min(after-before)<23.
                or abs(v-seed[1])>1.6 or abs(u-seed[0])>1.9
                or np.min(walls)-metal<26.):return None
        a=continuation if adjacent<0 else continuation[::-1]
        if (np.min(a[len(a)//2-1:])<.83*min(walls) or np.ptp(a[len(a)//2:])>12.
            or np.max(a[:2])>.68*min(walls) or np.min(np.diff(a[:len(a)//2]))< -3.):return None
        return np.array([u,v],float),span,n,float(np.ptp(peaks)),'metal_lip_adjacent'
    if short and (min(after-before)<20. or np.ptp(continuation)>18.
                  or abs(continuation.mean()-np.mean(walls))>18.):return None
    return np.array([u,v],float),span,n,float(np.ptp(peaks)),('metal_lip_short' if short else 'metal_lip')


@dataclass(frozen=True)
class CompactReview:
    """Visible contours only. No absolute range, TCP position or motion goal."""
    stamp_ns:int
    lip_px:tuple[float,float]
    shoulder_px:tuple[float,float]
    top_px:tuple[float,float]
    angle_deg:float
    metal_span_px:float
    support:int
    confidence:float
    origin_mm:tuple[float,float,float]
    hand_ray:tuple[float,float,float]


def review_compact(shot):
    """Check one compact tip in free space, without the long-sleeve Z prior."""
    h=getattr(shot,'held',None)
    s=getattr(shot,'sleeve',None)
    w=getattr(shot,'wrist',None)
    im=getattr(w,'image',None)
    if (not getattr(h,'compact',False) or not getattr(s,'shoulder_observed',False)
        or getattr(s,'bright_transition',False) or getattr(shot,'seat',None) is not None
        or getattr(shot,'face',None) is not None or getattr(shot,'occupied',False)
        or getattr(shot,'contact_occluded',False) or getattr(w,'ns',0)<=0
        or not 0<=getattr(w,'age',1.)<.23 or not isinstance(im,np.ndarray)
        or im.shape!=(1080,1920,3) or im.dtype!=np.uint8
        or not getattr(s,'jaw_confidence',0.)>=.62
        or not min(h.confidence,s.confidence)>=.65
        or not 65.<s.shoulder[1]-s.top[1]<91.5
        or not 20.<h.lip[1]-s.shoulder[1]<31.):return None
    # The independent profile verifier must find the actual transverse end.
    # It has no partial-port or mixed-background allowances here.
    observed=_edge(im,s.shoulder,s.top,h.lip,False,False,h.foreshortened)
    if observed is None:return None
    uv,span,support,scatter,_=observed
    if (support<8 or scatter>2.5 or np.linalg.norm(uv-h.lip)>2.6
        or not np.isfinite([*uv,span,scatter,s.tilt_deg]).all()):return None
    import wrist
    K=wrist.K.copy();K[:2]*=3.
    xy=cv.undistortPoints(uv.reshape(1,1,2),K,wrist.D).reshape(2)
    ray=wrist.A[:3,:3]@np.r_[xy,1.]
    ray/=np.linalg.norm(ray)
    if not np.isfinite(ray).all():return None
    score=float(min(h.confidence,s.confidence)*(1.-.06*scatter))
    return CompactReview(int(w.ns),tuple(map(float,uv)),tuple(map(float,s.shoulder)),
                         tuple(map(float,s.top)),float(s.tilt_deg),float(span),int(support),score,
                         tuple(map(float,wrist.A[:3,3])),tuple(map(float,ray)))


def measure_lip(shot,cfg,*,acquiring=False):
    """Return a new near-edge measurement only when the metal end is visible."""
    wrist=getattr(shot,'wrist',None)
    image=getattr(wrist,'image',None)
    held=getattr(shot,'held',None)
    sleeve=getattr(shot,'sleeve',None)
    seat=getattr(shot,'seat',None)
    if acquiring and getattr(shot,'compact_review',None) is not None:
        try:shot.compact_review=None
        except (AttributeError,TypeError):pass
    if (not isinstance(image,np.ndarray) or image.shape!=(1080,1920,3) or
        image.dtype!=np.uint8 or held is None or sleeve is None):return None
    stamp=int(getattr(wrist,'ns',0))
    if getattr(held,'compact',False):
        # A visible tip on a different physical sleeve cannot inherit 3.08 mm
        # or either of the two existing hand registrations. Publish only the
        # measurement on this snapshot for free-grip review and rendering.
        if acquiring:
            review=review_compact(shot)
            try:shot.compact_review=review
            except (AttributeError,TypeError):pass
        return None
    if not 0.<=getattr(wrist,'age',0.)<.38:return None
    # The sleeve supplies a search direction. If its shoulder is uncertain,
    # only stronger direct metal evidence in free space can qualify.
    weak=(not getattr(sleeve,'shoulder_observed',False) or
          getattr(sleeve,'bright_transition',False) or getattr(sleeve,'confidence',0.)<.58)
    if seat is not None:
        if (weak or getattr(seat,'stamp',stamp)!=stamp or getattr(seat,'hidden',False) or
            getattr(seat,'flush',False) or getattr(seat,'obstructed',False) or
            getattr(seat,'seated',False)):return None
        # Too close to the rim for the transverse step to identify which
        # surface is ending. A shortening segment is not a shorter plug.
        sep=float(getattr(seat,'separation',np.nan))
        if not np.isfinite(sep) or sep<=.77:return None
    hq=float(getattr(held,'confidence',0.))
    sq=float(getattr(sleeve,'confidence',0.))
    if not np.isfinite([hq,sq]).all() or hq<.58 or sq<.5:return None
    quality=min(hq,sq,.76 if weak else 1.)
    seed=np.asarray(getattr(held,'lip',None),float)
    shoulder=np.asarray(getattr(sleeve,'shoulder',None),float)
    top=np.asarray(getattr(sleeve,'top',None),float)
    if (any(p.shape!=(2,) or not np.isfinite(p).all() for p in (seed,shoulder,top)) or
        not 80.<shoulder[1]-top[1]<153. or abs(shoulder[0]-top[0])>53. or
        not 20.<seed[1]-shoulder[1]<47.):return None
    # The split-background branch is only for establishing a free grip.
    # A port, near pair, contact, extraction or uncertain shoulder vetoes it.
    allow_mixed=(seat is None and getattr(shot,'face',None) is None
                 and not getattr(shot,'occupied',False) and not weak and
                 quality>=.74 and getattr(sleeve,'wall_rms_px',np.inf)<.6)
    short=bool(getattr(held,'foreshortened',False))
    # A shortened metal projection has no authority in a socket view.
    if short and not allow_mixed:return None
    adjacent=0
    if (acquiring and not weak and not short and quality>=.78 and seat is not None
        and getattr(seat,'source','')=='marks' and not seat.entering and seat.separation>.84
        and .07<abs(seat.side)<.20 and not getattr(shot,'occupied',False)):
        f=getattr(shot,'face',None)
        if (f is not None and getattr(f,'measured_marks',0)>=2 and f.edge is not None
                and not getattr(f,'recenter_only',False)):
            side=float(f.center[0]-seed[0])
            if 8.<abs(side)<34. and side*seat.side>0:adjacent=np.sign(side)
    edge=_edge(image,shoulder,top,seed,weak,allow_mixed and not short,short,adjacent)
    if edge is None:return None
    lip,span,n,scatter,source=edge
    length=getattr(seat,'visible_metal_px',None)
    if length is not None and (not np.isfinite(length) or abs(length-(lip[1]-shoulder[1]))>4.5):return None
    centers=_centres(lip,image.shape,cfg)
    if centers is None:return None
    xy,pixel=centers
    confidence=float(np.clip(quality*min(1.,n/10.)*(1.-.06*scatter),0.,1.))
    return LipMeasurement(xy,lip,pixel,confidence,stamp,span,n,scatter,source)
