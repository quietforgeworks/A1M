"""Single-pass, in-hand USB-C sleeve and exposed-lip measurement.

The sign of tilt_deg is local tool +X towards +Y, relative to the sleeve in
the teaching view. It is only the observable in-plane component. The camera
cannot distinguish a depth change from all in-grip rotations on one view.
"""
from __future__ import annotations

from dataclasses import dataclass,replace
from functools import lru_cache
import numpy as np
import cv2 as cv


@dataclass(frozen=True)
class SleeveObservation:
    """The two ends of the visible sleeve, independent of exposed metal.

    If the sleeve shoulder has no measured edge, shoulder_observed is False;
    its estimated location is then a search prior only.
    """
    top: np.ndarray
    shoulder: np.ndarray
    width_px: float
    image_tilt_deg: float
    tilt_deg: float
    wall_rms_px: float
    support: int
    confidence: float
    shoulder_observed: bool
    bright_transition: bool=False
    # Measured mechanical finger corners in the original wrist frame.
    # Missing either finger does not create a synthetic reference.
    jaw_center_px: np.ndarray | None=None
    jaw_left_px: np.ndarray | None=None
    jaw_right_px: np.ndarray | None=None
    jaw_confidence: float=0.


@dataclass(frozen=True)
class GripObservation:
    outline: np.ndarray
    lip: np.ndarray
    shoulder: np.ndarray
    top: np.ndarray
    tilt_deg: float
    image_tilt_deg: float
    confidence: float
    width_px: float
    wall_rms_px: float
    support: int
    foreshortened: bool=False

    def __iter__(self):
        yield self.outline
        yield self.lip

    def __len__(self):
        return 2

    def __getitem__(self, index):
        return (self.outline, self.lip)[index]


@lru_cache(maxsize=1)
def _calibration():
    # Camera-to-hand and distortion are the workbench's own immutable fit.
    import wrist
    k=wrist.K.copy()
    k[:2]*=3.
    a=wrist.A
    plane=3.08+8.25/2.
    p=np.array([[7.46-25.,.29,plane],[7.46-7.2,.29,plane],[7.46,.29,plane]])
    local=(p-a[:3,3])@a[:3,:3]
    native=cv.projectPoints(local,np.zeros(3),np.zeros(3),k,wrist.D)[0].reshape(-1,2)
    slope=np.diff(native[:2,0])[0]/np.diff(native[:2,1])[0]
    # Median sleeve direction on the teaching view, not an external
    # metrology measurement of zero alignment.
    return k,wrist.D,a,plane,slope-.014,native[-1]-[928.,506.]


def _tilt(top, shoulder, lip):
    k,d,a,plane,shear,offset=_calibration()
    uv=np.array([top,shoulder],float)
    uv[:,0]+=shear*(uv[:,1]-lip[1])
    rays=cv.undistortPoints((uv+offset).reshape(-1,1,2),k,d).reshape(-1,2)
    rays=np.column_stack([rays,np.ones(2)])@a[:3,:3].T
    if np.min(abs(rays[:,2]))<.05:return None
    xyz=a[:3,3]+rays*((plane-a[2,3])/rays[:,2:])
    p=xyz[1]-xyz[0]
    if p[0]<5.:return None
    return float(np.degrees(np.arctan2(p[1],p[0])))


def _subpixel(values, indices):
    """Parabolic gradient peak, constrained to the supporting pixel."""
    left,center,right=values[...,indices-1],values[...,indices],values[...,indices+1]
    return np.clip(.5*(left-right)/np.minimum(left-2*center+right,-1e-5),-.5,.5)


def _walls(g,*,extended=False,dense=False):
    # Both opposite-polarity sleeve walls must be visible against the fingers.
    rows=(np.arange(121,227) if dense else
          np.arange(125,230,3) if extended else np.arange(53,200,3))
    lut=g[rows]
    dx=.5*(lut[:,2:]-lut[:,:-2])
    r,l=np.where((dx[:,1:-1]>=2.4)&(dx[:,1:-1]>dx[:,:-2])&
                 (dx[:,1:-1]>=dx[:,2:]))
    l+=2
    keep=(l>=24)&(l<=196)
    r,l=r[keep],l[keep]
    if len(r)<9:return None
    candidates=l[:,None]+np.arange(26,52)
    right=l+26+np.argmax(-dx[r[:,None],candidates-1],axis=1)
    strength=np.minimum(dx[r,l-1],-dx[r,right-1])
    center=(l+right)//2
    clear=lut[r,center]-np.maximum(lut[r,l-8],lut[r,right+8])
    score=np.minimum(strength,24.)+np.clip(clear*.07,0,12.)
    ok=(clear>18)&(strength>=2.4)
    if np.count_nonzero(ok)<9:return None
    order=np.argsort(-score[ok])
    rr,le,ri=[x[ok][order] for x in (r,l,right)]
    _,index=np.unique(rr,return_index=True)
    if len(index)<9:return None
    rr,le,ri=rr[index],le[index],ri[index]
    def peak(col):
        u=col-1
        a,b,c=dx[rr,u-1],dx[rr,u],dx[rr,u+1]
        return col+np.clip(.5*(a-c)/np.where(abs(a-2*b+c)>.01,a-2*b+c,1.e4),-.5,.5)
    left=peak(le);right=peak(ri)
    y=rows[rr].astype(float)
    x=.5*(left+right)
    widths=right-left
    # A finger or reflection truncating one wall biases even a robust
    # straight fit. Use the upper continuous segment to seed taper and
    # centre, then recover the remaining consistent samples on both sides.
    splits=np.flatnonzero((abs(np.diff(widths)-.04*np.diff(y))>1.9) |
                          (np.diff(y)>16) | (abs(np.diff(x))>.38*np.diff(y)+1.3))+1
    runs=np.split(np.arange(len(y)),splits)
    count,span=(19,18.) if dense else (9,24.)
    clean=next((i for i in runs if len(i)>=count and np.ptp(y[i])>=span),None)
    if clean is None:clean=np.arange(len(y))
    dy=y[clean][None,:]-y[clean][:,None]
    distant=dy>=16.
    if np.count_nonzero(distant)<3:return None
    def incline(values):
        v=values[clean]
        return float(np.median((v[None,:]-v[:,None])[distant]/dy[distant]))
    slope=incline(x)
    start=float(np.median(x[clean]-slope*y[clean]))
    taper=float(np.clip(incline(widths),-.015,.075))
    offset=float(np.median(widths[clean]-taper*y[clean]))
    active=(abs(x-slope*y-start)<1.6)&(abs(widths-taper*y-offset)<1.9)
    if active.sum()<count or np.ptp(y[active])<span:return None
    width=float(np.median(widths[active]))
    yc=y[active].mean()
    xc=x[active].mean()
    slope=float((x[active]-xc)@(y[active]-yc)/np.sum((y[active]-yc)**2))
    start=float(xc-slope*yc)
    rms=float(np.sqrt(np.mean((x[active]-slope*y[active]-start)**2)))
    if abs(slope)>.47 or not 27.<width<49.5 or rms>1.55:return None
    if abs(slope)>.37 and (rms>.6 or np.ptp(y[active])<32.):return None
    if dense and (rms>.45 or abs(slope)>.37 or np.max(np.diff(y[active]))>4):return None
    return slope,start,width,rms,int(active.sum()),float(y[active].min())


def _lower_axis(g,m,b,w,first):
    """Extend a short wall fit over the *opposite* background polarity.

    A shallow hold can leave barely 20 pixels of white sleeve between
    black fingers. On a brighter background the same edges reverse below
    the pads. Use two measured walls well above the shoulder, anchored to
    the first visible section. Never use the metal end or the aperture.
    """
    y=np.arange(round(first)+17,round(first)+78,2)
    center=m*y+b
    if min(center)<40. or max(center)>g.shape[1]-41:return m,b
    col=np.rint(center).astype(int)[:,None]+np.arange(-39,40)
    data=g[y[:,None],col]
    dx=.5*(data[:,2:]-data[:,:-2])
    i=np.arange(len(y))
    l=10+np.argmax(-dx[:,9:27],axis=1)
    r=51+np.argmax(dx[:,50:68],axis=1)
    valid=(np.minimum(-dx[i,l-1],dx[i,r-1])>3.)&(abs((r-l)-w)<8.)
    valid&=(np.minimum(data[i,l-7]-data[i,l+7],data[i,r+7]-data[i,r-7])>22.)
    if valid.sum()<13 or np.ptp(y[valid])<32.:return m,b
    def peak(a):
        left,mid,right=dx[i,a-2],dx[i,a-1],dx[i,a]
        den=left+right-2*mid
        return col[i,a]+np.clip(.5*(left-right)/np.where(abs(den)>.01,den,1.e4),-.5,.5)
    mid=.5*(peak(l)+peak(r))
    length=y-first-6.
    delta=mid-center
    rate=float(np.median(delta[valid]/length[valid]))
    support=valid&(abs(delta-rate*length)<.85)
    if (support.sum()<13 or np.ptp(y[support])<32. or
        np.ptp((r-l)[support])>6.):return m,b
    dist=length[support]
    rate=float(dist@delta[support]/(dist@dist))
    # On a ~35 px run a sub-pixel discrepancy is ambiguous with the
    # rounded edge. Keep the pad-side datum unless extrapolation matters.
    # Two well-supported but incompatible axes must not silently revert
    # to a short extrapolation through the edge of a specular stripe.
    if abs(m+rate)>.47 or abs(rate)>.080:return None
    if abs(rate)<=.020:return m,b
    return m+rate,b-rate*(first+6.)


# Sample both fixed outer bevels without using the cable as a landmark.
_JX=np.arange(22,127,2)
_JCOL=np.stack([_JX,279-_JX])
_JX_FINE=np.arange(10,130)
_JCOL_FINE=np.stack([_JX_FINE,279-_JX_FINE])


def _possible_pads(g):
    # Necessary condition from _finger_corners for BOTH coarse and fine grids.
    # z = integer y +/- 0.5 in [157,224), so only y=157..224 can count.
    # The wider dense grid must have at least 9 supported columns per side.
    # Never use this rejection test for the single-side pickup measurement.
    for x in (65, 150):
        strip = g[:, x:x+65]
        dark = strip[151:219]
        support = ((dark < 59.) & (strip[163:231] - dark > 16.) &
                   (strip[158:226] - strip[156:224] > 4.) &
                   (strip[135:203] < 80.) & (strip[142:210] < 80.) &
                   (strip[130:198] < 80.))
        if np.count_nonzero(support.any(axis=0)) < 9:
            return False
    return True


def _jaw_edges(g):
    if not _possible_pads(g):return None
    coarse=_finger_corners(g,_JX,_JCOL,False)
    if coarse is not None and coarse[-1]>=.70:return coarse
    # A charger fiducial touching a bevel can hide every second sample.
    # Require direct subpixel support from both pads and both bevels again.
    # No guessed corner from the sleeve or the opposite finger is allowed.
    fine=_finger_corners(g,_JX_FINE,_JCOL_FINE,True)
    if fine is None:return coarse
    if (coarse is not None
        and (fine[-1]<=coarse[-1] or
            max(np.linalg.norm(fine[i]-coarse[i]) for i in (1,2))>1.85)):
        return coarse
    return fine


@lru_cache(maxsize=1)
def _pad_kernel():
    import ctypes as ct
    from pathlib import Path
    from numpy.ctypeslib import ndpointer
    try:
        kernel=ct.CDLL(str(Path(__file__).with_name("pad_columns.dylib"))).pad_columns
    except (OSError, AttributeError):
        return None
    kernel.argtypes=[ndpointer(np.float32,ndim=2,flags=("C_CONTIGUOUS","ALIGNED")),
        ct.c_int,ct.c_int,ct.c_int,ct.c_int,
        ndpointer(np.int64,ndim=2,flags="C_CONTIGUOUS"),
        ndpointer(np.uint8,ndim=2,flags="C_CONTIGUOUS"),
        ndpointer(np.float64,ndim=2,flags="C_CONTIGUOUS")]
    kernel.restype=ct.c_int
    return kernel


def _column_evidence(g,xcols,columns,fine):
    # Only original grids and float32 camera crops qualify. No frame cache.
    if (g.dtype==np.float32 and g.ndim==2 and g.shape[1]==280 and g.shape[0]>=244
        and g.flags.c_contiguous and g.flags.aligned
        and columns is (_JCOL_FINE if fine else _JCOL)
        and xcols is (_JX_FINE if fine else _JX)):
        kernel=_pad_kernel()
        if kernel is not None:
            shape=(2,len(xcols))
            y=np.empty(shape,np.int64)
            valid=np.empty(shape,np.uint8)
            peak=np.empty(shape,np.float64)
            if kernel(g,*g.shape,int(fine),len(xcols),y,valid,peak):
                return y,valid.view(np.bool_),peak
    return _reference_columns(g,xcols,columns,fine)


def _reference_columns(g,xcols,columns,fine):
    image=g[:244,columns]
    d=image[65:239]-image[63:237]
    before=image[58:232]
    contrast=image[70:244]-before
    # A brighter background edge below a finger cannot replace its dark
    # silhouette. Inspect both sides of each gradient before ranking it.
    candidates=(d>4.)&(before<59.)&(contrast>16.)
    # When a cable crosses the bevel, take the first supported transition
    # out of the dark finger. A second bright edge can be the cable itself.
    prior=np.maximum.reduce((image[42:216],image[49:223],image[37:211]))
    candidates&=prior<80.
    strength=np.where(candidates,d-.033*before,0.)
    if fine:
        # The highest gradient can be the outer rim *below* a dark finger.
        # Select its first genuine local peak, retaining the same absolute
        # dark, contrast and gradient tests as the coarse pass.
        local=np.zeros_like(candidates)
        local[1:-1]=(d[1:-1]>=d[:-2])&(d[1:-1]>d[2:])
        candidates&=local&(strength>.15*strength.max(axis=0))
        index=np.argmax(candidates,axis=0)
    else:
        index=np.argmax(strength,axis=0)
    which=np.arange(len(xcols))
    sides=np.array([[0],[1]])
    y=index+64
    valid=candidates[index,sides,which]
    # Derivative peak, clipped to the support pixel.
    i=np.clip(index,1,len(d)-2)
    a,b,c=d[i-1,sides,which],d[i,sides,which],d[i+1,sides,which]
    peak=y+np.clip(.5*(a-c)/np.minimum(a+c-2*b,-1.e-6),-.5,.5)
    return y,valid,peak


def _finger_corners(g,xcols,columns,fine,*,perspective=False,only_side=None):
    y,valid,peak=_column_evidence(g,xcols,columns,fine)
    # Each corner is the intersection of an independently fitted bevel
    # and its end flat. Neither fit uses sleeve position or brightness.
    corners=[]
    for side in (0,1) if only_side is None else (only_side,):
        z=peak[side];ok=valid[side]
        near=ok&(xcols>=65)&(z>=157)&(z<224)
        if near.sum()<(17 if fine else 9):return None
        hist=np.bincount(y[side,near],minlength=240)
        level=int(np.argmax(np.convolve(hist,[1,1,1,1,1],mode='same')))
        flat=near&(abs(z-level)<=2.9)
        if flat.sum()<(13 if fine else 7):return None
        rough=float(np.median(xcols[flat]))-13.
        oblique=ok&(xcols<rough-5.)&(xcols>rough-(70. if fine else 55.))
        if oblique.sum()<11:return None
        # Tilted pads show unequal projected bevel slopes. Fit both
        # independently on dense pixels, keeping all support/flat tests.
        prior_slope=1.10
        residual=(z-prior_slope*xcols)[oblique]
        # The real bevel forms a continuous line. Prefer its intercept
        # mode to a median between the bevel and a cable crossing.
        bins=np.bincount(np.clip(np.rint(residual).astype(int)+100,0,399),minlength=400)
        intercept=np.argmax(np.convolve(bins,[1,2,3,2,1],mode="same"))-100
        oblique&=abs(z-prior_slope*xcols-intercept)<(2.45 if perspective and side==0 else 2.1 if fine else 2.8)
        if oblique.sum()<(23 if fine else 11):return None
        x=xcols[oblique];u=z[oblique]
        if fine and (np.ptp(x)<27 or np.max(x)<rough-25):return None
        xx=x-x.mean()
        slope=float(xx@u/(xx@xx))
        if perspective and side==0:
            if not .92<slope<1.08 or np.ptp(x)<27:return None
        elif not .98<slope<1.22:return None
        # Shading can shift the broad bevel peak slightly. Project only
        # along its measured run, with the same slope prior used above.
        slope=1.10+(.36 if perspective and side==0 else .20)*(slope-1.10)
        bias=float(np.median(u-slope*x))
        rms=float(np.sqrt(np.mean((u-x*slope-bias)**2)))
        if rms>1.25:return None
        corner=(level-bias)/slope
        usable=ok&(xcols>=corner+3)&(xcols<=corner+24)&(abs(z-level)<(2.3 if fine else 3.))
        if usable.sum()<(11 if fine else 6):return None
        if fine and np.ptp(xcols[usable])<11:return None
        # The horizontal finger pad itself has a small rounded edge. Define
        # its datum on the middle of the flat, away from both rounded ends.
        height=float(np.median(z[usable]))
        p=(height-bias)/slope
        if not 55.<p<113. or np.ptp(z[usable])>4.2:return None
        corners.append([p if side==0 else 279.-p,height,rms,oblique.sum(),usable.sum()])
    if only_side is not None:
        corner=np.asarray(corners[0])
        stride=2 if fine else 1
        quality=min(1.,corner[3]/(17.*stride),corner[4]/(9.*stride))*(1.-.19*corner[2])
        return corner[:2]+[792.,250.],float(quality)
    a,b=np.array(corners)
    if not (88.<b[0]-a[0]<119.) or abs(b[1]-a[1])>6.:return None
    left=a[:2]+[792.,250.];right=b[:2]+[792.,250.]
    stride=2 if fine else 1
    quality=min(1.,min(a[3],b[3])/(17.*stride),min(a[4],b[4])/(9.*stride))*(1.-.19*max(a[2],b[2]))
    return (left+right)*.5,left,right,float(quality)


def _top_candidates(ids,inside,grad,slope,first,min_rise,min_contrast):
    contrast=inside[ids+12]-inside[ids-7]
    rise=np.minimum(grad[ids],slope[ids])
    peaks=(grad[ids]>=grad[ids-1])&(grad[ids]>=grad[ids+1])
    strength=rise+.045*contrast-.034*abs(ids-first+1)
    return ids[peaks & (rise>min_rise) & (contrast>min_contrast)],rise,strength


def _sleeve_top(inside,grad,slope,first,support,rms):
    """Measure the top on this exposure using the first paired sidewalls."""
    ids=np.arange(max(35,int(first)-33),min(200 if first>=141 else 173,int(first)+39))
    if len(ids)<4:return None
    best,rise,strength=_top_candidates(ids,inside,grad,slope,first,2.6,20.)
    if not len(best):
        if ids[-1]<156:
            # A cable can produce a short pair of walls above the sleeve.
            ids=np.arange(int(ids[-1])+1,165)
        elif first>=141 and support>=14 and rms<.50:
            # A bevel may hide the first few sidewall samples while leaving
            # the top visible. Search the nine preceding rows only on a miss.
            ids=np.arange(int(first)-42,int(first)-33)
        else:return None
        best,rise,strength=_top_candidates(ids,inside,grad,slope,first,3.1,24.)
        if not len(best):return None
    top=int(best[np.argmax(strength[best-ids[0]])])
    nearby=best[(best>top+4)&(best<=top+19)]
    if len(nearby):
        # The steady far side distinguishes a broad top from a wire glint.
        later=nearby[np.argmax(strength[nearby-ids[0]])]
        if (rise[later-ids[0]]>max(3.,.40*rise[top-ids[0]])
                and inside[later+8]-inside[top+5]>17.):
            top=int(later)
    if grad[top]<2.6 or inside[top+7]-inside[top-8]<20:return None
    return top


def _scan(im):
    """One measured cross-section, shared between sleeve and exposed-lip fits."""
    if im is None or im.ndim!=3 or im.shape[:2]!=(1080,1920):return None
    x0,y0=792,250
    tile=im[y0:590,x0:1072]
    g=cv.cvtColor(tile,cv.COLOR_BGR2GRAY).astype(np.float32)
    g=cv.GaussianBlur(g,(7,7),1.25)
    fit=_walls(g)
    if fit is None or fit[-1]>=145:
        extended=_walls(g,extended=True)
        if extended is not None and extended[-1]>=141:
            fit=extended
    # When the upper boundary is just above the pad, resolve a short
    # continuous wall pair at full sampling. A line alone never qualifies.
    dense=fit is None
    if dense:fit=_walls(g,dense=True)
    if fit is None:return None
    m,b,w,rms,n,first=fit
    if first>=126. and (dense or n<16):
        axis=_lower_axis(g,m,b,w,first)
        if axis is None:return None
        m,b=axis
    yy=np.arange(len(g),dtype=np.float32)
    center=m*yy+b
    if center[50:301].min()<27 or center[50:301].max()>g.shape[1]-28:return None
    strip=cv.remap(g,center[:,None]+np.arange(-30,31,dtype=np.float32),
                   np.broadcast_to(yy[:,None],(len(yy),61)),cv.INTER_LINEAR)
    def smooth(a):
        return cv.GaussianBlur(a[:,None],(1,7),1.25).ravel()
    inside=smooth(strip[:,19:42].mean(1))
    mid=smooth(strip[:,24:37].mean(1))
    grad=np.gradient(inside)
    slope=np.gradient(smooth(strip[:,23:38].mean(1)))
    top=_sleeve_top(inside,grad,slope,first,n,rms)
    if top is None:return None
    upper=top+float(_subpixel(grad,top))
    expected=(472-y0)+.74*(upper-(359-y0))
    ii=np.arange(round(expected)-13,round(expected)+14)
    obs=np.gradient(mid)
    shoulder=int(ii[np.argmax(-obs[ii]-.16*abs(ii-expected))])
    # In front of a dark socket there can be two falling edges a few
    # pixels apart. The first ends the sleeve, the second can be the
    # exposed side of the aperture. Require a resolved double dip plus a
    # broad, measured leading transition, not just the expected row.
    if shoulder>expected+4. and obs[shoulder]<-3. and n>=14 and rms<.55:
        band=np.arange(shoulder-10,shoulder-4)
        peak=int(band[np.argmin(obs[band])])
        if (abs(peak-expected)<3.5 and obs[peak]<-3.5 and
                obs[peak]<min(obs[peak-1],obs[peak+1]) and
                np.max(obs[peak+1:shoulder])>.52*max(obs[peak],obs[shoulder]) and
                mid[peak-5]-mid[peak+3]>17. and mid[shoulder+7]-mid[shoulder]>20.):
            shoulders=strip[peak-5:peak-2,24:37].mean(0)-strip[peak+2:peak+5,24:37].mean(0)
            if np.count_nonzero(shoulders>12.)>=10:
                shoulder=peak
    observed=bool(-obs[shoulder]>=2. and abs(shoulder-expected)<=9.5)
    if -obs[shoulder]<1.25 or abs(shoulder-expected)>9.5:
        # A strong reflection on the tip is not the shoulder. Use the
        # sleeve geometry only as a search prior, always verify metal.
        shoulder=int(round(expected))
    # A thin wire framed by the fingertips is not a plug sleeve.
    mids=np.arange(round(upper)+6,round(upper)+29)
    ribbon=np.median(strip[mids,20:41],axis=0)
    if ribbon[1:20].min()<.55*np.median(ribbon[5:16]):return None
    lip_prior=shoulder
    bright_transition=False
    # Identify both sleeve flanks outside the narrower ferrule. The centre
    # can be bright or dark where a fully hidden tip meets the socket. A
    # high-contrast recovery just beyond that seam is *not* the shoulder.
    zone=ii[abs(ii-expected)<10.5]
    pad=int(np.clip(round(.385*w),12,15))
    side_profiles=np.column_stack((strip[:,28-pad:33-pad].mean(1),
                                   strip[:,28+pad:33+pad].mean(1)))
    dside=np.gradient(cv.GaussianBlur(side_profiles,(1,7),1.25),axis=0)
    peaks=zone[np.argmax(abs(dside[zone])-.10*abs(zone-expected)[:,None],axis=0)]
    slopes=dside[peaks,np.arange(2)]
    pair=(np.min(abs(slopes))>=1.55 and slopes[0]*slopes[1]>0. and
          abs(int(peaks[0])-int(peaks[1]))<=5)
    if pair:
        # Do not follow a specular centreline when both outer walls agree.
        edge=float(np.mean(peaks))
        # Use the same physical surface while the metal disappears.
        # A weak bright housing transition outside the sleeve competes
        # with the dark neck. Weight only the independently measured
        # flank contrast; never switch anchors on a change in metal length.
        if not observed or abs(edge-shoulder)<=4.5:
            weight=1.
            if observed and slopes[0]>0 and -obs[shoulder]>=2.40:
                weight=float(np.clip((min(abs(slopes))-2.65)/1.65,0.,1.))
            shoulder=shoulder+weight*(edge-shoulder)
            observed=True
            bright_transition=bool(slopes[0]>0 and np.max(-obs[zone])<1.25)
    elif not observed:
        pos=int(zone[np.argmax(obs[zone]-.15*abs(zone-expected))])
        if (obs[pos]>1.6 and mid[pos+7]-mid[pos-7]>12. and
                min(dside[pos-3:pos+4].max(axis=0))>1.25 and
                max(abs(dside[pos-4:pos+5].argmax(axis=0)-4))<=3):
            shoulder=pos
            bright_transition=True
            observed=True
    # The curved sleeve reaches the metal farther down in the centre
    # than at the two flanks. Compare the same centreline neck whenever
    # current pixels show it. Never infer a neck from the visible lip.
    if (-obs[lip_prior]>=2.4 and abs(lip_prior-expected)<=9.5 and
        abs(lip_prior-shoulder)<=5. and mid[lip_prior-6]-mid[lip_prior+4]>10.):
        shoulder=lip_prior+float(_subpixel(-obs,lip_prior))
        observed=True
        bright_transition=False
    top_point=np.array([x0+b+m*upper,y0+upper])
    shoulder_point=np.array([x0+b+m*shoulder,y0+shoulder])
    tilt=_tilt(top_point,shoulder_point,shoulder_point+[34.*m,34.])
    if tilt is None or not np.isfinite(tilt):return None
    score=float(np.clip(.50*min(1.,n/20)+.25*min(1.,grad[top]/5.)+
                        .25*min(1.,max(0.,max(abs(obs[round(shoulder)]),min(abs(slopes)) if pair else 0.)/5.))-.22*rms,0.,1.))
    if dense and (not observed or bright_transition or abs(first-upper)>6.
                  or -obs[lip_prior]<2.4 or abs(shoulder-expected)>6.):return None
    if top<int(first)-33 and (not observed or bright_transition):return None
    jaws=_jaw_edges(g)
    if jaws is None or jaws[-1]<.67:
        # The grasp can shift in the image after a wrist mount change.
        # Search relative to the sleeve, but fit both actual pad bevels.
        dx=int(np.clip(round(b+m*190.-137.),-52,52))
        # Sampled columns are at least 10 px inside the old tiles. One
        # 7x7 blur covers all y shifts without touching a new border.
        tile=im[y0-24:y0+364,x0+dx:x0+dx+280]
        blurred=cv.GaussianBlur(cv.cvtColor(tile,cv.COLOR_BGR2GRAY).astype(np.float32),(7,7),1.25)
        for dy in (0,24,-24):
            if not dx and not dy:continue
            alt=_jaw_edges(blurred[24+dy:364+dy])
            if alt is None or alt[-1]<.67:continue
            jmid,left,right,jscore=alt
            offset=np.array([dx,dy])
            if not top_point[1]+8<jmid[1]+dy<shoulder_point[1]-8:continue
            jaws=(jmid+offset,left+offset,right+offset,jscore)
            break
        if jaws is None or jaws[-1]<.67:
            local=blurred[24:364]
            alt=(_finger_corners(local,_JX_FINE,_JCOL_FINE,True,perspective=True)
                 if _possible_pads(local) else None)
            if alt is not None:
                centre,left,right,quality=alt
                if (quality>=.67 and 94.<right[0]-left[0]<107.
                    and abs(centre[0]+dx-(x0+b+m*(centre[1]-y0)))<10.
                    and top_point[1]+8<centre[1]<shoulder_point[1]-8):
                    shift=np.array([dx,0])
                    jaws=(centre+shift,left+shift,right+shift,quality)
    sleeve=SleeveObservation(top_point,shoulder_point,w,float(np.degrees(np.arctan(m))),
                             tilt,rms,n,score,observed,bright_transition,
                             *(jaws if jaws is not None else (None,None,None,0.)))
    return sleeve,(strip,mid,obs,upper,lip_prior,b,m)


def _lip(sleeve,data,*,extended=False):
    x0,y0=792,250
    strip,mid,obs,upper,shoulder,b,m=data
    w,rms,n=sleeve.width_px,sleeve.wall_rms_px,sleeve.support
    def smooth(a):
        return cv.GaussianBlur(a[:,None],(1,7),1.25).ravel()
    # Search for a sustained pair of metal edges. A dark aperture alone
    # is not sufficient, and a bright highlight may split the ferrule.
    rows=np.arange(shoulder+5,shoulder+27,2)
    if rows[-1]>=len(strip)-12:return None
    dx=.5*(strip[rows,2:]-strip[rows,:-2])
    pairs=[]
    for sign in (1,-1):
        l=15+np.argmax(-sign*dx[:,14:25],axis=1)
        r=35+np.argmax(sign*dx[:,34:45],axis=1)
        idx=np.arange(len(rows))
        strength=np.minimum(-sign*dx[idx,l-1],sign*dx[idx,r-1])
        valid=(strength>1.5)&(r-l>=11)&(r-l<=26)&(np.abs((r+l)/2-30)<4.)
        if valid.sum()<4:continue
        pairs.append((float(np.sum(np.minimum(strength[valid],18))),l[valid],r[valid],rows[valid],sign))
    mixed=False
    if not pairs:
        # Against a dark socket one edge can be lighter and the other
        # darker than the background. Still require measured metal edges.
        l=16+np.argmax(abs(dx[:,15:25]),axis=1)
        r=35+np.argmax(abs(dx[:,34:44]),axis=1)
        ix=np.arange(len(rows))
        strength=np.minimum(abs(dx[ix,l-1]),abs(dx[ix,r-1]))
        valid=(strength>1.25)&(r-l>=12)&(r-l<=24)&(np.abs((r+l)/2-30)<3.)
        if valid.sum()<5 or rows[valid][0]-shoulder>9:return None
        mixed=True
        left,right,used=l[valid],r[valid],rows[valid]
    else:
        _,left,right,used,sign=max(pairs,key=lambda item:item[0])
    width=float(np.median(right-left))
    offset=float(np.median((right+left)/2.-30.))
    if np.ptp(used)<8 or np.median(abs((right+left)/2.-30.-offset))>1.5:return None
    if used[0]>shoulder+11 or not .32<=width/w<=.75:return None
    if used[0]>shoulder+7 and -obs[shoulder]<1.65:return None
    nominal=shoulder+34.-.12*(shoulder-(472-y0))
    # An oblique view compresses the 6.65 mm ferrule as the sleeve
    # moves down the jaws. Search the shorter range only when the measured
    # shoulder, taper, width and two uninterrupted walls all support it.
    short_view=(sleeve.shoulder_observed and not sleeve.bright_transition and
                44.<w<49.5 and .355<width/w<.56 and 86.<shoulder-upper<108.
                and upper>125. and rms<.52 and not mixed and sign==1
                and len(used)>=7 and used[0]<=shoulder+7 and -obs[shoulder]>3.)
    low=min(int(nominal)-9,shoulder+19) if short_view else int(nominal)-9
    idx=np.arange(low,int(nominal)+10)
    flank=smooth((strip[:,14:18].mean(1)+strip[:,43:47].mean(1))*.5)
    contrast=abs(flank-mid)
    across=abs(obs)
    # Reflective highlights can split the metallic face. Recover the
    # transverse edge common to both sides rather than a central streak.
    side_profiles=strip[:,[24,25,26,34,35,36]]
    outside_gradient=np.gradient(cv.GaussianBlur(side_profiles,(1,7),1.25),axis=0)
    shared=abs(np.median(outside_gradient,axis=1))
    across=.5*across+.5*shared
    # A dark port underneath the nose reverses the end-edge polarity.
    strength=across[idx]+.055*np.maximum(0.,contrast[idx-5]-contrast[idx+6])-.18*abs(idx-nominal)
    stop=int(idx[np.argmax(strength)])
    lip_drop=contrast[stop-6]-contrast[stop+6]
    sharp=across[stop]>1.45 and contrast[stop-6]>7 and np.median(contrast[used])>8 and lip_drop>5
    overlap=(not sharp and n>=13 and rms<=.85 and -obs[shoulder]>1.15
             and across[stop]>2.1 and abs(stop-nominal)<6.
             and abs(mid[stop-6]-mid[stop+6])>=13. and len(used)>=5
             and np.median(abs((right+left)/2.-30.-offset))<1.15)
    if not (sharp or overlap):return None
    lip_y=stop+float(_subpixel(across,stop))-.48
    short=lip_y-shoulder<=24.
    if (short
        and not (short_view and sharp and 20.<lip_y-shoulder and
            .205<(lip_y-shoulder)/(shoulder-upper)<.26 and
            len(used[used<lip_y-1.])>=7 and used[-1]>=lip_y-5.
            and lip_drop>18. and across[stop]>3.2 and
            np.ptp((right-left)[:6])<=3. and contrast[stop+6]<12.
            # The projected rounded corners taper *before* the exit.
            # A straight truncation at the port rim cannot substitute.
            and np.median((right-left)[-2:])<width-2.)):
        return None
    if not lip_y-shoulder<44. or not 85.<shoulder-upper<150.:return None
    if extended:
        if (not sharp or mixed or sign!=1 or n<12 or rms>.55 or len(used)<7
            or not 24.<lip_y-shoulder<36. or lip_drop<12. or across[stop]<2.8
            or not 13.<width<24. or abs(offset)>3. or np.ptp(right-left)>6.):return None
    elif not (abs(lip_y-(256.+.58*(upper-109.)))<13.):return None
    if mixed or overlap:
        # Blend the metal midline toward the sleeve under partial occlusion.
        offset*=.45
    def xy(v,offset=0.):
        return np.array([x0+b+m*v+offset,y0+v])
    lip=xy(lip_y,offset); top=xy(upper); base=xy(shoulder)
    if not (851.<lip[0]<1005. and 459.<lip[1]<(568. if upper>157. else 552.)):return None
    tilt=_tilt(top,base,lip)
    if tilt is None or not np.isfinite(tilt):return None
    s=.5*w
    f=.5*width
    poly=np.array([top+[-s,0],top+[s,0],base+[s,-3],base+[s-3,0],
                   base+[offset+f,0],lip+[f,-2],lip+[f-2,0],lip+[-f+2,0],
                   lip+[-f,-2],base+[offset-f,0],base+[3-s,0],base+[-s,-3]])
    quality=float(np.clip(.4*min(1.,n/20)+.3*min(1.,len(used)/9)
                          +.3*min(1.,across[stop]/6.)-.20*rms-.10*(mixed or overlap),0,1))
    return GripObservation(poly,lip,base,top,tilt,float(np.degrees(np.arctan(m))),
                           quality,w,rms,n,short)


def _select(im,result):
    # Preserve the standard long-sleeve geometry and all previously acquired
    # metal tips. An obscured standard shoulder alone may be a search prior.
    sleeve=held=None
    if result is not None:
        sleeve,data=result
        held=_lip(sleeve,data)
        if held is None:
            from .long_grip import recover as long_grip
            extended=long_grip(im,sleeve,data)
            if extended is not None:return extended
        # Long sleeve or a lower grasp: measure the neck and lip with two
        # transverse gradients. Do not use the top-based length as a tip.
        if (held is None and 33.<sleeve.width_px<43. and sleeve.support>=12
            and sleeve.wall_rms_px<.55 and not sleeve.bright_transition):
            strip,mid,obs,upper,prior,b,m=data
            low=max(round(upper)+93,prior-5)
            high=min(round(upper)+128,prior+23,274)
            if high>low:
                k=low+int(np.argmax(-obs[low:high]))
                if (-obs[k]>2.5 and mid[k-6]-mid[k+6]>17.
                    and 95.<k-upper<127. and np.max(abs(obs[k+7:k+15]))<2.8):
                    y=k+float(_subpixel(-obs,k))
                    neck=np.array([792.+b+m*y,250.+y])
                    tilt=_tilt(sleeve.top,neck,neck+[m*30.,30.])
                    if tilt is not None and abs(tilt)<4.5:
                        alt=replace(sleeve,shoulder=neck,shoulder_observed=True,tilt_deg=tilt,
                                    confidence=max(sleeve.confidence,min(.80,.55+.04*float(-obs[k]))))
                        candidate=_lip(alt,(strip,mid,obs,upper,k,b,m),extended=True)
                        if candidate is not None and candidate.confidence>=.72:held,sleeve=candidate,alt
        if (held is not None and not sleeve.shoulder_observed and not sleeve.bright_transition
            and sleeve.jaw_confidence>=.70 and sleeve.support>=12 and sleeve.wall_rms_px<.42
            and held.confidence>=.70 and not held.foreshortened and 24.<held.lip[1]-sleeve.shoulder[1]<34.):
            # On a pale background, require a real neck gradient on both
            # halves of the metal and a separate, directly observed lip.
            strip=data[0];k=int(round(sleeve.shoulder[1]-250.))
            halves=np.stack([strip[:,24:29].mean(1),strip[:,32:37].mean(1)],axis=1)
            band=-np.gradient(halves,axis=0)[k-4:k+5]
            peaks=band.argmax(0)
            if (np.min(band.max(0))>=1.45 and abs(int(peaks[0])-int(peaks[1]))<=3
                and np.max(abs(peaks-4))<=3 and np.min(halves[k-7]-halves[k+7])>10.):
                sleeve=replace(sleeve,shoulder_observed=True)
        # Pale worktop: require a measured drop across BOTH halves of
        # the neck, plus independent lip and paired jaw observations.
        if (held is not None and not held.foreshortened and held.confidence>=.75
            and not sleeve.bright_transition
            and sleeve.support>=13 and sleeve.wall_rms_px<.38 and sleeve.confidence>=.60
            and (not sleeve.shoulder_observed or sleeve.confidence<.75 or
                 held.lip[1]-sleeve.shoulder[1]>33.)):
            strip=data[0]
            halves=np.stack([strip[:,24:29].mean(1),strip[:,32:37].mean(1)],axis=1)
            k=round(222+.74*(data[3]-109))
            drops=halves[k-10:k+1]-halves[k:k+11]
            peaks=drops.argmax(axis=0)
            row=k-5+float(peaks.mean())
            if (min(drops.max(axis=0))>5.5 and drops.max(axis=0).mean()>10. and abs(int(peaks[0])-int(peaks[1]))<=3
                and max(abs(peaks-5))<=4 and 25.<held.lip[1]-250.-row<33.
                and np.max(np.diff(halves[k-4:k+5],axis=0))<.6):
                point=np.array([792.+data[5]+data[6]*row,250.+row])
                # A diffuse transverse edge is measured on the centre of
                # the neck, not on the two bright outer corners. Both
                # consumers use that same pixel in this exposure.
                tilt=_tilt(sleeve.top,point,held.lip)
                if tilt is not None and np.isfinite(tilt):
                    quality=min(.74,held.confidence,sleeve.jaw_confidence,
                                .6+.01*float(drops.max(axis=0).mean()))
                    sleeve=replace(sleeve,shoulder=point,tilt_deg=tilt,shoulder_observed=True,
                                   confidence=max(sleeve.confidence,quality))
                    outline=held.outline.copy()
                    outline[[2,3,4,9,10,11]]+=point-held.shoulder
                    held=replace(held,shoulder=point,outline=outline,tilt_deg=tilt)
        if (held is not None and not held.foreshortened and sleeve.shoulder_observed
            and sleeve.confidence<.75 and not sleeve.bright_transition
            and sleeve.shoulder[1]<472.+.74*(sleeve.top[1]-359.)-4.
            and held.lip[1]-sleeve.shoulder[1]>33.):
            # Competing flank with no matching centre: search only.
            sleeve=replace(sleeve,shoulder_observed=False)
        if held is not None:return held,sleeve
    from .compact_grip import recover
    compact=recover(im,sleeve)
    return compact if compact is not None else (held,sleeve)


def observe_grip(im):
    """Use the usual wrist scan first, including when the lip is buried."""
    return _select(im,_scan(im))


def measure_sleeve(im):
    return observe_grip(im)[1]


def estimate_grip(im):
    """Only return a tip from current metal-edge measurements."""
    return observe_grip(im)[0]


def plug_compatible(im):
    obs=estimate_grip(im)
    return None if obs is None else (obs.outline,obs.lip)
