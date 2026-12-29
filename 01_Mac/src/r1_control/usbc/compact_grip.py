"""Compact molded sleeve candidate from two physical jaw corners and exposed metal.

This path is consulted only when the standard long-sleeve scan has no
observed shoulder. Its projected length does not supply a depth observation.
"""
import cv2 as cv
import numpy as np
from .grip_pose import _jaw_edges,_subpixel,_tilt,SleeveObservation,GripObservation

class CompactObservation(GripObservation):
    """An image-space observation with its own, as-yet uncalibrated envelope."""
    compact=True


def recover(im,prior=None):
    if not isinstance(im,np.ndarray) or im.ndim!=3 or im.shape!=(1080,1920,3) or im.dtype!=np.uint8:
        return None
    if prior is not None and (prior.shoulder_observed or prior.top[1]<371.):
        return None
    tile=im[250:590,792:1072]
    # Require two dark fingers, not a cable edge or an isolated socket.
    if max(tile[118,79,1],tile[118,201,1])>74:return None
    g=cv.GaussianBlur(cv.cvtColor(tile,cv.COLOR_BGR2GRAY).astype('f'),(7,7),1.25)
    if prior is not None and prior.jaw_center_px is not None:
        jaws=(prior.jaw_center_px,prior.jaw_left_px,prior.jaw_right_px,prior.jaw_confidence)
    else:jaws=_jaw_edges(g)
    if jaws is None or jaws[-1]<.62:return None
    jx,jy=jaws[0]-[792.,250.]
    ix,iy=int(round(jx)),int(round(jy))
    if not 95<=ix<=178 or not 162<=iy<=219:return None
    # Locate the visible broad molded top by its upward-facing contrast.
    top_line=g[:,ix-7:ix+8].mean(1)
    d=np.gradient(cv.GaussianBlur(top_line[:,None],(1,7),1.1).ravel())
    lo,hi=max(117,iy-72),min(229,iy+26)
    top=lo+int(np.argmax(d[lo:hi]))
    if d[top]<4. or top_line[top+8]-top_line[top-8]<32.:return None
    ty=top+float(_subpixel(d,top))
    pred=205.+.74*(ty-109.)
    # Recover a dark shoulder *and* both separate metal walls. A shortened
    # dark segment alone cannot define the shoulder or the end.
    x0=ix-48
    cut=g[:,x0:ix+49]
    centers=cv.blur(cut,(9,1))
    diff=(centers[:-4]-centers[4:])*.25
    dx=np.arange(23,74)
    dy=np.arange(max(int(pred)-11,top+65),min(int(pred)+12,top+93,298))
    if not len(dy):return None
    neck=diff[dy[:,None]-2,dx]
    center=centers[dy[:,None]+10,dx]
    inner=centers[dy[:,None]-8,dx]
    edge=np.minimum(centers[dy[:,None]+10,dx-16],centers[dy[:,None]+10,dx+16])
    score=neck+.05*np.clip(edge-center,0.,50.)-.07*abs(dx-48)-.12*abs(dy[:,None]-pred)
    good=(neck>2.5)&(edge-center>11.)&(inner-center>16.)&(inner>65.)
    if not np.any(good):return None
    r,c=np.unravel_index(np.argmax(np.where(good,score,-1.e3)),score.shape)
    a=int(dx[c])+x0;v=int(dy[r])
    strip=g[:,a-25:a+26]
    rows=np.arange(v+3,v+18)
    der=.5*(strip[rows,2:]-strip[rows,:-2])
    left=np.argmin(der[:,8:20],axis=1)+8;right=np.argmax(der[:,29:41],axis=1)+29
    k=np.arange(len(rows));l=left+1;r=right+1
    width=r-l;mid=(r+l)*.5
    use=(width>=13.)&(width<=25.)&(abs(mid-25.)<6.)&(np.minimum(-der[k,left],der[k,right])>2.)
    if use.sum()<9:return None
    median=np.median(mid[use]);span=np.median(width[use])
    use&=(abs(mid-median)<=1.8)&(abs(width-span)<=2.5)
    if use.sum()<8 or not use[:5].any() or not use[-4:].any():return None
    cx=a+np.mean(mid[use])-25.
    px=round(cx)
    # Three separated vertical probes must see the same terminal transition.
    probes=g[:,px+np.array([-4,0,4])]
    step=np.gradient(cv.GaussianBlur(probes,(1,5),1.),axis=0)
    iy=v+18+np.argmax(step[v+18:v+33],axis=0)
    peak=step[iy,np.arange(3)]
    if min(peak)<2.1 or np.ptp(iy)>3:return None
    end=int(np.round(np.mean(iy)))
    before=probes[end-8:end-4].mean(0)
    after=probes[end+4:end+9].mean(0)
    if min(after-before)<17. or np.ptp(after)>16.:return None
    dark=g[v+5:end-4,px-5:px+6]
    if np.ptp(dark.mean(1))>22.:return None
    central=g[:,px-4:px+5].mean(1)
    dv=np.gradient(cv.GaussianBlur(central[:,None],(1,7),1.1).ravel())
    y=v-4+np.argmin(dv[v-4:v+5])
    if -dv[y]<2.5 or abs(y-pred)>11.5:return None
    sy=y+float(_subpixel(-dv,y))
    tail=end-3+np.argmax(dv[end-3:end+4])
    ly=tail+float(_subpixel(dv,tail))-.48
    if not 65.<sy-ty<91.5 or not 18.5<ly-sy<31. or not .246<(ly-sy)/(sy-ty)<.365:return None
    # A straight truncation or rim stripe must not count as the curved end
    # of the shell. Both outside samples must taper before the inner pair.
    xx=np.rint(px+span*np.array([-.40,-.25,0.,.25,.40])).astype(int)
    exit_patch=g[round(ly)-11:round(ly)+7,xx]
    profile=np.gradient(exit_patch,axis=0)[4:16]
    termination=np.argmax(profile,axis=0)
    if (min(np.max(profile[:,[0,4]],axis=0))<1.5
        or termination[1]+termination[3]<termination[0]+termination[4]+1
        or np.mean(exit_patch[8:11,[0,4]])-np.mean(exit_patch[8:11,1:4])<7.):
        return None
    # Estimate a rigid sleeve axis from independently supported exterior
    # walls. On the pale lower housing the gradient can reverse sign.
    slope0=(cx-jx)/max(40.,.5*(sy+ly)-jy)
    yy=np.arange(top+5,y-7)
    xx=np.rint(jx+slope0*(yy-jy)).astype(int)
    if np.min(xx)<39 or np.max(xx)>g.shape[1]-40:return None
    z=g[yy[:,None],xx[:,None]+np.arange(-36,37)]
    du=.5*(z[:,2:]-z[:,:-2])
    ii=np.arange(len(yy))
    l=7+np.argmax(abs(du[:,7:22]),axis=1);r=49+np.argmax(abs(du[:,49:64]),axis=1)
    dl=du[ii,l];dr=du[ii,r]
    def refine(p):
        a,b,c=abs(du[ii,p-1]),abs(du[ii,p]),abs(du[ii,p+1])
        return p+np.clip(.5*(a-c)/np.minimum(a+c-2.*b,-1.e-6),-.5,.5)
    l,r=refine(l),refine(r)
    m=(l+r)*.5-35.;width=r-l
    supported=(dl*dr<0.)&(np.minimum(abs(dl),abs(dr))>=.9)&(abs(m)<5.)&(width>=31)&(width<=49)
    if supported.sum()<14:return None
    w=float(np.median(width[supported]))
    supported&=abs(width-w)<=4.
    if supported.sum()<12 or np.ptp(yy[supported])<17:return None
    u=xx+m
    ym=.5*(sy+ly)
    def line_fit(ok):
        # The independently observed metal walls retain leverage when the
        # sleeve runs almost entirely below the pads on a pale background.
        t=yy[ok]-ym;p=u[ok]-cx
        slope=float(t@p/(t@t))
        return slope,cx-slope*ym
    slope,b=line_fit(supported)
    supported&=abs(u-yy*slope-b)<1.65
    if supported.sum()<12 or np.ptp(yy[supported])<17:return None
    slope,b=line_fit(supported)
    rms=float(np.sqrt(np.mean((u[supported]-yy[supported]*slope-b)**2)))
    if rms>.94 or abs(slope)>.25 or abs(slope*jy+b-jx)>4.4:return None
    def xy(t):return np.array([792.+slope*t+b,250.+t])
    origin=xy(ty);base=xy(sy);lip=xy(ly)
    tilt=_tilt(origin,base,lip)
    if tilt is None or not abs(tilt)<7.:return None
    if not .32<span/w<.65:return None
    n=int(supported.sum())
    quality=float(np.clip(.93-.18*rms-.01*max(0,20-n),.58,.92))
    angle=float(np.degrees(np.arctan(slope)))
    s=SleeveObservation(origin,base,w,angle,tilt,rms,n,quality,True,False,*jaws)
    a=w*.5;half=span*.5
    poly=np.array([origin+[-a,0],origin+[a,0],base+[a,-3],base+[a-3,0],
                   base+[half,0],lip+[half,-2],lip+[half-2,0],lip+[-half+2,0],
                   lip+[-half,-2],base+[-half,0],base+[3-a,0],base+[-a,-3]])
    h=CompactObservation(poly,lip,base,origin,tilt,angle,quality,w,rms,n,ly-sy<=24.)
    return h,s

