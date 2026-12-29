"""Measure long sleeve, bright background and both bevels on this exposure."""
import numpy as np
import cv2 as cv
from dataclasses import replace

def bevels(im,center):
    if not 846<=center<=1015:return None
    xc=int(round(center))
    g=cv.GaussianBlur(cv.cvtColor(im[320:500,xc-122:xc+123],cv.COLOR_BGR2GRAY),(5,5),1.).astype(float)
    offsets=np.arange(27,107)
    corners=[]
    for side in (-1,1):
        a=g[:,122+side*offsets]
        d=a[4:]-a[:-4]
        ok=(d>38)&(a[:-4]<78)&(a[4:]>80)
        y=np.argmax(np.where(ok,d,0),axis=0)
        col=np.arange(len(y));valid=ok[y,col]&(y>1)&(y<len(d)-2)
        k=np.clip(y,1,len(d)-2)
        l,c,r=d[k-1,col],d[k,col],d[k+1,col]
        v=y+322+np.clip(.5*(l-r)/np.minimum(l+r-2*c,-1.e-6),-.5,.5)
        valid&=(v>365)&(v<480)
        pad=valid&(offsets>=30)&(offsets<=43)
        slope=valid&(offsets>=62)&(offsets<=102)
        if pad.sum()<10 or slope.sum()<30:return None
        level=np.median(v[pad])
        if np.ptp(v[pad])>4.2:return None
        x=offsets[slope];z=v[slope];dx=x-x.mean()
        m=dx@(z-z.mean())/(dx@dx)
        b=np.median(z-m*x)
        if not -1.32<m<-.86 or np.sqrt(np.mean((m*x+b-z)**2))>1.2:return None
        edge=(level-b)/m
        if not 40<edge<62:return None
        corners.append([xc+side*edge,level])
    l,r=np.asarray(corners)
    if not 88.<r[0]-l[0]<119. or abs(l[1]-r[1])>6:return None
    return l,r

def recover(im,s,data):
    from .grip_pose import GripObservation,_tilt,_subpixel
    strip,mid,obs,upper,prior,b,m=data
    if not (38<s.width_px<50 and s.wall_rms_px<.55 and s.support>=8
            and 141.<upper<172. and abs(m)<.15):return None
    # Look for the physical white-to-metal neck far enough below the
    # broad top. The old narrow neck prior is not a measurement.
    lo=max(254,int(upper)+109);hi=min(279,int(upper)+128)
    if hi<=lo:return None
    k=lo+int(np.argmax(-obs[lo:hi]))
    if -obs[k]<3.4 or mid[k-7]-mid[k+7]<26. or np.max(abs(obs[k+8:k+19]))>2.4:return None
    stop=k+29+int(np.argmax(obs[k+29:k+40]))
    if obs[stop]<3.1 or mid[stop+7]-mid[stop-7]<22.:return None
    dy=np.gradient(strip[:,26:34],axis=0)[stop-4:stop+5]
    if np.min(dy.max(0))<2.5 or np.ptp(dy.argmax(0))>4:return None
    rows=strip[k+6:stop-5]
    grad=np.gradient(rows,axis=1)
    idx=np.arange(len(rows))
    left=13+np.argmax(-grad[:,13:26],axis=1)
    right=34+np.argmax(grad[:,34:47],axis=1)
    span=right-left
    good=(span>=13)&(span<=26)&(-grad[idx,left]>2.)&(grad[idx,right]>2.)
    if good.sum()<15 or np.std(span[good])>1.8:return None
    width=np.median(span[good]);off=np.median((left[good]+right[good])*.5-30.)
    if abs(off)>5 or not .30<width/s.width_px<.62:return None
    center=rows[:,26:34].mean(1)
    if min(np.median(rows[:,6:11].mean(1)-center),np.median(rows[:,50:55].mean(1)-center))<20:return None
    if abs(mid[stop+8]-np.median(strip[stop+5:stop+10,10:51]))>10:return None
    def pixel(t,dx=0.):return np.array([792+b+m*t+dx,250.+t])
    neck=pixel(k+float(_subpixel(-obs,k)))
    lip=pixel(stop+float(_subpixel(obs,stop))-.48,off)
    angle=_tilt(s.top,neck,lip)
    if angle is None or not abs(angle)<4.5 or not 547.<lip[1]<573.:return None
    pair=bevels(im,pixel(206)[0])
    if pair is None:return None
    l,r=pair
    if not s.top[1]+20<l[1]<neck[1]-20:return None
    a=s.width_px*.5;f=width*.5;top=s.top
    poly=np.array([top+[-a,0],top+[a,0],neck+[a,-3],neck+[a-3,0],neck+[off+f,0],
                   lip+[f,-2],lip+[f-2,0],lip+[-f+2,0],lip+[-f,-2],neck+[off-f,0],
                   neck+[3-a,0],neck+[-a,-3]])
    quality=min(.92,.70+.012*(good.sum()-14)+.018*min(-obs[k],obs[stop]))
    s=replace(s,shoulder=neck,tilt_deg=angle,shoulder_observed=True,bright_transition=False,
              confidence=quality,jaw_center_px=(l+r)/2,jaw_left_px=l,jaw_right_px=r,jaw_confidence=.78)
    return GripObservation(poly,lip,neck,top,angle,s.image_tilt_deg,quality,s.width_px,
                           s.wall_rms_px,s.support),s
