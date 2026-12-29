"""Free, stationary acquisition only. A dark port can cover the far side of the lip."""
import cv2 as cv
import numpy as np
from .geometry_usb import edge_target,tip_pose
from .alignment import axes
from .plug_model import LipMeasurement,_centres

def measure(shot,q,cfg):
    f=shot.face;s=shot.sleeve;a=shot.seat;h=shot.held;w=shot.wrist
    if (not f or f.edge is None or f.recenter_only or f.measured_marks<2
        or getattr(f,'housing',None) is not None or getattr(shot,'contact_occluded',False)
        or shot.occupied or s is None or not s.shoulder_observed or s.bright_transition
        or s.confidence<.80 or s.wall_rms_px>.55 or s.support<14 or abs(s.tilt_deg)>2.
        or h is None or getattr(h,'compact',False) or getattr(h,'foreshortened',False)
        or getattr(h,'confidence',0.)<.67 or a is None or a.stamp!=w.ns or not 0<=w.age<.18
        or a.source!='marks' or a.obstructed or a.hidden or a.entering or a.seated
        or not .84<a.separation<.99 or abs(a.side)>.06 or not 130.<a.span<165.
        or not .11<a.shadow<.24 or q is None):return None
    target=edge_target(q,[f],w.image.shape,cfg)
    if target is None:return None
    n=axes(target)[:,2];p,r=tip_pose(q,cfg)
    if -r[:,0]@n<.996 or (p-target.xyz)@n<3.:return None
    x,y=s.shoulder
    u,v=h.lip
    if not 26.<v-y<39. or abs(u-x)>4.:return None
    profile=cv.getRectSubPix(w.image,(49,79),(float(u),float(y+35)))
    g=cv.GaussianBlur(cv.cvtColor(profile,cv.COLOR_BGR2GRAY),(5,5),.9).astype(float)
    # Opposing longitudinal metal edges, a transverse dark step under
    # the body and two independently recovering rails of the opening.
    dx=np.gradient(g[10:25],axis=1)
    l=8+dx[:,8:20].argmin(1);rr=28+dx[:,28:42].argmax(1)
    k=np.arange(len(l));width=rr-l
    ok=(dx[k,l]<-1.6)&(dx[k,rr]>1.6)&(width>=13)&(width<=26)&(abs(l+rr-48)<7)
    if ok.sum()<12 or np.ptp(width[ok])>6:return None
    center=float(np.median((l+rr)[ok])*.5)
    if abs(center-24)>2.5:return None
    col=round(center)
    line=g[:,col-6:col+7]
    body=np.median(line[12:23])
    if not 45<body<185 or min(np.median(g[11:23,1:6]),np.median(g[11:23,-6:]))<body+18:return None
    v0=round(v-y)+4
    d=-np.gradient(line,axis=0)
    band=d[v0-4:v0+4]
    peaks=band.argmax(0)+v0-4
    strong=band.max(0)>4.
    # A diagonal end produces two displaced steps on either side of the tongue.
    if strong.sum()<5:return None
    strong &= abs(peaks-np.median(peaks[strong]))<=1.5
    if strong.sum()<5 or np.ptp(peaks[strong])>3:return None
    end=float(np.median(peaks[strong]))
    if abs(end-v0)>2.:return None
    bottom=np.median(line[int(end)+4:int(end)+9],axis=0)
    if (min(bottom[:5])>body-30 or min(bottom[-5:])>body-30 or
        max(bottom[4:10])<body-20 or np.median(line[62:71])<body+10):return None
    from .geometry_usb import camera
    from .body_shape import extract
    edges=extract(w.image,*camera(q,w.image.shape),target.xyz,axes(target))
    if edges is None or max(edges.side_counts[:4])<5:return None
    lip=np.array([u+center-24,y+end-4])
    mapped=_centres(lip,w.image.shape,cfg)
    if mapped is None:return None
    xy,pixel=mapped
    check=dict(cfg,tip_mm=xy[0],tip_side_mm=xy[1])
    if (tip_pose(q,check)[0]-target.xyz)@n<3.:return None
    return LipMeasurement(xy,lip,pixel,min(s.confidence,h.confidence),w.ns,
        float(np.median(width[ok])),int(ok.sum()),float(np.ptp(peaks[strong])),'observed_slot_overlap')
