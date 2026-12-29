"""Stable work-area crop. All drawing and cropping operate on display copies."""
import numpy as np
import cv2 as cv

class WorkArea:
    def __init__(self):
        self.key=None
        self.locked=None
        self.retained=False
        self.epoch=None
    def detail_center(self,shot,epoch):
        # Store only a crop coordinate, never old pixels or observations.
        w=shot.wrist
        key=(id(shot.cam),getattr(w,'generation',0),epoch,shot.occupied)
        if self.epoch!=key:
            self.key=self.locked=None
            self.epoch=key
        self.retained=False
        if not getattr(w,'ns',0) or not 0<=w.age<.25:
            self.locked=None
            return None
        old=self.locked
        face=shot.face
        if old and (w.ns<old[0] or w.ns-old[0]>=350_000_000):
            old=self.locked=None
        if old and face is None and (old[2] or shot.held is None):
            self.retained=True
            return old[1]
        if face is not None:point=face.center
        elif shot.held is not None:point=shot.held[1]
        elif shot.sleeve is not None:point=shot.sleeve.shoulder
        else:return None
        center=np.asarray(point,float).copy()
        if center.shape!=(2,) or not np.isfinite(center).all():return None
        if np.linalg.norm(center-[930,495])<110:center=np.array([930.,495.])
        if old and np.linalg.norm(center-old[1])<8.:center=old[1]
        self.locked=(w.ns,center,face is not None)
        return center
    def crop(self,shot,overlay,*,include_detail=True):
        w=shot.wrist
        if overlay.shape[:2]!=(1080,1920) or not getattr(w,"ns",None):return {}
        key=(id(shot.cam),getattr(w,'generation',0))
        if key!=self.key or w.ns<=getattr(self,'stamp',0) or w.ns-self.stamp>600_000_000:
            if key==self.key and w.ns==self.stamp:return self.packet(overlay,include_detail)
            self.key=key;self.center=np.array([930.,477.]);self.side=498.;self.seen=0
        self.stamp=w.ns
        f=shot.face
        if f and np.isfinite(f.center).all() and 0<=w.age<.25:
            self.seen=w.ns
            target=np.array(f.center,float)
            if np.linalg.norm(target-[930.,492.])<180.:
                lo=np.minimum([788.,260.],np.min(f.corners,axis=0)-40.)
                hi=np.maximum([1072.,646.],np.max(f.corners,axis=0)+40.)
                center=(lo+hi)*.5
                side=max(408.,np.max(hi-lo)*1.10)
            else:
                center=target
                side=max(520.,np.max(np.ptp(f.corners,axis=0))*1.5)
        elif w.ns-self.seen<350_000_000:return self.packet(overlay,include_detail)
        else:
            center=np.array([930.,477.])
            side=510. if shot.held is not None or shot.sleeve is not None else 925.
            if side==510.:self.seen=w.ns
        offset=center-self.center
        if np.linalg.norm(offset)>8.:
            self.center+=offset*(.82 if np.linalg.norm(offset)>220 else .26)
        if abs(side-self.side)>18.:self.side+=.24*(min(side,1056.)-self.side)
        return self.packet(overlay,include_detail)

    def packet(self,image,include_detail=True):
        def bounds(w,h):
            x,y=np.clip(np.rint(self.center-[w/2,h/2]),[0,0],[1920-w,1080-h]).astype(int)
            return (x,y,w,h)
        def normal(row):return [round(float(k)/n,7) for k,n in zip(row,(1920,1080,1920,1080))]
        a=bounds(round(self.side),round(self.side))
        # WristCloseup can crop the native frame directly on the display.
        if not include_detail:return dict(wristROI=normal(a))
        # Also cover the expanded single-camera pane without using the
        # thumbnail stream (which may contain the full-view inset).
        width,height=min(1920,round(2.65*self.side)),min(1080,round(1.32*self.side))
        b=bounds(width,height)
        x,y,w,h=b
        part=image[y:y+h,x:x+w]
        if max(w,h)>1280:
            scale=1280./max(w,h)
            part=cv.resize(part,(round(w*scale),round(h*scale)),interpolation=cv.INTER_AREA)
        return dict(wristROI=normal(a),wristDetailBounds=normal(b),wristDetail=part)

