"""Local pad registration. A cached template is never a current corner."""
from collections import deque
from dataclasses import replace
import numpy as np
import cv2 as cv

class FingerLock:
    def __init__(self):
        self.key=None;self.last=0;self.templates=None
        self.hits=deque(maxlen=3)
        self.misses=0
    def clear(self):
        self.templates=None;self.hits.clear();self.misses=0
    @staticmethod
    def patch(im,point,side,extra):
        x,y=np.rint(point).astype(int)
        x+=side*3
        tile=im[y-21-extra:y+13+extra,x-24-extra:x+25+extra]
        if tile.shape!=(34+2*extra,49+2*extra,3):return None
        gray=cv.cvtColor(tile,cv.COLOR_BGR2GRAY)
        if gray.std()<24:return None
        return gray
    def measure(self,cam,w,s):
        if s is None or not hasattr(s,'jaw_confidence') or w.image.shape!=(1080,1920,3):return s
        key=(id(cam),getattr(w,'generation',0))
        if key!=self.key or not 0<w.ns-self.last<260_000_000:
            self.clear();self.key=key
        self.last=w.ns
        if not 0<=w.age<.2:return s
        raw=None
        if s.jaw_confidence>=.67 and s.jaw_left_px is not None and s.jaw_right_px is not None:
            raw=np.asarray([s.jaw_left_px,s.jaw_right_px],float)
        if self.templates is None:
            if raw is None:return s
            self.hits.append(raw)
            if len(self.hits)<3 or np.max(np.ptp(self.hits,axis=0))>2.:return s
            templates=[self.patch(w.image,p,k,0) for p,k in zip(raw,(-1,1))]
            if any(x is None for x in templates):return s
            self.templates=templates
            self.anchors=raw.copy()
            return s
        found=[]
        for pos,ref,k in zip(self.anchors,self.templates,(-1,1)):
            tile=self.patch(w.image,pos,k,10)
            if tile is None:break
            field=cv.matchTemplate(tile,ref,cv.TM_CCOEFF_NORMED)
            _,score,_,(x,y)=cv.minMaxLoc(field)
            if score<.89 or not (0<x<20 and 0<y<20):break
            # Both transverse and vertical edge curvature must locate the corner.
            left,right=field[y,x-1],field[y,x+1]
            top,bottom=field[y-1,x],field[y+1,x]
            dx=2*score-left-right;dy=2*score-top-bottom
            if min(dx,dy)<.001:break
            sub=np.clip([.5*(right-left)/dx,.5*(bottom-top)/dy],-.5,.5)
            found.append(pos+[x-10,y-10]+sub)
        points=np.array(found)
        if (len(found)!=2 or np.linalg.norm((points-self.anchors)[0]-(points-self.anchors)[1])>2.4
            or (raw is not None and np.max(np.linalg.norm(raw-points,axis=1))>2.8)):
            self.misses+=1
            if self.misses>=4:self.clear()
            return s
        self.misses=0
        if abs(points[1,1]-points[0,1])>6 or not 88<points[1,0]-points[0,0]<119:return s
        return replace(s,jaw_center_px=points.mean(0),jaw_left_px=points[0],jaw_right_px=points[1],
                       jaw_confidence=min(.84,score-.13))
