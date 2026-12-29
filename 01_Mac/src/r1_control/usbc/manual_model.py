"""Read-only, low-rate manual view. No motion or decision calls.

Uses an isolated FK workspace owned by Overview and current wrist pixels.
A heartbeat is never treated as synchronized high-rate servo feedback.
"""
from dataclasses import replace
import numpy as np
import wrist
from .world_model import WorldTrack, matched_sample
from .geometry_usb import Target,tool_offset
from .plane import near_plane
from .grasp_reference import landmarks,predict

class GuideView:
    def __init__(self):
        self.track=WorldTrack()
        self.last=None
        self.hand=None
        self.opening=None

    def sample(self,shot,arm,view):
        w=shot.wrist
        f=getattr(shot,'face',None)
        if (not getattr(arm,'manual_view',False) or not w or not 0<=w.age<.24
            or abs(arm.stamp-w.ns)>285_000_000 or not 0<=arm.opening<.375
            or not f or getattr(f,'edge',None) is None or getattr(f,'recenter_only',False)
            or getattr(shot,'contact_occluded',False) or getattr(shot,'occupied',False)
            or getattr(f,'measured_marks',0)<2 or getattr(f,'housing',None) is not None
            or not shot.seat or shot.seat.stamp!=w.ns or shot.seat.obstructed
            or getattr(w.image,'shape',None)!=(1080,1920,3)):
            return None
        if self.last and self.last.stamp==w.ns:return self.last
        if self.opening is not None and abs(arm.opening-self.opening)>.012:
            self.track=WorldTrack();self.hand=None
        self.opening=arm.opening
        sl=getattr(shot,'sleeve',None)
        pts=landmarks(sl)
        h=predict(pts,w.ns) if pts is not None else None
        if h is None:
            if self.hand is None or not 0<w.ns-self.hand.stamp<280_000_000:return None
            h=self.hand
        else:self.hand=h
        _,origin,rot,_=view.links(arm.q)
        if rot[2,0]>-.965:return None
        tool=np.eye(4);tool[:3,:3]=rot;tool[:3,3]=origin+143.3*rot[:,0]
        C=tool@wrist.A
        K=wrist.K.copy();K[:2]*=3.
        edge=np.asarray(f.edge,float)
        if edge.shape!=(2,2) or not np.isfinite(edge).all():return None
        cfg=dict(view.cfg,tip_mm=h.xyz[0],tip_side_mm=h.xyz[1],tip_cross_mm=h.xyz[2])
        if sl and sl.confidence>=.68 and abs(sl.tilt_deg)<5.:cfg['_plug_tilt_deg']=float(sl.tilt_deg)
        points=near_plane(C,K,wrist.D,edge,cfg,np.array([0.,0.,1.]))
        if points is None:return None
        p=tool[:3,3]+rot@tool_offset(cfg)
        sample=matched_sample(shot,arm.q,Target(points,False),p,rot,cfg)
        if sample is None or sample.distance>50:return None
        current=self.track.push(sample.target)
        if current is None:return None
        self.last=replace(sample,target=replace(current,source='guide'),estimated=True)
        return self.last
