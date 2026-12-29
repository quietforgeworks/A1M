"""Optical/encoder evidence of plug immersion. No motion or release authority.

All vectors are in the calibrated world frame (mm). A positive depth is
inside the current rim, capped at the original rim. The optical estimate
uses the visible sleeve and paired marks, never the reported lip location.
"""
from __future__ import annotations

from collections import deque
from dataclasses import asdict,dataclass
from types import SimpleNamespace
import math
import numpy as np

from .alignment import axes,errors
from .coupled import tangent
from .geometry_usb import delta,project,tip_pose
from .seating import expected_pair


@dataclass(frozen=True)
class Immersion:
    phase:str='unknown'
    depth_mm:float|None=None
    confidence:float=0.
    conflict:bool=False
    evidence:str=''
    stamp_ns:int=0
    remaining_mm:float|None=None
    optical_mm:float|None=None
    lateral_mm:float|None=None
    common_mm:float=0.
    metal_px:float|None=None
    shortened:bool=False
    tip_suspect:bool=False
    supported:bool=False
    recovered_pair:bool=False

    def as_dict(self):
        return asdict(self)


@dataclass(frozen=True)
class _View:
    stamp:int
    tip:np.ndarray
    rim:np.ndarray
    normal:np.ndarray
    angle:float
    depth:float
    optical:float
    span_bias:float
    side_bias:float
    metal:float|None
    quality:float
    seat:object
    aligned:bool
    claimed_lip:bool


def _measure(shot,q,target,cfg,tip,rotation,goal):
    """Reject inferred edges and unmatched timestamps before using the model."""
    wrist=shot.wrist
    seat=getattr(shot,'seat',None)
    face=getattr(shot,'face',None)
    if (seat is None or seat.stamp!=wrist.ns or seat.obstructed
        or target is None or getattr(target,'recenter_only',False)
        or not face or getattr(face,'recenter_only',False)
        or (getattr(face,'measured_marks',0)<2 and getattr(face,'housing',None) is None)
        or getattr(face,'edge',None) is None):
        return None
    quality=getattr(seat,'sleeve_quality',None)
    shoulder=getattr(shot,'sleeve',None)
    if (quality is None or not .65<=quality<=1. or
        (shoulder is not None and (not shoulder.shoulder_observed or
        getattr(shoulder,'bright_transition',False)))):return None
    metal=seat.visible_metal_px
    if metal is not None and not 0.<metal<55.:return None
    if not (np.isfinite([seat.center,seat.shoulder,seat.span,seat.side,
                         seat.separation,seat.shadow]).all() and 115.<seat.span<230.):return None
    q=np.asarray(q,float);tip=np.asarray(tip,float);rotation=np.asarray(rotation,float)
    pair=np.asarray(face.edge,float)
    if (q.shape!=(7,) or tip.shape!=(3,) or rotation.shape!=(3,3) or pair.shape!=(2,2)
        or not all(np.isfinite(a).all() for a in (q,tip,rotation,pair))
        or abs(float(np.linalg.norm(pair[1]-pair[0]))-seat.span)>1.):return None
    a,b=pair[np.argsort(pair[:,0])]
    u=(b-a)/seat.span
    shoulder_xy=np.array([seat.center,seat.shoulder])
    rel=((a+b)*.5-shoulder_xy)/seat.span
    if (abs(rel@u-seat.side)>.008 or abs(rel@[-u[1],u[0]]-seat.separation)>.008
        or (shoulder is not None and np.linalg.norm(shoulder_xy-shoulder.shoulder)>4.5)):
        return None
    # This rejects a stale pose paired with a recent or different face. Only
    # the observed pair is used; no vote comes from extrapolated far corners.
    corners=np.asarray(getattr(target,'points',None),float)
    if corners.shape!=(5,3) or not np.isfinite(corners).all():return None
    image=getattr(wrist,'image',None)
    if image is None or image.shape[:2]!=(1080,1920):return None
    uv=project(q,corners[:4],image.shape)
    if uv is None or not np.isfinite(uv).all():return None
    lower=uv[:2] if uv[:2,1].sum()>uv[2:,1].sum() else uv[2:]
    if np.max(np.linalg.norm(lower[np.argsort(lower[:,0])]-pair[np.argsort(pair[:,0])],axis=1))>2.5:
        return None
    raw,R=tip_pose(q,cfg)
    if np.linalg.norm(R-rotation)>.006:return None
    slip=R.T@(tip-raw)
    if abs(slip[0])>1.61 or abs(slip[1])>.71 or abs(slip[2])>.15:return None
    # tip already contains the measured grip displacement. Apply the same
    # displacement exactly once to the optical model, never to the trajectory.
    local=dict(cfg,tip_mm=cfg['tip_mm']+slip[0],tip_side_mm=cfg['tip_side_mm']+slip[1])
    outside=expected_pair(local,0.,shoulder_xy)
    full=expected_pair(local,goal,shoulder_xy)
    if outside is None or full is None or outside[3]-full[3]<.08:return None
    optical=goal*(outside[3]-seat.separation)/(outside[3]-full[3])
    a,b,g,yaw,tilt=errors(target,tip,rotation,cfg)
    if not np.isfinite([a,b,g,yaw,tilt,optical]).all() or not -8.<g<10.:return None
    nominal=expected_pair(local,-g,shoulder_xy)
    if nominal is None:return None
    aligned=bool(math.hypot(a,b)<=min(.50,cfg.get('trial_entry_mm',.5)) and abs(yaw)<=math.radians(1.1)
                 and tilt<=math.radians(1.1))
    return _View(int(wrist.ns),tip.copy(),target.xyz.copy(),axes(target)[:,2].copy(),
                 float(target.angle),float(-g),float(optical),float(seat.span-nominal[1]),
                 float(seat.side-nominal[2]),float(metal) if metal is not None else None,
                 float(quality),seat,aligned,getattr(shot,'held',None) is not None)


class ImmersionTracker:
    """A one-stroke observer. The contact controller owns all decisions."""
    def __init__(self):
        self.clear()

    def clear(self):
        self._camera=None
        self._generation=None
        self._stamp=0
        self._last_pair=None
        self._paired_at=0
        self._free=deque(maxlen=3)
        self._middle=deque(maxlen=8)
        self.shaft=deque(maxlen=48)
        self.lip_transition=deque(maxlen=12)
        self._recent=deque(maxlen=3)
        self._base=None
        self._peak=None
        self._shortened=False
        self._blocked=''
        self._lifted=False
        self._reason=''
        self._count=0
        self.state=Immersion()

    def _interrupt(self):
        self._free.clear();self._middle.clear();self._recent.clear()
        self.lip_transition.clear()
        self._reason='';self._count=0

    def _arm(self,view):
        if (not view.aligned or view.depth>-.15 or view.metal is None or view.metal<18.
            or view.seat.hidden or view.seat.entering or view.seat.shadow<=.10):
            self._free.clear()
            return
        if self._free:
            last=self._free[-1]
            if (np.linalg.norm(view.rim-last.rim)>.60 or abs(delta(view.angle,last.angle))>.02
                or np.linalg.norm(tangent(view.tip-last.tip,last.normal))>.35
                or abs(view.metal-last.metal)>3.):self._free.clear()
        self._free.append(view)
        if len(self._free)<3 or view.stamp-self._free[0].stamp>350_000_000:return
        # Freeze the latest actual rim and a robust same-grasp optical offset.
        self._base=view
        self.shaft.clear()
        self.lip_transition.clear()
        self._metal=float(np.median([v.metal for v in self._free]))
        self._optical_offset=float(np.median([v.optical-v.depth for v in self._free]))
        self._peak=None
        self._shortened=False
        self._middle.clear();self._recent.clear()

    def _result(self,stamp,phase,evidence,**data):
        self.state=Immersion(phase=phase,stamp_ns=stamp,evidence=evidence,
                             recovered_pair=self._recovered,**data)
        return self.state

    def _observe_pair(self,shot,q,cfg):
        """Search locally only. Never write a substitute into the live tracker.

        The projection specifies where to look, not where the marks are.
        tracked_edge requires two distinct contrast islands with individually
        measured centres and consistent separation on the current image.
        """
        from .edge import tracked_edge
        from .vision import Face,classify_face,skin_on_target
        from .geometry_usb import edge_target
        from .seating import contact
        sleeve=getattr(shot,'sleeve',None)
        frame=shot.wrist;im=getattr(frame,'image',None)
        if (self._last_pair is None or not 0<frame.ns-self._paired_at<=180_000_000
            or im is None or im.shape!=(1080,1920,3) or q is None
            or np.shape(q)!=(7,) or not np.isfinite(q).all()
            or sleeve is None or not sleeve.shoulder_observed
            or sleeve.confidence<.70 or getattr(sleeve,'bright_transition',False)
            or getattr(shot,'seat',None) is not None
            or getattr(getattr(shot,'face',None),'recenter_only',False)):return None
        guess=self._last_pair.predict(q,im.shape)
        if guess is None:return None
        obs=tracked_edge(im,guess,Face)
        if obs is None or obs.edge is None:return None
        obs=classify_face(obs,im.shape)
        if not obs or obs.recenter_only or obs.measured_marks<2:return None
        x,y=np.rint(obs.center).astype(int)
        if skin_on_target(im[max(y-18,0):y+19,max(x-25,0):x+26]):return None
        measured=contact(im,obs.edge,frame.ns,sleeve=sleeve)
        if measured is None or measured.obstructed:return None
        face=edge_target(q,[obs],im.shape,cfg)
        if face is None:return None
        return SimpleNamespace(wrist=frame,seat=measured,sleeve=sleeve,face=obs,
                               held=getattr(shot,'held',None)),face

    def update(self,shot,q_deg,target,cfg,now_ns,*,tip,rotation,engaged=False,contact=False):
        wrist=getattr(shot,'wrist',None)
        stamp=int(getattr(wrist,'ns',0) or 0)
        camera=getattr(shot,'cam',None)
        generation=getattr(wrist,'generation',None)
        if (stamp<=0 or not 0<=now_ns-stamp<250_000_000
            or not 0<=getattr(wrist,'age',0.)<.25):
            return Immersion('unknown',stamp_ns=stamp,evidence='拍摄时间失效')
        if self._stamp and (self._camera is not camera or self._generation!=generation):
            self.clear()
        if stamp<self._stamp:return Immersion('unknown',stamp_ns=stamp,evidence='乱序曝光')
        if stamp==self._stamp:return self.state
        # A frame may arrive just before the next encoder sample. Let a
        # subsequent poll pair this exact exposure once the sample arrives.
        if q_deg is None or tip is None or rotation is None:
            return Immersion('unknown',stamp_ns=stamp,evidence='等待曝光对应的实测位姿')
        if self._stamp and stamp-self._stamp>180_000_000:self._interrupt()
        self._stamp=stamp;self._camera=camera;self._generation=generation
        self._recovered=False
        active=bool(engaged or contact)
        goal=float(cfg['seat_depth_mm'])
        if not math.isfinite(goal) or goal<=0:return self._result(stamp,'unknown','无效的行程参考')
        if self._paired_at and stamp-self._paired_at>550_000_000:
            self._base=None;self._shortened=False;self._last_pair=None
            self._interrupt()
        if (active and self._base is not None and target is None
            and getattr(getattr(shot,'face',None),'edge',None) is None):
            found=self._observe_pair(shot,q_deg,cfg)
            if found is not None:
                shot,target=found
                self._recovered=True
        if target is not None and cfg.get('_rim_anchor') is not None:
            from .shell_model import registered
            target=registered(target,cfg)
        v=_measure(shot,q_deg,target,cfg,tip,rotation,goal)
        if v is None:
            self._interrupt()
            return self._result(stamp,'occluded' if active else 'unknown',
                                '缺少同步肩部或实测端面，保持上一孔轴',
                                conflict=bool(self._blocked))
        self._last_pair=target
        self._paired_at=stamp
        if active and self._blocked:
            return self._result(stamp,'conflict',self._blocked,conflict=True,metal_px=v.metal)
        if active and self._lifted:
            return self._result(stamp,'lifted','回升后须重新建立外露基准',metal_px=v.metal)
        if not active:
            if self._base is not None and (np.linalg.norm(v.rim-self._base.rim)>.75
                or abs(delta(v.angle,self._base.angle))>.035):
                self._base=None;self._interrupt()
            self._arm(v)
        elif self._base is None:self._arm(v)
        base=self._base
        if base is None:
            exposed=v.metal is not None and v.depth<0. and not v.seat.hidden
            return self._result(stamp,'exposed' if exposed else 'unknown','外露参照尚未建立',
                                metal_px=v.metal,confidence=.25 if exposed else 0.)
        if not active:
            return self._result(stamp,'exposed' if v.metal is not None and v.depth<0. else 'unknown',
                                '接近中，未开始推进',metal_px=v.metal,
                                depth_mm=v.depth if v.depth<0. else None,confidence=.60 if v.aligned else .20)
        return self._progress(v,base,goal)

    def _progress(self,v,base,goal):
        n=base.normal
        shift=v.rim-base.rim
        tip_advance=v.tip-base.tip
        lateral=float(np.linalg.norm(tangent(tip_advance-shift,n)))
        common=float(np.linalg.norm(tangent(shift,n)))
        # Never count displacement of the charger as additional penetration.
        depth=min(float((base.rim-v.tip)@n),float((v.rim-v.tip)@n))
        optical=v.optical-self._optical_offset
        optical_error=abs(optical-float((v.rim-v.tip)@n))
        metal=v.metal
        reason=''
        # A detected change while both tip and reference are still above
        # the face is not a latched post-insertion fault. Entry is checked
        # separately on every exposure and against current encoder feedback.
        if depth<-.25:
            # Preserve a clip-local estimate of the end-detector transition
            # BEFORE reaching the plane. A stationary metal part cannot
            # physically lengthen as it approaches a dark aperture.
            if (-1.85<depth and v.aligned and metal is not None and 24.<=metal<=44.
                and v.quality>=.80 and v.seat.source=='marks' and not v.seat.hidden
                and not v.seat.obstructed and not v.seat.entering and lateral<.16
                and common<.20 and optical_error<.22 and abs(float(shift@n))<.25):
                self.lip_transition.append((v.stamp,depth,metal,self._metal))
            self._reason='';self._count=0
            return self._result(v.stamp,'exposed' if metal is not None else 'occluded',
                    '尖端仍在端面外，按当前轴距继续判断',depth_mm=depth,
                    optical_mm=optical,lateral_mm=lateral,metal_px=metal,confidence=.55)
        if common>5. or lateral>.55:reason='线头与端面相对侧移'
        elif abs(float(shift@n))>.85:reason='充电器沿轴移动'
        elif (abs(delta(v.angle,base.angle))>.055 or n@v.normal<math.cos(.055)):
            reason='端面方向变化'
        elif (metal is not None and depth>1.6 and metal>=.90*self._metal):
            reason='外露金属未随推进缩短'
        elif optical_error>.95 or abs(v.side_bias-base.side_bias)>.045:
            reason='肩部与夹持位移不一致'
        if reason:
            self._count=self._count+1 if self._reason==reason else 1
            self._reason=reason
            self._middle.clear();self._recent.clear()
            if self._count>=3:self._blocked=reason
        else:self._count=0;self._reason=''
        data=dict(depth_mm=depth,remaining_mm=max(0.,goal-depth),optical_mm=optical,
                  lateral_mm=lateral,metal_px=metal,shortened=self._shortened,
                  common_mm=common if lateral<=.55 and common<=5. else 0.,
                  tip_suspect=bool(v.claimed_lip and v.seat.hidden and metal is None and depth>.25))
        if reason or self._blocked:
            return self._result(v.stamp,'conflict' if self._blocked else 'unknown',
                                self._blocked or reason,conflict=bool(self._blocked),**data)
        # A reversal must be visible in both the encoder and optical signals.
        if self._peak is not None:
            high,prior=self._peak
            if (high>.4 and high-depth>.45 and float((v.tip-prior.tip)@n)>.35
                    and prior.optical-v.optical>.35):
                self._lifted=True
        if self._lifted:
            return self._result(v.stamp,'lifted','实测尖端回升，肩部相对端面退离',**data)
        if (not v.aligned or optical_error>.65 or abs(v.span_bias-base.span_bias)>2.2
            or abs(v.side_bias-base.side_bias)>.025 or lateral>.55
            or abs(float(shift@n))>=.75 or abs(delta(v.angle,base.angle))>math.radians(1.1)
            or n@v.normal<math.cos(math.radians(1.1))):
            self._recent.clear();self._middle.clear()
            return self._result(v.stamp,'unknown','实际孔轴与肩部尚未一致',**data)
        if self._peak is None or depth>self._peak[0]:self._peak=(depth,v)
        quality=min(v.quality,base.quality)*max(.5,1.-optical_error*.4)
        if depth<=.25:
            self._middle.clear();self._recent.clear()
            if metal is None or v.seat.hidden:
                return self._result(v.stamp,'occluded','入口前金属不可见，不能推断啮合',**data)
            return self._result(v.stamp,'exposed','实测尖端尚未越过孔口',confidence=quality,**data)
        if metal is not None:
            ratio=metal/self._metal
            if (not v.seat.hidden and not v.seat.obstructed and
                    v.quality>=.70 and v.seat.source=='marks' and .25<ratio<.94 and .5<depth<4.6):
                # Keep paired, genuinely exposed metal readings. Unlike a
                # current shoulder, these preserve the point of first entry.
                self.shaft.append((v.stamp,depth,metal,self._metal))
            if (not v.seat.hidden and .10<=ratio<.98 and
                abs(ratio-(1.-depth/goal))<.25 and
                base.seat.separation-v.seat.separation>.016
                and v.seat.span-base.seat.span>.50):
                self._middle.append((v.stamp,depth,metal))
                if len(self._middle)>=3:
                    good=list(self._middle)
                    span=good[-1][1]-good[0][1]
                    drop=good[0][2]-good[-1][2]
                    if (span>.32 and drop>=2. and self._metal-metal>=3.
                        and all(b[1]>=a[1]-.10 and b[2]<=a[2]+2.
                                for a,b in zip(good,good[1:]))):
                        self._shortened=True
            else:self._middle.clear()
        data['shortened']=self._shortened
        if not self._shortened:
            return self._result(v.stamp,'occluded' if metal is None else 'unknown',
                                '等待行程与真实金属缩短同时出现',confidence=.25*quality,**data)
        self._recent.append((v.stamp,depth,optical,v.seat,v.claimed_lip))
        if metal is not None:
            return self._result(v.stamp,'entering','实测孔轴前进且外露金属逐帧缩短',
                                confidence=.85*quality,supported=True,**data)
        from .overlap import short_seam
        def terminal(s,d,o):
            if s.hidden:return True
            return (short_seam(s) and len(self.shaft)>=6 and
                    (goal-.21<=d<=goal+.10 and goal-.22<=o<=goal+.22 or
                     len(self.shaft)>=10 and goal-.25<=d<=goal+.10 and goal-.26<=o<=goal+.22
                     and abs(d-o)<.06 and self.shaft[0][2]-self.shaft[-1][2]>=6.))
        if not terminal(v.seat,depth,optical) or depth<.40*goal or optical<.40*goal:
            return self._result(v.stamp,'occluded','金属暂不可见，尚无可靠没入证据',
                                confidence=.35*quality,**data)
        near=(len(self._recent)==3 and v.stamp-self._recent[0][0]<250_000_000
              and all(goal-.65<=d<=goal+.12 and goal-.65<=o<=goal+.35
                      and terminal(s,d,o) and not lip and s.visible_metal_px is None and s.shadow<.10
                      for _,d,o,s,lip in self._recent))
        return self._result(v.stamp,'near_seat' if near else 'immersed',
                            '金属已没入，肩部与相对行程接近终点' if near else
                            '金属逐渐没入，跟踪肩部与相对行程',
                            confidence=(.95 if near else .85)*quality,supported=True,**data)
