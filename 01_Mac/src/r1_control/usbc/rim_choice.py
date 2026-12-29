"""Choose a contemporaneous port observation without averaging two frames.

Only the outside contour from a *previously aligned* approach can replace
a hidden marker pair. Its shoulder is measured afresh. No generated edge
pixel is relabelled as an observed dot, and no world point alone is enough.
"""
from __future__ import annotations
from copy import copy
from collections import deque
from dataclasses import dataclass,replace
import math
import numpy as np
from .alignment import axes
from .geometry_usb import delta,edge_target,project
from .housing_model import HousingReference
from .seating import contact
from .vision import Face

@dataclass(frozen=True)
class PortView:
    stamp:int
    shot:object
    target:object
    source:str
    score:float
    sigma:float
    support:int

def blocked(shot):
    s=getattr(shot,'seat',None)
    return bool(s is not None and s.obstructed)

def direct_score(t,f,prior):
    if t is None or f is None:return 0.
    marks=int(getattr(f,'measured_marks',0))
    if marks<2 or getattr(f,'recenter_only',False):return 0.
    confidence=float(getattr(f,'confidence',.6));size=float(getattr(f,'radius',0.))
    if not np.isfinite([confidence,size]).all():return 0.
    score=.79+.10*min(1.,max(0.,confidence))+.085*int(marks==4)-.10*min(1.,size)
    if prior is not None:
        # A gross depth jump from two dots is a less reliable exposure.
        # This term is about consistency with the prior measured object,
        # never proximity to the desired tip or a centred solution.
        n=axes(prior)[:,2]
        dz=abs((t.xyz-prior.xyz)@n)
        score-=min(.36,max(0.,dz-.25)*.54)
        score-=min(.25,max(0.,abs(delta(t.angle,prior.angle))-.015)*5.)
    return float(min(.99,max(.05,score)))

def choose_source(direct,housing,previous):
    if direct<=0:return 'housing' if housing>0 else 'none'
    if housing<=0:return 'marks'
    # Hysteresis prevents a one-frame flip on minute score differences.
    return 'housing' if housing>direct+(-.035 if previous=='housing' else .055) else 'marks'

class PairDatum:
    """Same-exposure shell-to-marker translation in the port plane only."""
    def __init__(self):
        self.pairs=deque(maxlen=5)
        self.offset=None
        self.when=0

    def pair(self,t,shell,stamp):
        if self.offset is not None:return
        basis=axes(shell)
        delta=basis.T@(t.xyz-shell.xyz)
        if (not np.isfinite(delta).all() or abs(delta[2])>.35
            or np.linalg.norm(delta[:2])>.65 or basis[:,2]@axes(t)[:,2]<.9995
            or basis[:,0]@axes(t)[:,0]<.9995):
            self.pairs.clear()
            return
        if self.pairs and not 0<stamp-self.pairs[-1][0]<120_000_000:self.pairs.clear()
        self.pairs.append((stamp,delta[:2]))
        if len(self.pairs)>=3:
            offsets=np.array([p for _,p in self.pairs])
            if np.linalg.norm(np.ptp(offsets,axis=0))<.14:
                self.offset=np.median(offsets,axis=0)
                self.when=stamp

    def align(self,backup):
        if self.offset is None:return backup
        old=backup.target
        points=old.points.copy()
        # Pose origin only. Never move the contour, marks, depth or contact ROI.
        points[-1]+=axes(old)[:,:2]@self.offset
        new=copy(old)
        new.points=points;new.xyz=points[-1]
        return replace(backup,target=new)

class PortLock:
    def __init__(self):
        self.shell=HousingReference()
        self.clear()

    def clear(self):
        self.shell.clear()
        self.datum=PairDatum()
        self.armed=0;self.arm_mark=None
        self.choice=None;self.last=None
        self.reported=None;self.last_log=0
        self.camera=None;self.arm_generation=None
        self.last_stamp=0
        self.last_shell=0
        self.free_reference=False
        self.shell_count=0

    def capture(self,shot,q,face,cfg,now):
        f=getattr(shot,'face',None)
        if (not f or getattr(f,'measured_marks',0)<2 or f.edge is None or
            getattr(f,'recenter_only',False) or blocked(shot) or not shot.seat
            or shot.seat.hidden or shot.seat.entering or shot.seat.seated
            or shot.seat.stamp!=shot.wrist.ns):return False
        if self.shell.arm(shot,q,face,cfg,now):
            self.datum=PairDatum()
            self.armed=shot.wrist.ns;self.arm_mark=face
            self.camera=shot.cam;self.arm_generation=getattr(shot.wrist,'generation',0)
            self.choice=None;self.last=None
            self.last_stamp=self.armed
            return True
        return False

    def remember(self,job,shot,q,target,now):
        # Bind the confirmed port to the observed housing BEFORE engagement.
        # A housing-only observation can never refresh its own anchor.
        w=shot.wrist
        if (not job.free_observation() or not job.edge_mode
            or shot.cam is not job.d.cam or target is None
            or getattr(shot.face,'housing',None) is not None
            or getattr(shot,'contact_occluded',False) or not shot.seat
            or not 0<=now-w.ns<160_000_000):return
        if (self.free_reference and 0<w.ns-self.armed<1_800_000_000
            and np.linalg.norm(target.xyz-self.arm_mark.xyz)<.55):return
        from .geometry_usb import tip_pose
        if not 2.4<(tip_pose(q,job.cfg)[0]-target.xyz)@axes(target)[:,2]<18.:return
        if self.capture(shot,q,target,job.cfg,now):
            self.free_reference=True
            job.log('preentry_edge_anchor',stamp=w.ns,center=target.xyz)

    def evaluate(self,job,shot,q,now):
        frame=shot.wrist;stamp=frame.ns
        if (q is None or shot.cam is not job.d.cam or not 0<=now-stamp<180_000_000
            or not 0<=frame.age<.18 or blocked(shot) or getattr(shot,'contact_occluded',False)
            or not np.isfinite(q).all()):
            self.choice=None
            return shot
        if stamp==self.last_stamp:
            return self.choice.shot if self.choice is not None else shot
        if stamp<self.last_stamp:return shot
        self.last_stamp=stamp
        f=shot.face;cfg=job.cfg
        reference=job.baseline if job.baseline is not None else getattr(job,'partial_baseline',None)
        active=(reference is not None and (job.engaged or job.contact_sent)
                and not getattr(job,'recovering',False) and not job.finishing)
        free=bool(not active and self.free_reference and cfg.get('_servo_entry')
            and job.free_observation() and job.near and not job.crossed_rim
            and not job.axial_latched and job.target is not None
            and self.camera is shot.cam and self.arm_generation==getattr(frame,'generation',0)
            and not getattr(shot,'contact_occluded',False)
            and 0<now-self.armed<3_000_000_000)
        if (free and self.datum.offset is not None
            and getattr(f,'measured_marks',0)>=2 and getattr(f,'edge',None) is not None):
            self.choice=None
            return shot
        if not active and not free:
            self.choice=None
            return shot
        direct=None
        if (f is not None and getattr(f,'edge',None) is not None and shot.seat is not None
            and shot.seat.stamp==stamp and not getattr(f,'recenter_only',False)):
            direct=edge_target(q,[f],frame.image.shape,cfg)
        prior=self.last.target if self.last is not None else self.arm_mark
        primary=direct_score(direct,f,prior)
        backup=None;score=0.;seat=None
        if (self.armed and self.camera is shot.cam and self.arm_generation==getattr(frame,'generation',0)
            and 0<now-self.armed<3_000_000_000 and (primary<.82 or self.last is None or getattr(f,'measured_marks',0)==2 or
              self.last.source=='housing' or getattr(f,'measured_marks',0)<2)
            and getattr(shot,'sleeve',None) is not None and shot.sleeve.shoulder_observed
            and shot.sleeve.confidence>=.65 and not getattr(shot.sleeve,'bright_transition',False)):
            backup=self.shell.estimate(shot,q,cfg,now)
            if backup and backup.stamp_ns==stamp:
                seat=contact(frame.image,backup.edge_px,stamp,sleeve=shot.sleeve)
                confidence=backup.confidence
                if (seat is not None and not seat.obstructed and
                        np.isfinite([confidence,backup.sigma_mm,backup.span_px]).all()
                        and confidence>=.75 and 0<backup.sigma_mm<=.28 and backup.support>=48
                        and 115.<backup.span_px<230.):
                    score=confidence-.22*max(0.,backup.sigma_mm-.14)
        source=choose_source(primary,score,self.last.source if self.last else None)
        if cfg.get('_servo_entry'):
            # Prefer a directly observed stable pair over a higher outline
            # score. Learn only in the free approach; freeze at the rim.
            if primary>=.80 and score>0 and not job.contact_sent and not getattr(job,'crossed_rim',False):
                from .geometry_usb import tip_pose
                tip,_=tip_pose(q,cfg)
                if ((tip-direct.xyz)@axes(direct)[:,2]>2.4 and not seat.hidden
                    and not seat.entering and not shot.seat.entering and not shot.seat.hidden
                    and hasattr(direct,'registration_mm')==hasattr(backup.target,'registration_mm')):
                    self.datum.pair(direct,backup.target,stamp)
            if primary>=.80:source='marks'
            if source=='housing' and score>0:
                backup=self.datum.align(backup)
        if source=='housing':
            self.shell_count=self.shell_count+1 if 0<stamp-self.last_shell<=130_000_000 else 1
            self.last_shell=stamp
            # The shell can bridge an already aligned approach but a single
            # isolated match cannot overrule an available measured pair.
            if self.shell_count<2 and primary>0:source='marks'
        else:self.shell_count=0
        if source=='marks':
            self.choice=PortView(stamp,shot,direct,source,primary,.12,int(f.measured_marks))
        elif source=='housing':
            target=backup.target
            if free and (self.shell_count<2 or seat.obstructed or seat.seated or seat.entering
                or np.linalg.norm(target.xyz-self.arm_mark.xyz)>.85
                or axes(target)[:,2]@axes(self.arm_mark)[:,2]<.9995):
                self.choice=None
                return shot
            pixels=project(q,target.points,frame.image.shape)
            if pixels is None or not np.isfinite(pixels).all():
                self.choice=None;return shot
            # The original snapshot stays immutable for UI and training.
            # This task-only face carries zero measured dots.
            face=Face(pixels[:4],pixels[-1],False,1.-score,edge=backup.edge_px,
                      inferred=True,confidence=score,radius=backup.sigma_mm,measured_marks=0)
            face.housing=backup
            local=copy(shot)
            local.face=face;local.seat=replace(seat,source='housing')
            self.choice=PortView(stamp,local,target,source,score,backup.sigma_mm,backup.support)
        else:
            self.choice=None;return shot
        self.last=self.choice
        if source!=self.reported or (source=='housing' and stamp-self.last_log>150_000_000):
            job.log('port_source',stamp=stamp,source=source,score=self.choice.score,
                    direct=primary,outline=score,datum_mm=self.datum.offset,sigma_mm=self.choice.sigma,
                    support=self.choice.support,span_px=self.choice.shot.seat.span,
                    area_px=backup.area_px if backup is not None else None)
            self.reported=source;self.last_log=stamp
        return self.choice.shot

def current_shot(job,raw):
    lock=getattr(job,'port_lock',None)
    if lock is None or not raw or not getattr(raw,'wrist',None):return raw
    choice=lock.choice
    if (choice and choice.stamp==raw.wrist.ns and raw.wrist is choice.shot.wrist and
        raw.cam is choice.shot.cam and not blocked(raw)):
        return choice.shot
    return raw

