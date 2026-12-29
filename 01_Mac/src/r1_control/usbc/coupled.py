"""During a captured axial stroke distinguish common motion from a true lateral error.

Compare the socket and plug in the same exposure. Only the common component
in the face plane may be subtracted. Never add depth or a lateral search.
"""
import math
from collections import deque
import numpy as np
from .geometry_usb import tip_pose,edge_target,delta
from .alignment import errors,axes

def tangent(vec,n):
    return vec-n*float(vec@n)

class MovingSocket:
    def __init__(self,job):
        self.base=job.baseline if getattr(job,'engaged',False) else getattr(job,'partial_baseline',None)
        self.good=deque(maxlen=3);self.last=-1;self.bad=0
        self.shift=None;self.now_ns=0
        self.active=False
        self.start=None
        self.reported=0.
        self.previous=None
        self._moved_in_air=None

    def observe(self,job,now_ns):
        from .insertion_guard import Blocked
        if self.base is None:return
        s=getattr(job.tr,'latest',None)
        lock=getattr(job,'port_lock',None)
        captured=bool(getattr(job,'axial_latched',False) and getattr(job,'crossed_rim',False))
        if (captured and lock is not None and s and s.cam is job.d.cam and s.wrist
            and not getattr(s,'contact_occluded',False) and 0<=now_ns-s.wrist.ns<130_000_000):
            # Use exactly the same exposure and shell choice as the visual
            # monitor. A previous shell prediction alone is never sufficient.
            pose=job.exposure_pose(s.wrist.ns)
            if pose is not None:s=lock.evaluate(job,s,pose,now_ns)
        choice=getattr(lock,'choice',None)
        housing=bool(captured and choice and choice.source=='housing'
            and choice.shot is s and choice.stamp==s.wrist.ns and lock.shell_count>=2
            and choice.support>=48 and choice.sigma<=.28 and choice.score>=.75)
        self.now_ns=now_ns
        if not s or not getattr(s,'wrist',None) or s.cam is not job.d.cam:
            self.good.clear();self.shift=None;return
        stamp=s.wrist.ns
        if (stamp<self.last or not 0<=now_ns-stamp<=130_000_000 or not s.live()
                or not s.face or s.face.edge is None or getattr(s.face,'recenter_only',False)
                or (getattr(s.face,'terminal_only',False) and not captured)
                or (getattr(s.face,'measured_marks',0)<2 and not housing)
                or not s.seat or s.seat.obstructed or s.seat.stamp!=stamp):
            self.good.clear();self.shift=None;return
        if stamp==self.last:return
        q=job.exposure_pose(stamp)
        if q is None:
            # An old shared displacement may no longer be subtracted once
            # the latest frame lacks a paired actuator measurement.
            self.good.clear();self.shift=None;return
        self.last=stamp
        p,r=tip_pose(q,job.cfg)
        face=edge_target(q,[s.face],s.wrist.image.shape,job.cfg)
        if face is None:
            self.good.clear();self.shift=None;return
        if job.cfg.get('_rim_anchor') is not None:
            from .shell_model import registered
            face=registered(face,job.cfg)
        from .mating import final_target
        face=final_target(job,face,stamp)
        raw=p
        p=job.corrected_tip(p,r)
        origin,_,port,angle,n=self.base
        offset=face.xyz-port
        tip=tangent(p-origin,n)
        move=tangent(offset,n)
        relative=tip-move
        err=float(np.linalg.norm(relative))
        size=float(np.linalg.norm(move))
        depth=min(float((face.xyz-p)@n),float((port-p)@n))
        da,db,_,yaw,tilt=errors(face,p,r,job.cfg)
        # In air, the entry permit uses the current radial error. A shift
        # between two permissible ends of the tolerance band is not slip.
        # The motor-side transverse and torque monitors remain independent.
        current_centered=math.hypot(da,db)<=min(.50,job.cfg.get('trial_entry_mm',.50))
        relative_loss=err>.85 and (depth>=-.20 or not current_centered)
        if (relative_loss or size>5. or abs(float(offset@n))>.85 or abs(delta(angle,face.angle))>.055):
            self.bad+=1
            self.good.clear();self.shift=None
            moved=False
            if size>22. and err>22. and np.linalg.norm(tip)<1. and not captured:
                from .scene_transfer import outside_shift
                moved=outside_shift(job,s,raw,p,face,port,n)
            previous=self._moved_in_air
            self._moved_in_air=(stamp,move.copy()) if moved else None
            if self.bad>=2:
                job.log('relative_offset',tip=tip,face=move,lateral=err,depth=depth)
                if (moved and previous is not None and 0<stamp-previous[0]<150_000_000
                        and np.linalg.norm(move-previous[1])<4.):
                    # Cancel the original axis immediately. Only fresh, stopped,
                    # independent views and an unloaded trace may permit a lift.
                    from .insertion_guard import EntryRecheck
                    exc=EntryRecheck("孔前目标已移位，撤销下探并重新观测")
                    exc.scene_recheck=True
                    raise exc
                raise Blocked("插头与孔口发生相对侧移")
            return
        self.bad=0
        self._moved_in_air=None
        # Once the tip is physically engaged, only compare measured relative
        # displacement; a moving charger is not a new XY command.
        inside=bool(getattr(job,'axial_latched',False) and depth>.25)
        centered=inside or (math.hypot(da,db)<=.50 and abs(yaw)<=math.radians(1.1))
        # After confirmed entry an off-centre sleeve is not a new XY
        # displacement. Compare against its measured same-grasp datum.
        side_ok=abs(s.seat.side)<.048
        if inside and captured and not side_ok:
            from .seating import expected_pair
            pair=expected_pair(job.cfg,depth,np.array([s.seat.center,s.seat.shoulder]))
            side_ok=bool(pair and abs(pair[1]-s.seat.span)<3. and abs(s.seat.side-pair[2])<.02
                         and abs(s.seat.side)<.068 and abs(s.seat.separation-pair[3])<.04)
        aligned=(centered
             and tilt<=math.radians(1.1) and abs(delta(angle,face.angle))<=math.radians(1.1)
             and axes(face)[:,2]@n>=math.cos(math.radians(1.1)) and abs(float(offset@n))<.75
             and err<.55 and side_ok and .395<=s.seat.separation<.82)
        ref=getattr(job,'stroke_reference',None)
        shortening=ref and (ref['ratio']-s.seat.separation>.016 and s.seat.span-ref['span']>.5)
        if not (aligned and depth>.25 and (shortening or s.seat.entering or s.seat.seated)
                and job.grip_ready()):
            self.good.clear();self.shift=None;return
        if self.good and not 0<stamp-self.good[-1][0]<130_000_000:self.good.clear()
        self.good.append((stamp,move.copy(),tip.copy(),depth))
        if len(self.good)<2:return
        first=self.good[-2]
        if (np.linalg.norm(move-first[1])>1.45 or depth<first[3]-.15
            or (size>.5 and (move@tip<=0 or abs(size-np.linalg.norm(tip))>.5))):
            self.shift=None;return
        self.shift=move.copy()
        if size>=.45:
            self.active=True
            job.coupled_shift=move.copy()
            job.coupled_stamp=stamp
            if abs(size-self.reported)>.35:
                job.log('matched_motion',wrist_ns=stamp,tip=tip,face=move,lateral_mm=err,depth_mm=depth)
                self.reported=size

    def residual(self,p,n):
        """Use no extrapolation beyond the latest measured in-plane movement."""
        if (not self.active or self.shift is None or not 0<=self.now_ns-self.last<130_000_000):
            return None
        orig=self.base[0]
        return float(np.linalg.norm(tangent(p-orig,n)-self.shift))

def matched_base(job,base,tip,face):
    """Translate the two old reference points together; lock the original normal and stroke limit."""
    shift=getattr(job,'coupled_shift',None)
    if shift is None or base is None:return base
    origin,r,rim,angle,n=base
    offset=face.xyz-rim
    along=tangent(offset,n)
    rel=tangent(tip-origin-offset,n)
    if (np.linalg.norm(along)>5. or np.linalg.norm(along-shift)>.65 or
            abs(float(offset@n))>=.75 or abs(delta(face.angle,angle))>math.radians(1.1)
            or np.linalg.norm(rel)>.55 or axes(face)[:,2]@n<math.cos(math.radians(1.1))):
        return base
    return (origin+along,r,rim+along,angle,n)
