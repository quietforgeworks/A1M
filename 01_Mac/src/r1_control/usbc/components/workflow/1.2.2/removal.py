"""Attended USB-C grasp and extraction. No release or automatic next insertion."""
from collections import deque
from dataclasses import dataclass, replace
import math
import time
import numpy as np

from .port_frame import axes,errors
from .contracts import Replan,Unreachable
from .geometry_usb import tip_pose,edge_target,grip_sample,profile
from .insertion_guard import Blocked,StrokeMonitor
from .slip import SlipTracker

class PullFault(RuntimeError):
    pass

class PullObscured(PullFault):
    """Vision only. An active path has been cancelled before this is handled."""
    pass

@dataclass(frozen=True)
class PullReading:
    stamp:int
    tool:np.ndarray
    face:np.ndarray
    span:float
    slip:object
    metal:bool
    gap:float
    alternate:bool=False
    lip_uv:tuple|None=None
    generation:int|None=None

def loaded(g):
    """Require load evidence and a nonempty aperture, not just a close command."""
    return (g.get('active') and g.get('mode')==1 and not g.get('fault') and not g.get('error_code')
            and .009<float(g.get('opening',0.))<.18 and g.get('goal_opening',1.)<.12
            and (g.get('grasping') or g.get('torque_limited') or g.get('tau_nm',0.)<-.12))

def separation(start,latest,n):
    travel=float((latest.tool-start.tool)@n)
    face_travel=float((latest.face-start.face)@n)
    slip=latest.slip.axial_mm-start.slip.axial_mm
    sideways=(latest.tool-start.tool)-n*travel
    return dict(travel=travel,face_rise=face_travel,slip_mm=float(slip),
           relative_mm=travel-face_travel-slip,span_drop=start.span-latest.span,
           face_move_mm=float(np.linalg.norm(latest.face-start.face)),
           transverse_mm=float(np.linalg.norm(sideways)),gap_mm=float(latest.gap))

class GraspMixin:
    """Acquire a vertical seated cable, never treating a dark empty slot as a plug."""
    occupied=True
    effort=None
    remove=False
    def run(self):
        self.tr.pull_locked=False
        try:return super().run()
        finally:
            self.tr.pull_locked=False
            self.arm.extracting=False

    def prepare(self):
        if self.effort is None:raise PullFault('缺少拔出过程反馈，未移动')
        g=self.arm.read()['gripper']
        if g.get('speed_percent',0.)<=0:raise PullFault('夹爪速度为零，不能夹紧')
        self.held_cfg=profile()
        # Retain only the in-tool geometry from an earlier confirmed seating.
        # The socket itself is always measured afresh.
        prior=getattr(self.d,'last_plug_geometry',None)
        if prior is not None:
            for key in ('tip_mm','tip_side_mm','tip_cross_mm'):
                if abs(prior[key]-self.held_cfg[key])<6.:self.held_cfg[key]=prior[key]
        self.cfg.update(tip_mm=self.held_cfg['tip_mm']-self.cfg['seat_depth_mm']-self.cfg['grasp_height_mm'],
                   tip_side_mm=self.held_cfg['tip_side_mm'],tip_cross_mm=self.held_cfg['tip_cross_mm'],
                   along_mm=.9,across_mm=.75,alignment_deg=2.,tilt_deg=2.)
        self.closed=False;self.grip_misses=0
        self.arm.extracting=False
        if loaded(g):
            self.closed=self.engaged=True
            self.tr.pull_locked=True
            self.status("复核已夹线头","保持现有夹持，确认套管和端面",.58)
            return
        if g.get('active') and (g.get('grasping') or g.get('torque_limited') or
              (g.get('opening',1.)<.22 and abs(g.get('tau_nm',0.))>.10)):
            raise PullFault('夹爪可能已载物，未张开，请核对状态')
        self.status("定位已插线头","观察四个标记和绝缘套管，不依赖外露金属",.1)
        if not g.get('active') or g.get('opening',0.)<self.cfg['grasp_open_pct']/100.-.01:
            try:
                receipt=self.jaw(self.cfg['grasp_open_pct'])
                if receipt['outcome']!='OPENING_REACHED':raise PullFault('未确认张开到夹取位置')
            except BaseException:
                self.d.arm.freeze_opening()
                raise

    def close_cable(self):
        self.status("夹紧绝缘套管","100% 夹持，核对实际开度和夹持负载",.62)
        self.arm.poll()
        self.effort.mark('grasp')
        self.tr.pull_locked=True
        self.engaged=True
        hardware=self.d.arm
        before=self.arm.read()['gripper']['stamp_ns']
        with hardware._lock:
            self.arm.poll()
            hardware.set_gripper_force(1.)
            hardware.set_gripper_opening(0.)
        began=time.monotonic()
        samples=deque(maxlen=6)
        last=before
        try:
            while time.monotonic()-began<3.:
                self.arm.poll()
                feedback=self.arm.read()['gripper']
                if feedback['stamp_ns']>last:
                    last=feedback['stamp_ns']
                    if loaded(feedback) and abs(feedback.get('dq_rad_s',0.))<.15:
                        samples.append((time.monotonic(),feedback['opening'],feedback['tau_nm']))
                    else:samples.clear()
                    if (len(samples)>=4 and samples[-1][0]-samples[0][0]>=.045
                        and np.ptp([s[1] for s in samples])<.006):
                        self.closed=True
                        self.log("grip_confirmed",opening=feedback['opening'],torque_nm=feedback['tau_nm'],
                                 force_pct=100,stamps=len(samples))
                        return
                    if feedback['opening']<=.009 and time.monotonic()-began>.38:
                        raise PullFault("开度接近空夹，未确认夹住，未上拉")
                self.d.cancel.wait(.014)
            raise PullFault('没有稳定的夹持负载，未上拉')
        except BaseException:
            # Do not keep closing a jaw that was still in flight at cancellation.
            if hasattr(hardware,'freeze_closing'):hardware.freeze_closing()
            raise

    def approach_grasp(self):
        latest=self.tr.latest
        f=latest.face if latest is not None else None
        from .three_marks import current
        supported_post=current(getattr(self,'grasp_proof',None),latest,time.monotonic_ns())
        if (self.target.slot or not latest or not latest.live() or not getattr(f,'plugged',False)
            or f.recenter_only or (f.measured_marks!=4 and not supported_post)):
            self.tr.prediction=None
            self.status("复核套管","重新观察接线处，未看到完整线头前不闭爪",.52)
            return False
        _,p,r=self.pose()
        along,across,gap,yaw,tilt=errors(self.target,p,r,self.cfg)
        if gap<self.cfg['grasp_height_mm']-2.:
            raise PullFault("夹指低于预期夹取位置，保持当前位置")
        if not self.align(self.cfg['grasp_height_mm']):return False
        if (abs(along)>.9 or abs(across)>.75 or abs(yaw)>math.radians(2.)
            or tilt>math.radians(2.) or not 10.<=gap<=13.):
            return False
        if (not 0<=latest.wrist.age<.22 or f.confidence<.55 or
            (supported_post and not current(self.grasp_proof,self.tr.latest,time.monotonic_ns()))):
            self.status("重测夹取中心","正在核对套管两侧和端面外缘",.56)
            return False
        from .post_safety import inspect_post
        current_shot=self.tr.latest
        if (not current_shot or not current_shot.live() or current_shot.cam is not self.d.cam
            or not getattr(current_shot.face,'plugged',False)
            or np.linalg.norm(current_shot.face.center-f.center)>2.5
            or (current_shot.face.measured_marks!=4 and not
                current(getattr(self,'grasp_proof',None),current_shot,time.monotonic_ns()))
            or not inspect_post(current_shot.wrist.image,current_shot.face)):
            self.status("重新核对夹取位置","用当前套管和端面核对后再夹紧",.57)
            return False
        self.log('grasp_axis',face=self.target.xyz,normal=axes(self.target)[:,2],tip=p,
                 along=along,across=across,gap=gap,post=f.center,confidence=f.confidence)
        if self.remove:
            from .regrip_reference import observe_seated
            self._seated_reference=observe_seated(self,current_shot,time.monotonic_ns())
        self.close_cable()
        return True

    def advance(self):
        if not self.closed and not self.approach_grasp():return False
        if not self.remove:
            if not loaded(self.arm.read()['gripper']):raise PullFault("未能确认持续夹紧")
            self.status("已夹紧线头","已确认夹持负载，可点击拔出",1.)
            return True
        # No exception here may return the loaded plug to a lateral search.
        try:return self.extract()
        except (Blocked,Replan) as exc:
            self.log("pull_interrupted",reason=str(exc))
            raise PullFault("未确认可继续上拉，保持夹紧 · "+str(exc)) from exc

class RemoveMixin:
    remove=True

    def reading(self,shot,*,wait=False):
        if not shot or not shot.live():return None
        g=self.arm.read()['gripper']
        slip=self.slips.update(shot,g)
        if slip.status in ('slip','lost'):
            self.log('pull_slip',**vars(slip))
            raise PullFault("线头相对夹爪明显滑移，已停止上拉并保持夹持")
        if slip.status not in ('shift','stable'):return None
        if not loaded(g):return None
        if shot.seat is not None and shot.seat.obstructed:return None
        q=self.exposure_pose(shot.wrist.ns,None,wait=wait)
        if q is None:return None
        p,r=tip_pose(q,self.cfg)
        f=shot.face
        if f is None or f.edge is None or f.recenter_only:return None
        face=edge_target(q,[f],shot.wrist.image.shape,self.cfg)
        if face is None:return None
        span=float(np.linalg.norm(f.edge[1]-f.edge[0]))
        has_lip=shot.held is not None
        if has_lip and shot.seat is not None:
            has_lip=(not shot.seat.hidden and not shot.seat.obstructed and not shot.seat.seated)
        from .world_model import update
        update(self,shot,q,face,p-slip.axial_mm*self.n,r,p,extracting=True)
        result=PullReading(shot.wrist.ns,p,face.xyz.copy(),span,slip,has_lip,
                           float((p-face.xyz)@self.n)-slip.axial_mm)
        if wait and isinstance(getattr(self,'start',None),PullReading):
            from .pull_evidence import measured_tip,_separated
            if _separated(self,result) and (has_lip or shot.held is None):
                tip=measured_tip(shot,self.d.cam)
                if tip is not None:
                    result=replace(result,metal=True,alternate=not has_lip,lip_uv=tuple(tip),
                                   generation=getattr(shot.wrist,'generation',0))
        return result

    def next_pull_frame(self,stamp=None,deadline=None):
        # During a loaded hold, a camera outage cannot suspend cancellation
        # or motor checks, nor turn one old frame into a new confirmation.
        if deadline is None:deadline=time.monotonic()+2.
        if stamp is None:stamp=time.monotonic_ns()
        while time.monotonic()<deadline:
            self.arm.poll()
            self.arm.read()
            shot=self.tr.next_after(self.d.cam,stamp)
            if shot is not None and stamp<shot.wrist.ns<=time.monotonic_ns():return shot
        raise PullFault("拔出画面中断，保持当前夹持")

    def window(self,*,initial=False,timeout=2.):
        rows=deque(maxlen=3)
        stamp=None;start=time.monotonic()
        while time.monotonic()-start<timeout:
            self.arm.poll()
            shot=self.next_pull_frame(stamp,start+timeout);stamp=shot.wrist.ns
            obs=self.reading(shot,wait=True)
            if obs is None or (initial and obs.metal):
                rows.clear();continue
            rows.append(obs)
            if (len(rows)==3 and 0<rows[-1].stamp-rows[0].stamp<350_000_000
                    and np.max(np.ptp([x.face for x in rows],axis=0))<.85
                    and np.ptp([x.span for x in rows])<2.5):
                return tuple(rows)
        raise PullFault('套管、端面或夹持负载未能相互确认，保持夹紧')

    def observe_pull(self):
        self.arm.poll()
        if self.effort.error:raise PullFault("拔出反馈失效")
        state=self.arm.read()
        grip=state['gripper']
        if not grip.get('active') or grip['mode']!=1:raise PullFault("夹持状态丢失")
        if self.monitor is not None:self.monitor.check(time.monotonic())
        latest=self.tr.latest
        if not latest or not latest.live():raise PullObscured("拔出画面失效，停止上拉")
        if latest.wrist.ns!=self.seen:
            self.seen=latest.wrist.ns
            slip=self.slips.update(latest,grip)
            if slip.status in ('slip','lost'):
                self.log("pull_slip",**vars(slip))
                raise PullFault("检测到明显滑移，停止上拉并保持夹持")
            valid=slip.status in ('stable','shift') and loaded(grip)
            if self.clear:
                from .pull_evidence import measured_tip
                if valid and measured_tip(latest,self.d.cam) is not None:self.last_ok=time.monotonic()
            else:
                obs=self.reading(latest)
                if obs is not None:
                    self.last_ok=time.monotonic()
                    d=separation(self.start,obs,self.n)
                    bad=d['face_rise']>.8 or d['face_move_mm']>2.5 or d['transverse_mm']>.85
                    self.follow_count=self.follow_count+1 if bad else 0
                    if self.follow_count>=2:
                        self.log("charger_following",**d)
                        raise PullFault("充电器随动或孔轴偏移，停止上拉")
                    if slip.status=='shift':self.log('pull_shift',**d)
        if time.monotonic()-self.last_ok>(.36 if self.clear else .26):
            raise PullObscured("未确认夹持与分离状态，停止继续上拉")

    def lift(self,goal,*,free=False):
        self.clear=free;self.seen=-1
        self.follow_count=0
        self.last_ok=time.monotonic()
        self.arm.watch=self.observe_pull
        self.effort.mark('raise_to_wait' if free else 'extract')
        self.monitor=None if free else StrokeMonitor(self.effort,-self.n,self.cfg,time.monotonic())
        first=True
        while True:
            self.arm.poll()
            if self.flow_watch is not None:
                self.flow_watch.check(self)
            try:
                if free:
                    g=self.arm.read()['gripper']
                    if not loaded(g):raise PullFault('已脱开，等待确认夹持')
                    self.cfg['_clear_pull']=(float(g['opening']),self.n.copy())
                    try:
                        from .pull_evidence import wait_reference
                        return self.arm.go(wait_reference(self,goal),self.rot,.65)
                    finally:self.cfg.pop('_clear_pull',None)
                if first and self.closed and loaded(self.arm.read()['gripper']):
                    self.arm.extract_monitor=self.monitor
                first=False
                try:return self.arm.go(goal,self.rot,.25,axial=-self.n,withdraw=True)
                finally:self.arm.extract_monitor=None
            except PullObscured as exc:
                # Only a missing image takes this branch. Keep the original
                # bias, grip reference, separation datum, and absolute goal.
                # Slip, stale motors, load trips and manual stops propagate.
                self.log('pull_view_interrupted',reason=str(exc),free=free)
                from .pull_resume import reacquire
                if not reacquire(self,goal,free):return
                self.seen=-1
                self.last_ok=time.monotonic()
                self.status('继续抬至高位' if free else '沿孔轴继续拔出','已经重新确认夹持和端面，只走剩余行程',.85 if free else .75)

    def extract(self):
        self.arm.extracting=True
        self.tr.pull_locked=True
        self.slips=SlipTracker()
        self.cfg.pop('_live_face',None)
        for key in ('tip_mm','tip_side_mm','tip_cross_mm'):self.cfg[key]=self.held_cfg[key]
        _,p,r=self.pose()
        self.n=axes(self.target)[:,2] if self.target is not None else -r[:,0]
        self.rot=r.copy()
        if self.n[2]<.96 or -r[:,0]@self.n<math.cos(math.radians(2.5)):
            raise PullFault('夹持朝向偏离插口轴线，未上拉')
        self.cfg['_plane_normal']=self.n.tolist()
        self.status("核对夹紧与孔轴","使用绝缘套管和近侧标记确认起拔方向",.65)
        samples=self.window(initial=True)
        self.start=samples[-1]
        self.slips.allow_reference=False
        if (not -12.<self.start.gap<1.5 or np.linalg.norm(self.start.tool-self.start.face-self.start.gap*self.n)>3.5):
            raise PullFault('夹持点与当前插口不一致，未执行拔出')
        from .regrip_reference import begin_pull
        seed=begin_pull(self,samples,self.arm.read(),time.monotonic_ns())
        self.log("pull_start",face=self.start.face,tip=self.start.tool,normal=self.n,gap=self.start.gap,
                 span=self.start.span,force_pct=100)
        self.status("沿孔轴拔出","监测夹持、充电器随动和实际间隙",.75)
        self.lift(self.start.tool+self.n*12.)
        samples=self.window()
        obs=samples[-1];d=separation(self.start,obs,self.n)
        self.log("pull_check",**d)
        if (d['face_rise']>.8 or d['face_move_mm']>2.5 or d['transverse_mm']>.85
                or d['span_drop']<1. or d['relative_mm']<.65):
            raise PullFault("未证实与充电器分离，已停止上拉")
        # A small, measured slip or stiction may leave the first reference
        # short. Do not rebase a loaded pull or exceed the original 15 mm cap.
        if obs.gap<4. and obs.gap>0. and d['relative_mm']>5. and all(s.metal for s in samples):
            self.lift(self.start.tool+self.n*min(15.,d['travel']+5.-obs.gap))
            samples=self.window();obs=samples[-1]
            d=separation(self.start,obs,self.n)
            self.log('pull_recheck',**d)
        from .pull_evidence import refresh_exposure,refresh_grip,measured_tip
        samples=refresh_exposure(self,samples)
        obs=samples[-1];d=separation(self.start,obs,self.n)
        if not all(x.metal and x.gap>=4. and separation(self.start,x,self.n)['relative_mm']>=6.
                   and separation(self.start,x,self.n)['span_drop']>1.
                   and separation(self.start,x,self.n)['face_rise']<=.8
                   and separation(self.start,x,self.n)['face_move_mm']<=2.5 for x in samples):
            raise PullFault('未确认完整露出与实际脱开，保持夹持')
        if any(getattr(x,'alternate',False) for x in samples):
            from .pull_evidence import confirm_shadow
            confirm_shadow(self,samples)
        seed.separated(self,samples)
        self.log('unplugged',**d)
        self.status("升至高位等待","已确认脱开，保持 100% 夹持",.9)
        # The shaft is clear. Re-estimate the actual tip once before the free lift.
        values=[];last=None
        for _ in range(3):
            shot=self.next_pull_frame(last);last=shot.wrist.ns
            g=self.arm.read()['gripper']
            measured_slip=self.slips.update(shot,g)
            if not loaded(g) or measured_slip.status in ('slip','lost'):
                raise PullFault('脱开后的夹持负载或位置发生变化，保持夹紧')
            tip=measured_tip(shot,self.d.cam)
            if tip is not None:
                value=grip_sample(tip,shot.wrist.image.shape,self.cfg)
                if value is not None:values.append(value)
        values=refresh_grip(self,samples,values,last)
        if len(values)<2 or np.max(np.ptp(values,axis=0))>.9:
            raise PullFault("线头的新夹持位置不稳定，保持当前高度")
        self.cfg['tip_mm'],self.cfg['tip_side_mm']=np.median(values,axis=0).tolist()
        _,here,_=self.pose()
        height0=float((here-self.start.face)@self.n)
        try:
            self.lift(here+self.n*(55.-height0),free=True)
        except Unreachable as exc:
            if getattr(exc,'dispatched',None) is not False:raise
            # Already separated by direct visual evidence and measured
            # extraction. Keep the same AXIAL line through every fallback.
            # A wrist adjustment is allowed only above a verified clearance.
            self._free_wait(here,height0)
        _,end,_=self.pose()
        height=float((end-self.start.face)@self.n)
        final_grip=self.arm.read()['gripper']
        if height<43. or not loaded(final_grip):
            raise PullFault("已脱开，未确认高位夹紧")
        # Final independent frames verify that the plug is still carried.
        last=None;verified=[]
        for _ in range(3):
            shot=self.next_pull_frame(last);last=shot.wrist.ns
            grip=self.arm.read()['gripper']
            slip=self.slips.update(shot,grip)
            seed.observe(shot,grip,slip,time.monotonic_ns())
            if loaded(grip) and shot.held is not None and slip.status in ('stable','shift'):
                verified.append(slip)
        if len(verified)<2:raise PullFault("高位尚未确认线头，保持夹持")
        seed.publish(self,self.arm.read(),height,time.monotonic_ns())
        self.log("wait_ready",height_mm=height,target_mm=height,force_pct=100,
                 opening=final_grip['opening'],slide_mm=verified[-1].axial_mm)
        self.status("已拔出 · 高位等待",f"尖端距原端面约 {height:.1f} mm，点击重新插入",1.)
        return True

    def _free_wait(self,here,height0):
        from .exit_pose import rotations
        from scipy.spatial.transform import Rotation
        base=self.rot.copy()
        if not (self.clear and height0>3. and loaded(self.arm.read()['gripper'])):
            raise PullFault('已脱离，等待确认夹持位置')
        # Lift vertically first if a full-length solution ends at a limit.
        for _ in range(6):
            self.arm.poll()
            _,p,r=self.pose()
            height=float((p-self.start.face)@self.n)
            if height>=54.:return
            drift=p-here-self.n*((p-here)@self.n)
            if np.linalg.norm(drift)>.75:raise PullFault('高位路径偏离已核对的拔出方向')
            if not loaded(self.arm.read()['gripper']):raise PullFault('回高位前需确认夹紧')
            orientations=[r]
            if height>=12.:
                orientations.extend(R for R in rotations(base)
                    if Rotation.from_matrix(R@r.T).magnitude()<=math.radians(5.05))
            elif height>=4.:
                # After an independently verified full extraction, allow
                # only a small yaw about the measured normal at this height.
                # It adds no tilt and the projected tip line is rechecked.
                for angle in (1.5,-1.5,3.,-3.,4.,-4.):
                    R=Rotation.from_rotvec(self.n*math.radians(angle)).as_matrix()@base
                    if Rotation.from_matrix(R@r.T).magnitude()<=math.radians(4.1):
                        orientations.append(R)
            if height>=23.:
                # At clear height the closest reachable continuation can be
                # a combined wrist adjustment. Retain the exact tip line.
                for sign in np.array(np.meshgrid(*([(-1.,1.)]*3))).reshape(3,-1).T:
                    R=Rotation.from_rotvec(math.radians(5.)*sign/math.sqrt(3.)).as_matrix()@r
                    if (Rotation.from_matrix(R@base.T).magnitude()<=math.radians(11.)
                        and float(-R[:,0]@self.n)>.989):
                        orientations.append(R)
            moved=False
            for target in dict.fromkeys([55.,min(55.,height+14.),min(55.,height+8.),
                                         min(55.,height+4.)]):
                for R in orientations:
                    self.arm.poll()
                    self.rot=R
                    try:
                        self.lift(p+self.n*(target-height),free=True)
                    except Unreachable as exc:
                        if getattr(exc,'dispatched',None) is not False:raise
                        continue
                    after=float((self.pose()[1]-self.start.face)@self.n)
                    if after-height<.5:
                        raise PullFault('已拔出，未确认继续抬升，保持夹持')
                    self.log('wait_route',height_mm=after,prior_mm=height,
                             correction_deg=math.degrees(Rotation.from_matrix(R@base.T).magnitude()))
                    moved=True;break
                if moved:break
            if not moved:break
        if float((self.pose()[1]-self.start.face)@self.n)<43.:
            raise PullFault('已拔出，尚未找到高位路径，保持当前夹持')

