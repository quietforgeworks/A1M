"""Tabletop wrist survey. Planning never writes a reference to the arm.

Positions are selected in the current reachable neighbourhood by their
predicted *image*, not by replaying a pre-recorded joint program. Samples
always use new, measured corners and measured, exposure-paired encoders.
"""
from __future__ import annotations
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
import json
import time
import numpy as np
import wrist
from . import initial_pose as transfer
from .camera_fit import OBJECT
from .usbc.geometry_usb import profile,tool_offset
from .usbc.torque import EffortTrace

GOAL=24
LIMIT=32
CENTER=np.array([126.,84.,0.,1.])


def board_world(row):
    q=np.asarray(row["qDeg"],float)
    B=np.asarray(row["initialBoardToCameraMM"],float)
    if (q.shape!=(7,) or B.shape!=(4,4) or not np.isfinite(q).all() or
        not np.isfinite(B).all() or not 0<=row["initialRmsPx"]<4.):
        raise ValueError("标板首帧不清晰，请展平纸张并露出更多角点")
    pose=wrist.tool(q)@wrist.A@B
    center=(pose@CENTER)[:3]
    if pose[2,2]>-.90 or abs(center[2])>45.:
        raise ValueError("首帧与桌面高度或朝向不符，请将标板正面朝上平放并固定")
    return pose


def optics(q):
    cfg=profile()
    core=transfer.geometry_core()
    tool_data=transfer.tool_frame(cfg)
    actual=np.concatenate([core.batch_fk(np.ascontiguousarray(q[i:i+8192],float),transfer.OBS,tool_data)
                           for i in range(0,len(q),8192)])
    tip=actual[:,:3]*1000.+[0.,0.,26.]
    tool=actual[:,3:].reshape(-1,3,3).transpose(0,2,1)
    eye=tip+tool@(wrist.A[:3,3]-tool_offset(cfg))
    return tip,eye,tool@wrist.A[:3,:3]


def _rays(local,K,D):
    x,y=local[...,:2].transpose(2,0,1)/local[...,2]
    rr=x*x+y*y
    a,b,c,d,e=D
    s=1.+rr*(a+rr*(b+rr*e))
    u=K[0,2]+K[0,0]*(x*s+2*c*x*y+d*(rr+2*x*x))
    v=K[1,2]+K[1,1]*(y*s+c*(rr+2*y*y)+2*d*x*y)
    return u,v,rr


def candidates(start,B,K,D,cancelled=lambda:False,*,staging=False):
    """Vectorised local posture search. Visibility is a prior, never a sample."""
    param=transfer.geometry_core().params()
    lo=param["lo"]+np.maximum(-transfer.OBS,0.)+.055
    hi=param["hi"]-np.maximum(transfer.OBS,0.)-.055
    # Deterministic directions around each *measured* start. Far elbow
    # branches are not used for optical sampling.
    rng=np.random.default_rng(0xA401)
    q=start+(rng.uniform(-1.,1.,(32000,7))*np.radians([15,16,17,21,27,24,31])
             *rng.uniform(.43,1.,(32000,1)))
    q=q[((q>=lo)&(q<=hi)).all(1)]
    if cancelled():raise InterruptedError
    q=np.vstack((start,q))
    tip,eye,rot=optics(q)
    center=(B@CENTER)[:3]
    if not staging and (tip[0,2]<160. or eye[0,2]<210.):
        raise ValueError("请将空夹具置于可看清整板的高位，腕部离桌至少 21 cm")
    delta=eye-eye[0]
    keep=((tip[:,2]>166.)&(eye[:,2]>215.)&(np.linalg.norm(delta[:,:2],axis=1)<=147.)
          &(abs(delta[:,2])<=140.)&(np.linalg.norm(tip-tip[0],axis=1)<=190.))
    keep[0]=True
    q,eye,rot=q[keep],eye[keep],rot[keep]
    mid=np.einsum("ni,nij->nj",center-eye,rot)
    normal=B[:3,2]@rot
    keep=(mid[:,2]>170.)&(mid[:,2]<710.)&(normal[:,2]>.47)
    keep[0]=True
    q,eye,rot,mid,normal=(x[keep] for x in (q,eye,rot,mid,normal))
    if not len(q)>1:raise ValueError("当前高度没有足够的巡拍视角")
    if cancelled():raise InterruptedError
    local=(OBJECT@B[:3,:3].T+B[:3,3]-eye[:,None,:])@rot
    u,v,r2=_rays(local,K,D)
    # Exclude the central jaw silhouette when estimating potential coverage.
    pupil=(abs(u-923.)<223.)&(v<595.)
    visible=(r2<.905**2)&(v>38)&(v<1042)&~pupil
    count=visible.sum(1)
    # Isolated corners on opposite sides of an occluding claw can cover
    # a large box while having too few neighbouring markers to decode.
    area=visible.reshape(-1,5,8)
    patch=np.lib.stride_tricks.sliding_window_view(area,(3,5),axis=(1,2))
    block=patch.sum(axis=(-1,-2)).max(axis=(1,2))
    x0=np.min(np.where(visible,u,1920.),axis=1)
    x1=np.max(np.where(visible,u,0.),axis=1)
    y0=np.min(np.where(visible,v,1080.),axis=1)
    y1=np.max(np.where(visible,v,0.),axis=1)
    size=K[0,0]*K[1,1]*252.*168.*np.maximum(.01,np.sum(mid*normal,axis=1))/np.maximum(1.,mid[:,2])**3
    keep=(count>=19)&(block>=13)&(size>56000.)&(x1-x0>112)&(y1-y0>79)
    keep[0]=True
    uv=mid[:,:2]/np.maximum(mid[:,2:],1.)
    # The first six coordinates mirror ViewSet.offer. Scaled baseline
    # and height reward translational parallax as well as wrist rotation.
    ex=B[:3,0]@rot
    angle=np.arctan2(ex[:,1],ex[:,0])
    f=np.c_[uv[:,0]/.207,uv[:,1]/.133,np.log(np.maximum(1,size))/.29,
            normal[:,:2]/.15,np.sin(angle)/.24,np.cos(angle)/.24,(eye-eye[0])/[86.,86.,85.]]
    rect=np.c_[x0,x1,y0,y1]
    return q[keep],f[keep],rect[keep],eye[keep],count[keep]


def plan(start,B,K,D,opening,cap,cancelled=lambda:False):
    q,f,rect,eye,count=candidates(start,B,K,D,cancelled)
    if len(q)<GOAL:raise ValueError("可见板面不足，请让标板略偏离夹爪遮挡区")
    remain=np.ones(len(q),bool)
    separation=np.full(len(q),np.inf)
    selected=[0]
    # The fixed optical convention is only invertible over the centre.
    # Prioritise coverage of its usable left, right, near and far boundaries.
    objectives=np.array([[445,565],[1465,545],[975,230],[960,820],
                         [565,285],[1375,790],[1365,260],[540,790]])
    center=rect.reshape(-1,2,2).mean(2)
    slots=set(range(len(objectives)))
    for visit in range(1,LIMIT):
        if cancelled():raise InterruptedError
        last=selected[-1]
        remain[last]=False
        separation=np.minimum(separation,np.linalg.norm(f-f[last],axis=1))
        transition=np.linalg.norm(q-q[last],axis=1)
        proximity=np.zeros(len(q))
        if slots:
            for j in sorted(slots):
                d=np.linalg.norm((center-objectives[j])/[122.,105.],axis=1)
                proximity=np.maximum(proximity,2.7*np.exp(-.5*d*d))
        score=(np.minimum(separation,3.6)+proximity-2.15*transition
               -.62*np.linalg.norm(q-start,axis=1)+.049*count)
        if visit in (2,4,7,10):
            score+=np.clip((eye[0,2]-eye[:,2])*(-1 if visit==4 else 1)/67.,-1.2,1.7)
        ok=remain&(separation>1.32)
        chosen=None
        for k in np.argsort(np.where(ok,-score,np.inf))[:48]:
            if not ok[k]:break
            if cancelled():raise InterruptedError
            try:transfer._route(q[last],q[last],q[k],cap,opening)
            except (RuntimeError,ValueError):
                remain[k]=False
                continue
            chosen=k
            break
        if chosen is None:break
        selected.append(chosen)
        for j in tuple(slots):
            if np.linalg.norm((center[chosen]-objectives[j])/[140.,126.])<1.:slots.remove(j)
    if len(selected)<GOAL:raise ValueError("高位可达角度不足，请把标板置于腕部视野中间偏下")
    # Resolve a path back from every possible successful stopping point.
    points=[]
    for i in selected[1:]:
        if cancelled():raise InterruptedError
        try:transfer._route(q[i],q[i],start,cap,opening)
        except (RuntimeError,ValueError):break
        points.append(q[i])
    if len(points)<GOAL-1:raise ValueError("缺少完整回程，请移至空旷的高位俯视标板")
    return points


def depart_allowed(arm,q,cmd):
    """No generic limit exception. Only a verified inward-only J6 move
    is relevant for a parked wrist near the *observation* limit."""
    from model import LOW,HIGH,sigma
    from .usbc.departure import needs_departure
    if not any(needs_departure(np.degrees(v)) for v in (q,cmd)):return False
    runtime=getattr(arm,"_rt",None)
    if runtime is not None and (runtime.starting or runtime.startup_aborted):return False
    if np.max(abs(q-cmd))>np.deg2rad(.75):return False
    for v in (q,cmd):
        raw=np.degrees(v)
        if min(np.minimum(raw-LOW,HIGH-raw))<=2.05 or raw[5]>-34.:return False
        for x in (v,v+transfer.OBS):
            gap=np.minimum(np.degrees(x)-LOW,HIGH-np.degrees(x))
            if np.min(gap)<=0. or np.min(np.delete(gap,5))<=2.05 or sigma(x)<=.029:return False
    return True


def high_enough(q):
    tip,eye,_=optics(np.array([q]))
    return bool(tip[0,2]>=160. and eye[0,2]>=210.)


def raised_view(actual,cmd,B,K,D,opening,cap,cancelled):
    """Once clear of the table, tilt slightly to keep the board in the view
    instead of forcing a fixed attitude through a wrist limit."""
    current,_,_=optics(np.vstack((actual,cmd)))
    if min(current[:,2])<115.:
        raise ValueError("请先确认垂直上升的空间和夹具状态")
    poses,features,rect,eye,count=candidates(cmd,B,K,D,cancelled,staging=True)
    centers=rect.reshape(-1,2,2).mean(2)
    tip,_,_=optics(poses)
    score=(np.linalg.norm((centers-[956.,662.])/[540.,220.],axis=1)
           +np.linalg.norm((tip-current[1])[:,:2],axis=1)/105.
           +abs(tip[:,2]-205.)/52.+np.linalg.norm(poses-cmd,axis=1)*.92-count/7.)
    good=((tip[:,2]>=184.)&(eye[:,2]>250.)&(count>=20)
          &(np.linalg.norm(tip[:,:2]-current[1,:2],axis=1)<96.))
    for i in np.argsort(np.where(good,score,np.inf))[:36]:
        if not good[i]:break
        if cancelled():raise InterruptedError
        try:
            route=transfer._route(actual,cmd,poses[i],min(cap,.21),opening)
            # The high segment is also an ascent, not a sweep near the table.
            for trace in route.validation_paths():
                path=np.radians(trace)
                if len(path)<len(route.samples):path=np.vstack((path,route.samples[len(path):,0]))
                for offset in (np.zeros(7),transfer.OBS):
                    points=transfer.geometry_core().batch_fk(path,offset,transfer.tool_frame(profile()))[:,:3]
                    if np.min(points[:,2])<points[0,2]-.0003:raise ValueError("巡拍过渡下降")
            return route
        except (ValueError,RuntimeError):continue
    raise ValueError("没有能保持标板可见的上升路径，已保持")


class Survey:
    """Called only by the explicit moving survey action under Desktop.gate."""
    def __init__(self,host):
        self.host=host
        self.cam=host.cam
        self.arm=host.arm
        self.op=host.op
        self.trace=None
        self.session=None
        self.aperture=None
        self.last_frame=None

    def cancelled(self):
        h=self.host
        return (h.cancel.is_set() or h.stop.is_set() or h.arm is not self.arm
                or h.cam is not self.cam or h.kind!="manual" or h.block)

    def monitor(self):
        if self.cancelled():return True
        latest=self.host.usb.latest
        if latest is not None and latest.cam is self.cam and latest.wrist is not None:
            self.last_frame=latest.wrist.ns
        if self.last_frame is not None and time.monotonic_ns()-self.last_frame>650_000_000:
            raise RuntimeError("腕部相机画面中断，巡拍已停止")
        if self.trace is not None and self.trace.error:
            raise RuntimeError("未能同步记录曝光与编码器，已保持")
        return False

    def state(self):
        if self.cancelled():raise InterruptedError
        s,q,_,_=transfer._inspect(self.op,self.cancelled,rest=True)
        jaw=s["gripper"]
        opening=float(jaw["opening"])
        active=bool(jaw["active"])
        if self.aperture is None:self.aperture=opening,active
        if abs(self.aperture[0]-opening)>.02 or active!=self.aperture[1]:
            raise RuntimeError("巡拍中夹具开度已变化，请核对空夹具")
        with self.arm._lock:
            if self.arm._cartesian_trajectory is not None:
                raise RuntimeError("另有轨迹执行中")
            cmd=self.arm._q_cmd.copy()
        cap=min(.28,float(s["stream_cap"]))
        if (not np.isfinite(cmd).all() or np.max(abs(q-cmd))>np.deg2rad(2.)
                or not .005<cap<=.28):
            raise RuntimeError("巡拍起姿反馈尚未稳定")
        return q,cmd,opening,active,cap

    def pose_at(self,ns):
        # Do not substitute the nominal pose for a missing measured sample.
        for _ in range(14):
            if self.cancelled():raise InterruptedError
            q=self.trace.pose_at(ns)
            if q is not None:return q
            self.host.cancel.wait(.004)
        return None

    def move(self,goal,*,build=None):
        # The preflight is only a reachability test. Recompute this leg
        # from live encoder and reference starts, then let the existing
        # controller own every write, including cancel-to-hold.
        for _ in range(2):
            q,cmd,opening,active,cap=self.state()
            route=(build(q,cmd,opening,cap) if build is not None else
                   transfer._route(q,cmd,goal,cap,opening))
            if route is None:return False
            route.home_transfer=True
            actual,reference,g,on,speed=self.state()
            if (on!=active or abs(g-opening)>.01 or speed<cap-1.e-7
                or np.max(abs(reference-cmd))>1.e-6 or np.max(abs(actual-q))>.004):
                continue
            if self.monitor():raise InterruptedError
            if getattr(route,"departing",False) and not depart_allowed(self.arm,actual,reference):
                raise RuntimeError("当前姿态不符合腕部向内回限条件")
            if transfer._follow(self.op,route,opening,active,self.monitor):
                self.op.trail.clear()
                self.host.manual_anchor=None
                self.host.retry_from_here=False
                self.host.last_plug_geometry=None
                return True
        raise RuntimeError("巡拍起点持续变化，未下发下一段")

    def prepare_view(self,take,B,K,D):
        """Separate the table-normal exit from the free-space view selection."""
        from .camera_lift import lift
        from .usbc.departure import needs_departure
        q,c,opening,_,cap=self.state()
        if high_enough(q) and high_enough(c) and not any(
                needs_departure(np.degrees(v)) for v in (q,c)):
            return False
        def vertical(a,b,g,limit):
            return lift(a,b,g,limit,departure=depart_allowed(self.arm,a,b),cancelled=self.cancelled)
        def high(a,b,g,limit):
            return raised_view(a,b,B,K,D,g,limit,self.cancelled)
        take.progress(1,GOAL,"已定位桌面标板，正在规划竖直抬升和高位取景")
        # Before leaving the low pose, check that there is a high view
        # and a return path from every planned capture. Recompute each
        # leg after its predecessor with fresh feedback.
        rise=vertical(q,c,opening,cap)
        a,b=(rise.goal,rise.goal) if rise is not None else (q,c)
        upper=high(a,b,opening,cap)
        plan(upper.goal,B,K,D,opening,cap,self.cancelled)
        if rise is not None:
            self.trace.mark("rise")
            take.progress(1,GOAL,"空夹具竖直抬离桌面，保持标板固定")
            self.move(None,build=vertical)
        self.trace.mark("high-view")
        take.progress(1,GOAL,"正在移至高位，调整视角避开夹爪遮挡")
        self.move(None,build=high)
        return True

    @contextmanager
    def record(self):
        folder=Path.home()/"Library/Logs/R1-7A/camera"
        folder.mkdir(parents=True,exist_ok=True)
        path=folder/datetime.now().strftime("tour-%Y%m%d_%H%M%S_%f")
        with EffortTrace(self.arm,path,lambda:None) as trace, path.with_suffix(".jsonl").open("x") as log:
            self.trace=self.host.display_effort=trace
            self.session=log
            try:yield
            finally:
                self.trace=self.host.display_effort=self.session=None

    def log(self,step,row):
        if self.session is not None:
            data={"step":step,**row}
            self.session.write(json.dumps(data,allow_nan=False,ensure_ascii=False)+"\n")
            self.session.flush()

    def __call__(self,take):
        self.op.usable()
        with self.record():
            try:self.collect(take)
            except Exception as exc:
                self.log(0,dict(event="stopped" if self.cancelled() else "failed",
                                phase=getattr(self.trace,"stage",""),reason=str(exc)))
                if self.cancelled():raise InterruptedError from exc
                raise

    def collect(self,take):
        take.progress(0,GOAL,"定位固定板，正在同步腕部曝光和七轴反馈")
        q,cmd,opening,active,cap=self.state()
        if self.host.cancel.wait(.12):raise InterruptedError
        first=take(time.monotonic_ns(),self.pose_at,timeout=3.,first=True)
        self.log(1,first)
        if not first["accepted"]:
            raise ValueError(first["reason"]+"，尚未移动")
        self.last_frame=first["stampNS"]
        B=board_world(first)
        start=np.radians(first["qDeg"])
        if np.max(abs(start-q))>.01:raise ValueError("首帧与当前起姿不同，请先停稳")
        K=np.asarray(first["K"])
        D=np.asarray(first["D"])
        accepted=1
        previous_stamp=first["stampNS"]
        raised=self.prepare_view(take,B,K,D)
        if raised:
            if self.host.cancel.wait(.12):raise InterruptedError
            take.progress(2,GOAL,"已抬升，重新确认标板位置和遮挡范围")
            view=take(max(time.monotonic_ns(),previous_stamp+180_000_000),
                      self.pose_at,timeout=1.4)
            self.log(2,view)
            q,cmd,opening,active,cap=self.state()
            # The survey returns to the clear high reference, never to the
            # original low wrist position. The image estimate only directs
            # viewpoint selection, not a workpiece or insertion target.
            start=cmd.copy()
            if "initialBoardToCameraMM" in view:
                observed=wrist.tool(view["qDeg"])@wrist.A@np.asarray(view["initialBoardToCameraMM"])
                if np.linalg.norm((observed-B)@CENTER)>32.:
                    raise ValueError("抬升后标板位置变化过大，请核对标板固定情况")
                if view["initialRmsPx"]<2. and observed[2,2]<-.92:B=observed
            if view["accepted"]:
                accepted+=1
                previous_stamp=view["stampNS"]
        transfer._clear(np.vstack((q,cmd)),opening)
        take.progress(accepted,GOAL,"正在计算多高度巡拍路线和高位回程")
        points=plan(start,B,K,D,opening,cap,self.cancelled)
        ready=False
        missed=0
        for step,goal in enumerate(points[:LIMIT-(2 if raised else 1)],3 if raised else 2):
            if self.cancelled():raise InterruptedError
            take.progress(step,max(step,GOAL),f"巡拍第 {step} 位 · 已采 {accepted} 个独立视角")
            self.trace.mark(f"view-{step}")
            self.move(goal)
            if self.host.cancel.wait(.12):raise InterruptedError
            # Wait on the frame stream instead of discarding an otherwise
            # valid viewpoint if a short move lands inside the de-dup window.
            row=take(max(time.monotonic_ns(),previous_stamp+180_000_000),
                     self.pose_at,timeout=.85)
            self.log(step,row)
            if "initialBoardToCameraMM" in row:
                observed=wrist.tool(row["qDeg"])@wrist.A@np.asarray(row["initialBoardToCameraMM"])
                if np.linalg.norm((observed-B)@CENTER)>32.:
                    raise ValueError("固定标板相对桌面位置变化过大，已保持")
                missed=0
            else:
                missed+=1
                if missed>=2:raise ValueError("连续两处看不清标板，已保持 · "+row["reason"])
            if row["accepted"]:
                accepted+=1
                previous_stamp=row["stampNS"]
                ready=bool(row["ready"])
            if ready and accepted>=GOAL:break
        # No return is attempted after a stop, lost tracking or a fault.
        take.progress(step,max(GOAL,step),f"已采 {accepted} 个独立视角，正在返回巡拍高位")
        self.trace.mark("return")
        self.move(start)
        take.progress(step,max(GOAL,step),f"巡拍已回位 · 正在复算 {accepted} 个视角")
