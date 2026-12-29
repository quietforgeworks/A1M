"""Read-only USB-C effort telemetry. No command, torque limit, or control-loop changes."""
import csv,time,threading
from collections import deque
from pathlib import Path
import numpy as np
from ..kinematics import ArmKinematics

def summarize(t,xyz,tau,gravity,jac,grip,onset,axis=None):
    # Project on the unit joint torque vector for a load along the port normal.
    # This has torque units, not newtons, and includes friction/inertia.
    axial=xyz[:,2] if axis is None else xyz@axis
    pre=(t>=onset-.42)&(t<onset)
    post=t>=onset
    if pre.sum()<2 or post.sum()<3:return dict(status="insufficient_samples")
    residual=tau-gravity
    change=residual-np.median(residual[pre],axis=0)
    score=-np.sum(jac*change,axis=1)/np.maximum(np.linalg.norm(jac,axis=1),1.e-9)
    trace=score[post]
    if len(trace)>12:
        trace=np.median(np.lib.stride_tricks.sliding_window_view(np.pad(trace,(1,1),mode='edge'),3),axis=1)
    peak=int(np.argmax(trace))
    end=float(np.median(trace[-max(2,len(trace)//5):]))
    return dict(status="measured",load_break=synchronized_unload(t[post],axial[post],score[post]),samples=int(post.sum()),hz=float(1/np.median(np.diff(t))),
        max_gap_ms=float(np.diff(t).max()*1000),peak_nm=float(trace[peak]),
        peak_after_s=float(t[post][peak]-onset),tail_nm=end,fall_nm=float(trace[peak]-end),
        axial_travel_mm=float(np.median(axial[pre])-axial[-1]),
        z_travel_mm=float(np.median(xyz[pre,2])-xyz[-1,2]),
        wrist_range_nm=np.ptp(tau[post,4:7],axis=0).tolist(),
        grip_range_nm=float(np.ptp(grip[post])))

def map_feedback_times(stamps,before_ns,native_ns,after_ns):
    """Map fresh native motor reception times through a simultaneous clock pair."""
    if len(stamps)!=7 or not 0<=after_ns-before_ns<=1_000_000:return None
    if min(stamps)<=0 or max(stamps)>native_ns or native_ns-min(stamps)>45_000_000:return None
    if max(stamps)-min(stamps)>15_000_000:return None
    offset=(before_ns+after_ns)//2-native_ns
    return tuple(int(s+offset) for s in stamps)

class EffortTrace:
    def __init__(self,arm,path,record):
        self.arm=arm;self.path=Path(path).with_suffix('.torque.csv')
        self.record=record;self.done=threading.Event()
        self.samples=deque(maxlen=900);self.lock=threading.Lock()
        self.pose_samples=deque(maxlen=128)
        # Bounded, time-paired Robotune references for distinguishing a
        # completed move from an active reference tracking failure.
        self.references=deque(maxlen=1100)
        self.clock_rejected=0
        self.error=None;self.onset=None
        self.stage='approach'
        self.worker=threading.Thread(target=self._run,name='usbc-effort',daemon=True)
    def __enter__(self):
        self.kin=ArmKinematics.from_config(self.arm.config)
        self.worker.start()
        return self
    def __exit__(self,*args):
        self.done.set();self.worker.join(1.)
    def pose_at(self,stamp_ns):
        # Pair only measured samples on the same monotonic clock. Never
        # extrapolate across a feedback gap or use a commanded endpoint.
        # Native bus stamps and Python monotonic time have different epochs
        # on macOS. Use converted per-axis reception times when available.
        with self.lock:
            if getattr(self,'pose_samples',None):
                newest=[None]*7
                result=np.empty(7)
                pending=set(range(7))
                for stamps,q in reversed(self.pose_samples):
                    for i in list(pending):
                        if stamps[i]>stamp_ns:
                            newest[i]=(stamps[i],q[i])
                            continue
                        if newest[i] is None:return None
                        end,value=newest[i]
                        span=end-stamps[i]
                        if not 0<span<45_000_000:return None
                        result[i]=q[i]+(value-q[i])*(stamp_ns-stamps[i])/span
                        pending.remove(i)
                    if not pending:
                        return np.degrees(result) if np.isfinite(result).all() else None
                return None
        # Compatible with saved traces carrying already-aligned sample timestamps.
        t=stamp_ns*1e-9
        with self.lock:
            pair=None
            newer=None
            for row in reversed(self.samples):
                if row[0]<=t:
                    pair=(row,newer)
                    break
                newer=row
        if pair is None:return None
        left,right=pair
        if right is None or not 0<right[0]-left[0]<.045:return None
        ratio=(t-left[0])/(right[0]-left[0])
        return np.degrees((1-ratio)*np.asarray(left[1])+ratio*np.asarray(right[1]))

    def mark(self,name):
        self.stage=name
        if name in ('advance','seat','press'):self.onset=time.monotonic()
    def _run(self):
        try:
            with self.path.open('w',newline='') as out:
                w=csv.writer(out)
                w.writerow(['monotonic_ns','stage','sequence']+
                    [f'{k}{i}' for k in ('stamp_ns_','q_rad_','dq_rad_s_','tau_Nm_','cmd_rad_') for i in range(1,8)]+
                    ['grip_stamp_ns','grip_open','grip_tau_Nm','reader_ns','clock_span_ns']+
                    [f'{k}{i}' for k in ('feedback_ns_','motor_q_','motor_dq_','tau_ff_','kp_','kd_') for i in range(1,8)])
                last=None
                last_host=None
                prev_sequence=-1
                while not self.done.is_set():
                    self.arm.wait_feedback(prev_sequence,.025)
                    if self.done.is_set():break
                    with self.arm._lock:
                        prev_sequence=self.arm._feedback_sequence
                        snap=self.arm._snapshot
                        if not snap or not snap.all_arm_ready:continue
                        stamp=tuple(j.stamp_ns for j in snap.arm)
                        if last and any(n<=o for n,o in zip(stamp,last)):continue
                        seq=self.arm._feedback_sequence
                        before=time.monotonic_ns()
                        native=self.arm._bus.feedback_clock_ns()
                        after=time.monotonic_ns()
                        host=map_feedback_times(stamp,before,native,after)
                        if host is None or (last_host and any(a<=b for a,b in zip(host,last_host))):
                            self.clock_rejected+=1
                            continue
                        last_host=host
                        ns=sorted(host)[3]
                        rt=getattr(self.arm,'_rt',None)
                        motor=rt.output if rt is not None else None
                        rec=self.arm.current_recording_sample()
                        gs=snap.gripper.stamp_ns if snap.gripper else None
                    if not rec:continue
                    last=stamp
                    q=rec['observation.state'][:7]
                    effort=rec['observation.effort']
                    stage=self.stage
                    with self.lock:
                        self.samples.append((ns/1e9,q,effort))
                        self.pose_samples.append((host,q))
                        if motor is not None:
                            self.references.append((ns/1e9,motor[:,0].copy(),motor[:,1].copy()))
                        else:
                            command=np.asarray(rec['action'][:7],float)
                            t=ns/1e9
                            previous=self.references[-1] if self.references else None
                            if previous is not None and 0<t-previous[0]<=.045:
                                velocity=(command-previous[1])/(t-previous[0])
                                self.references.append((t,command,velocity))
                            else:self.references.append((t,command,np.zeros(7)))
                    row=[ns,stage,seq,*stamp,*q,*rec['observation.velocity'],*effort[:7],
                         *rec['action'][:7],gs,rec['observation.state'][7],effort[7],after,after-before,
                         *host,*(motor.T.ravel().tolist() if motor is not None else [None]*35)]
                    w.writerow(row)
                    tape=self.record()
                    if tape is not None:
                        tape.event(dict(event='usb_effort',sample_ns=ns,stage=stage,sequence=seq,
                          joint_stamp_ns=stamp,feedback_ns=host,grip_stamp_ns=gs,q_rad=q,dq_rad_s=rec['observation.velocity'],
                          motor_mit=motor,clock_span_ns=after-before,
                          effort_nm=effort,grip_open=rec['observation.state'][7],cmd_rad=rec['action'][:7]))
        except Exception as exc:self.error=str(exc)
    def summary(self,axis=None,cfg=None):
        # Called from the task thread only, after motion, before jaw opening.
        if self.error:return dict(status='unavailable',message=self.error)
        if self.onset is None:return dict(status='no_stroke')
        with self.lock:rows=[row for row in self.samples if row[0]>=self.onset-.45]
        if len(rows)<6:return dict(status='insufficient_samples')
        ts,qs,effort=map(np.asarray,zip(*rows))
        grav=np.array([self.kin.gravity_torque(q) for q in qs])
        axis=np.array([0.,0.,1.]) if axis is None else np.asarray(axis,float)
        norm=np.linalg.norm(axis)
        if not np.isfinite(norm) or norm<1.e-8:return dict(status='invalid_axis')
        axis=axis/norm
        if cfg is None:cfg=dict(tip_mm=150.76,tip_side_mm=0.,tip_cross_mm=0.)
        xyz,jac=map(np.array,zip(*(tool_projection(q,axis,cfg) for q in qs)))
        return summarize(ts,xyz,effort[:,:7],grav,jac,effort[:,7],self.onset,axis)

def synchronized_unload(t,z,projection):
    """Look for axial travel *during* loss of resistance, not a free-space torque peak."""
    t,z,projection=map(np.asarray,(t,z,projection))
    if (len(t)<12 or len(z)!=len(t) or len(projection)!=len(t)
        or not np.isfinite([t,z,projection]).all() or np.any(np.diff(t)<=0)):
        return None
    best=None
    for i in range(3,len(t)-4):
        j=int(np.searchsorted(t,t[i]+.16))
        if j+2>=len(t):break
        if max(np.diff(t[i-2:j+3]))>.045:continue
        fall=float(np.median(projection[i-2:i+1])-np.median(projection[j:j+3]))
        travel=float(np.median(z[i-2:i+1])-np.median(z[j:j+3]))
        if travel<1.5 or fall<.15:continue
        if best is None or fall>best['drop_nm']:
            best=dict(start_s=float(t[i]),end_s=float(t[j]),drop_nm=fall,travel_mm=travel)
    return best

def tool_projection(q,axis,cfg):
    """Measured grip offset and current hole normal, in table coordinates."""
    from model import fk
    from transfer import OBS
    p,r,J=fk(q+OBS,float(cfg['tip_mm']),True)
    offset=r[:,1]*cfg['tip_side_mm']+r[:,2]*cfg['tip_cross_mm']
    jac=J[:3]+np.cross(J[3:].T,offset).T
    return p+offset,axis@jac

def sustained_load(summary):
    """Only select the existing slower finishing rate, never increase torque."""
    if not summary or summary.get('status')!='measured':return False
    if summary.get('samples',0)<12 or summary.get('max_gap_ms',float('inf'))>45:return False
    peak=summary.get('peak_nm',0.)
    return bool(not summary.get('load_break') and peak>.15 and
                summary.get('tail_nm',0.)>=.85*peak)
