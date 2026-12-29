"""A verified motion segment sampled by the controller, and bound by a controller lease."""
from dataclasses import dataclass, field
import math
import numpy as np

ALLOWED = frozenset(("approach","lower","test_lift","lift","transfer","replace","back_out","return_empty","return","upright","upright_transition"))
LOADED = frozenset(("test_lift","lift","transfer","replace"))
CONTACT = frozenset(("lower","test_lift","replace"))
LEASE_S = .45
LAG_RAD = math.radians(2.952)
RESERVE_RAD = math.radians(2.)
MAX_POINT_DELTA_RAD = math.radians(.325)
def stationary_tracking_ok(phase, error, *, arrival=False):
    """Stopped, known joint bias is not a new target or a re-anchoring."""
    limits=np.full(7,math.radians(1.25),dtype=float)
    limits[1]=math.radians(2.35 if phase in LOADED else (1.50 if arrival else 1.25))
    e=np.asarray(error,dtype=float)
    return e.shape==(7,) and np.isfinite(e).all() and bool(np.all(np.abs(e)<=limits))


@dataclass(slots=True)
class BufferedPhase:
    kind: str
    tag: str
    points: np.ndarray
    sample_dt: float
    created: float
    lease: float
    speed_limit: float
    position: float = 0.
    grip_key: tuple = ()
    gripper_q_start: float | None = None
    held_since: float | None = None
    settled_since: float | None = None
    endpoint_since: float | None = None
    last_track_deg: float | None = None
    status: str = "running"
    reason: str = ""
    stop_detail: dict = field(default_factory=dict)
    ticks: int = 0
    pace: float = 1.
    intervals: list = field(default_factory=list)
    previous_tick: float | None = None
    last_bus_send: float | None = None
    bus_intervals_ms: list = field(default_factory=list)
    feedback_limit: float = 1.5

    @property
    def end(self):return self.points[-1]

    def stop(self, reason):
        self.status="stopped"; self.reason=reason

    def _tracking_stop(self,reason,q_meas,dq_meas,q_cmd,candidate,tracking_limit):
        cmd_delta=np.abs(candidate-q_cmd)
        measured_error=np.abs(candidate-q_meas)
        cmd_axis=int(np.argmax(cmd_delta))
        feedback_axis=int(np.argmax(measured_error))
        self.stop_detail={
            "command_delta_deg":np.degrees(cmd_delta).round(3).tolist(),
            "tracking_error_deg":np.degrees(measured_error).round(3).tolist(),
            "joint_velocity_rad_s":np.asarray(dq_meas).round(4).tolist(),
            "joint_actual_deg":np.degrees(q_meas).round(4).tolist(),
            "joint_last_cmd_deg":np.degrees(q_cmd).round(4).tolist(),
            "joint_next_cmd_deg":np.degrees(candidate).round(4).tolist(),
            "command_delta_axis":cmd_axis+1,"tracking_error_axis":feedback_axis+1,
            "command_limit_deg":round(math.degrees(MAX_POINT_DELTA_RAD),3),
            "tracking_limit_deg":tracking_limit,
        }
        self.stop(reason)

    def renew(self,now):
        if self.status=="running":
            # A late renewal never restarts a previously expired phase.
            if now>self.lease:self.stop("lease expired")
            else:self.lease=now+LEASE_S

    def note_bus_send(self,now):
        if self.last_bus_send is not None:
            self.bus_intervals_ms.append(1000.*(now-self.last_bus_send))
        self.last_bus_send=now

    def report(self):
        quantiles=(np.percentile(self.intervals,[50,95,99]).round(3).tolist()
                   if len(self.intervals)>2 else [])
        bus=np.array(self.bus_intervals_ms,dtype=float)
        max_i=int(np.argmax(bus)) if len(bus) else -1
        send_diag={"max_ms":float(round(bus[max_i],2)) if max_i>=0 else None,
                   "next_ms":float(round(bus[max_i+1],2)) if 0<=max_i<len(bus)-1 else None,
                   "over_20ms":int(np.count_nonzero(bus>20))}
        return {"tag":self.tag,"phase":self.kind,"status":self.status,
                "bus_send":send_diag,
                "reason":self.reason,"stop_detail":self.stop_detail,"target_count":len(self.points),"last_track_deg":self.last_track_deg,
                "ticks":self.ticks,"interval_ms":quantiles,"progress":self.position/max(1,len(self.points)-1)}

    def advance(self, now, dt, q_meas, dq_meas, q_cmd, feedback_ok):
        """At most one nominal advance per tick; no catch-up and no write on stop."""
        if self.status!="running":return q_cmd
        if now>self.lease:
            self.stop("lease expired");return q_cmd
        planned=(len(self.points)-1)*self.sample_dt
        # The 100 Hz nominal sampler runs with real bus cost, and deliberate
        # tracking slow-down can multiply loaded duration without stalling.
        # Only moving progress gets this larger bounded budget.
        budget=min(100.,(4.0*planned+3.) if self.kind in LOADED else (2.*planned+3.))
        if self.position<len(self.points)-1 and now-self.created>budget:
            self.stop("phase motion deadline");return q_cmd
        if (not feedback_ok or not np.isfinite(q_meas).all() or not np.isfinite(dq_meas).all()
                or np.max(np.abs(dq_meas))>self.feedback_limit):
            self.stop("feedback or speed guard");return q_cmd
        if np.max(np.abs(dq_meas))>=self.feedback_limit:
            self.stop("feedback speed hold");return q_cmd
        self.ticks+=1
        if self.previous_tick is not None:
            self.intervals.append(1000*(now-self.previous_tick))
        self.previous_tick=now
        self.last_track_deg=round(math.degrees(float(np.max(np.abs(q_meas-q_cmd)))),2)
        if self.position>=len(self.points)-1:
            if self.endpoint_since is None:self.endpoint_since=now
            if now-self.endpoint_since>(2.2 if self.kind in LOADED else 1.8):
                self._tracking_stop("endpoint not settled",q_meas,dq_meas,q_cmd,self.end,None);return q_cmd
            if (stationary_tracking_ok(self.kind,q_meas-self.end,arrival=True)
                    and np.max(np.abs(dq_meas))<.075):
                if self.settled_since is None:self.settled_since=now
                if now-self.settled_since>=.08:self.status="complete"
            else:self.settled_since=None
            return q_cmd
        mismatch=np.abs(q_meas-q_cmd)
        load=float(mismatch[1]) if self.kind in LOADED else 0.
        def smooth(x):
            x=min(1.,max(0.,x))
            return x*x*x*(10.+x*(-15.+6.*x))
        desired=min(1.-.64*smooth((float(np.max(mismatch))-math.radians(2.32))/math.radians(.59)),
                    1.-.56*smooth((load-math.radians(1.72))/math.radians(1.19)))
        tp=min(max(dt,0.),self.sample_dt)
        tau=.075 if desired<self.pace else .18
        self.pace+=(1.-math.exp(-tp/tau))*(desired-self.pace)
        u=min(len(self.points)-1., self.position+self.pace*tp/self.sample_dt)
        i=int(u)
        q=self.end if i==len(self.points)-1 else self.points[i]+(u-i)*(self.points[i+1]-self.points[i])
        if (np.max(np.abs(q-q_cmd))>MAX_POINT_DELTA_RAD+1.e-8
                or np.max(np.abs(q-q_meas))>LAG_RAD):
            if self.held_since is None:self.held_since=now
            if now-self.held_since>=1.4:
                self._tracking_stop("tracking stalled",q_meas,dq_meas,q_cmd,q,round(math.degrees(LAG_RAD),3))
            return q_cmd
        self.held_since=None
        self.position=u
        return q


def validate_samples(points,lo,hi,dt,peak):
    q=np.array(points,dtype=float,copy=True)
    if (q.ndim!=2 or q.shape[1]!=7 or not 6<=len(q)<=6001 or
            not np.isfinite(q).all() or np.any(q<=lo+RESERVE_RAD) or np.any(q>=hi-RESERVE_RAD)):
        raise ValueError("invalid phase points or joint reserve")
    v=np.diff(q,axis=0)/dt
    a=np.diff(v,axis=0)/dt
    if (np.max(np.abs(v))>min(peak,math.radians(32.)) or
            np.max(np.abs(a))>math.radians(85.) or
            np.max(np.abs(np.diff(q,axis=0)))>MAX_POINT_DELTA_RAD):
        raise ValueError("buffered phase exceeds configured trajectory bounds")
    if max(np.max(np.abs(v[0])),np.max(np.abs(v[-1])))>.015:
        raise ValueError("phase must begin and end at rest")
    q.flags.writeable=False
    return q
