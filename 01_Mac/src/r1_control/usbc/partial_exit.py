"""A retained partial connector may be left in place, never credited as seated."""
import numpy as np
from .seating import recent_three
from .insertion_guard import _stationary
from .torque import tool_projection

def retained(job,now):
    review=getattr(job,'_stationary_review',None)
    if (not review or not getattr(job,'partial_stop',None) or job.partial_stop is not job.baseline
        or not job.axial_latched or not job.crossed_rim or job.occupied
        or job.effort is None or job.effort.error or not job.grip_ready()
        or job.grip_slip.status!='stable' or job.d.cancel.is_set()):return False
    rows=list(job.seats.samples)
    e=job.seat_estimate
    if (not recent_three(rows,now,age_ns=150_000_000,span_ns=200_000_000)
        or rows[0].stamp<=review[0] or now-review[0]<280_000_000
        or not e or e.phase!='captured' or not e.shortened or e.confidence<.70
        or not 0<=now-e.stamp_ns<150_000_000 or e.depth_mm is None
        or not 2.5<=e.depth_mm<job.cfg['seat_depth_mm']-.65
        or not (e.gain_px and e.gain_px>=5.8 and e.ratio_drop and e.ratio_drop>=.125)
        or not all(s.source=='marks' and not s.obstructed and s.hidden and s.entering
            and s.visible_metal_px is None and abs(s.side)<.035 and .50<s.separation<.61
            and 6<=(s.dark_run_px or 0)<=11 and (s.sleeve_quality or 0)>=.80 for s in rows)
        or np.ptp([s.span for s in rows])>.65 or np.ptp([s.side for s in rows])>.006
        or np.ptp([s.separation for s in rows])>.012):return False
    if not _stationary(job.arm.read()):return False
    trace=job.effort
    with trace.lock:
        window=[row for row in trace.samples if 0<=now*1e-9-row[0]<=.20]
    if len(window)<14:return False
    t,q,tau=map(np.asarray,zip(*window))
    if (now*1e-9-t[-1]>.04 or np.ptp(t)<.15 or np.min(np.diff(t))<=0 or
        np.max(np.diff(t))>.045 or job.free_bias is None):return False
    n=job.baseline[-1]
    p,j=map(np.asarray,zip(*(tool_projection(a,n,job.cfg) for a in q)))
    norm=np.linalg.norm(j,axis=1)
    if not (np.min(norm)>1e-9 and np.linalg.norm(np.ptp(p,axis=0))<.15):return False
    g=np.array([trace.kin.gravity_torque(a) for a in q])
    ratio=job.d.arm._rt.params['gravity_ratio']
    def score(bias):
        return np.abs(np.sum(j*(tau[:,:7]-bias),axis=1)/norm)
    # After measured hold, require quiet compensated effort AND the original
    # pre-contact high-load guard. Never re-zero at the stalled position.
    residual=score(g*ratio)
    return bool(np.max(score(g+job.free_bias))<.85 and np.max(residual)<.48
                and np.median(residual)<.30)
