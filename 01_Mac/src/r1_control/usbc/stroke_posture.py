"""Posture selection using the measured 100 Hz rev488 free-motion model.

rank_views may promote an already enumerated approach solution. select_stroke
may replace a *not yet submitted* pure-axis route by one smooth elbow arc.
Neither is a controller, a source of force or a permit to advance.
"""
from __future__ import annotations
from functools import lru_cache
from pathlib import Path
from time import perf_counter
import hashlib
import json
import math

import numpy as np
from scipy.interpolate import CubicSpline

from r1_control.rev123 import DT, geometry_core
from r1_control.rev123_path import RobotunePath
from r1_control.usbc.axial_posture import _axis_trace, _null_direction
from r1_control.usbc.path_safety import verify_usb_trace
from r1_control.usbc.view_recovery import wrist_cost
from transfer import OBS

_DIGEST = '87da3e2408f1e5eaef6fbbf20d5095015e61d14d0fc4ae2aef90a61761d9d624'
_PLAY = np.array([.35, 1., 2.5, 6., 14.])[:, None]
_OFFSETS = np.vstack((np.eye(7), -np.eye(7))) * 1.e-5
_A, _B = [v.ravel().astype(float) for v in np.meshgrid(np.arange(-24, 25, 2), np.arange(-12, 13))]
_ZERO = int(np.argmin(abs(_A) + abs(_B)))
_FAILED = (ValueError, RuntimeError, TypeError, ArithmeticError, AttributeError, IndexError, KeyError, OSError)


@lru_cache(maxsize=1)
def _coefficients():
    data = Path(__file__).with_name('servo_response.json').read_bytes()
    if hashlib.sha256(data).hexdigest() != _DIGEST:
        raise ValueError('unknown response model')
    doc = json.loads(data)
    matrix = np.asarray(doc['coef'], float)
    if (doc['version'] != 2 or doc['rate_hz'] != 100 or abs(DT-.01) > 1.e-9
            or matrix.shape != (85, 7) or not np.isfinite(matrix).all()):
        raise ValueError('unsupported fit')
    return matrix[35:70], matrix[70:]


def _error(q, memory):
    """Predicted terminal q_ref - q_measured, in milliradians, at rest."""
    lag, posture = _coefficients()
    poses = np.atleast_2d(q)
    state = np.c_[np.ones(len(poses)), np.sin(poses), np.cos(poses)]
    return np.clip(memory.reshape(-1, 35) @ lag + state @ posture, -9., 9.)


def _jacobians(engine, angles, tool):
    q = np.atleast_2d(angles)[:, None, :] + _OFFSETS
    p = engine.batch_fk(q.reshape(-1, 7), OBS, tool)[:, :3].reshape(len(q), 14, 3)
    # metres/radian = millimetres per milliradian.
    return (p[:, :7] - p[:, 7:]) / 2.e-5


T=_PLAY
A,B=[v.ravel() for v in np.meshgrid([-22,-16,-8,0,8,16,22],[-10,-7,-4,0,4,7,10])]
Z=int(np.argmin(abs(A)+abs(B)))
def _long_view(rows,cmd,tool,spec,cap):
    if (len(rows)<2 or spec.confidence not in ('multiview','upright_observation')
        or not 8.<=spec.height<=24. or abs(spec.depth-5.5)>.001 or cap<=0.):return None
    n=np.asarray(spec.normal)
    K=geometry_core()
    current=K.fk(cmd+OBS,tool)[:3,3]*1000.+[0.,0.,26.]
    if n[2]<.96 or not .99999<=np.linalg.norm(n)<=1.00001 or (current-spec.center)@n<23.:return None
    prm=K.params()
    pre,end,R,hover=[np.asarray([r[i] for r in rows]) for i in range(1,5)]
    c=np.array([r[0]-rows[0][0] for r in rows])
    hi=prm['hi']-np.maximum(OBS,0.)
    lo=prm['lo']+np.maximum(-OBS,0.)
    margin=np.minimum(np.minimum(pre,end)-lo,hi-np.maximum(pre,end)).min(axis=1)
    speed=np.maximum(.001,np.minimum(cap,prm['joint_vel']))
    travel=np.max(abs(pre-cmd)/speed,axis=1)
    turn=np.linalg.norm(R-R[0],axis=(1,2))
    good=((margin>np.deg2rad(4.6))&(travel<travel[0]+2.2)&(c<=2.7)
           &(np.linalg.norm(hover-hover[0],axis=1)<.0001)&(turn<.001))
    good[0]=True
    idx=np.flatnonzero(good)
    if len(idx)<2:return None
    c=c[idx];pre=pre[idx];end=end[idx]
    risk=np.array([wrist_cost(np.stack([p,e])) for p,e in zip(pre,end)])
    J=K.batch_fk((end[:,None,:]+_OFFSETS).reshape((-1,7)),OBS,tool).reshape(len(idx),14,12)
    jac=(J[:,:7]-J[:,7:])/2.e-5
    _,sing,v=np.linalg.svd(jac.transpose(0,2,1),full_matrices=False)
    null=v[:,-1]
    length=spec.depth+spec.height
    d=(end-pre)*1000.
    d-=null*(d*null).sum(1)[:,None]
    # Compute the play state at the beginning of the last ~10 mm, then
    # again in the vicinity of the lip and at the planned terminal depth.
    x=np.clip(1000.*(pre-cmd)[:,None,:],-T,T)
    stroke=min(10.,length)
    start=np.clip(x+d[:,None,:]*(1.-stroke/length),-T,T)
    step=d*(stroke/length)
    linear=step[:,None,:]+null[:,None,:]*A[None,:,None]
    curve=null[:,None,:]*4.*B[None,:,None]
    m=np.zeros_like(linear);np.divide(linear+curve,2.*curve,out=m,where=abs(curve)>1.e-9)
    m=np.clip(m,0.,1.)
    def estimate(f):
        u=np.minimum(m,f)
        mid=u*(linear+(1.-u)*curve)
        change=f*(linear+(1.-f)*curve)
        peak=np.clip(start[:,None,:,:]+mid[:,:,None,:],-T,T)
        state=np.clip(peak+(change-mid)[:,:,None,:],-T,T)
        K1,K2=_coefficients()
        posture=np.c_[np.ones(len(end)),np.sin(end),np.cos(end)]@K2
        error=np.clip(state.reshape(-1,len(A),35)@K1+posture[:,None,:],-9.,9.)
        position=-error@jac[:,:,:3]
        lag=position@n
        shift=position-lag[:,:,None]*n
        return lag,shift,np.linalg.norm(shift,axis=2),np.linalg.norm(error*prm['kp'],axis=2)
    lag,side,y,tau=estimate(1.)
    crossing,near,r,_=estimate(1.-spec.depth/stroke)
    change=np.linalg.norm(side-near,axis=2)
    at=m*(linear+curve*(1.-m));absdelta=abs(at)+abs(linear-at)
    work=absdelta@prm['coulomb']
    joint=np.linalg.norm(absdelta,axis=2)
    spring=np.linalg.norm(linear*prm['kp'],axis=2)
    speed=np.linalg.norm((abs(linear)+abs(curve))*prm['kp'],axis=2)
    valid=((work<=work[:,Z,None]*1.15)&(joint<=joint[:,Z,None]*1.2)
        &(spring<=spring[:,Z,None]*1.2)&(speed<=spring[:,Z,None]*2.1)
        &(tau<=tau[:,Z,None])&(lag>=.04)&(y<=y[:,Z,None]+.12))
    valid[:,Z]=True
    score=abs(lag-.10)+.175*y+.17*r+.50*change+.10*abs(lag-crossing)
    score=np.where(valid,score,99.)
    k=np.argmin(score,axis=1)
    i=np.arange(len(idx))
    price=score[i,k]+.065*c+.22*risk+.05*abs(lag[:,Z]-.15)
    eligible=((risk<.5)&(lag[0,k[0]]>.40)&(sing[:,-2]>.001)&(sing[:,-1]<1.e-6)&(price<price[0]-.11)
        &(lag[i,k]<lag[0,k[0]]-.12)&(lag[i,k]>.04)&(y[i,k]<.8)&(change[i,k]<.45))
    if not np.any(eligible):return None
    j=np.argmin(np.where(eligible,price,np.inf))
    # Avoid unnecessary high-view reconfiguration for a small remaining
    # advantage. A short recovered approach is evaluated separately.
    if c[j]>1.65 or (spec.height>=18. and lag[0,k[0]]<=.65 and lag[j,k[j]]>.25):
        return None
    return int(idx[j]),float(lag[0,k[0]]),float(lag[j,k[j]]),float(c[j])

def _rank(rows, q, tool, spec, cap, extra):
    if spec.height>10.:return _long_view(rows,q,tool,spec,cap)
    if (len(rows) < 2 or spec.confidence not in ('multiview', 'upright_observation')
            or abs(spec.depth-5.5) > .00001 or not 8. <= spec.height <= 24.
            or not 0. < cap or not 0. <= extra <= 1.65):
        return None
    engine = geometry_core()
    normal = np.asarray(spec.normal, float)
    p = 1000.*engine.fk(q+OBS, tool)[:3, 3] + [0., 0., 26.]
    if (not .99999 <= np.linalg.norm(normal) <= 1.00001 or normal[2] < .95
            or not float((p-spec.center) @ normal) > 23.):
        return None
    params = engine.params()
    limit = np.minimum(cap, params['joint_vel'])
    initial = rows[0][1]
    travel = float(np.max(abs(initial-q) / limit))
    lo = params['lo'] + np.maximum(0., -OBS)
    hi = params['hi'] - np.maximum(0., OBS)
    pool = [0]
    for i, (cost, pre, end, rot, hover) in enumerate(rows[1:], 1):
        if (cost-rows[0][0] > extra or np.max(abs(pre-initial)) > 1.30
                or np.linalg.norm(rot-rows[0][3]) > .0003
                or np.linalg.norm(hover-rows[0][4]) > .0001
                or np.max(abs(pre-q)/limit) > travel+extra
                or np.min(np.minimum(np.minimum(pre, end)-lo, hi-np.maximum(pre, end))) < math.radians(5.)
                or wrist_cost(np.vstack([pre, end])) > .40):
            continue
        pool.append(i)
    if len(pool) < 2:
        return None
    pre, end = [np.stack([rows[i][j] for i in pool]) for j in (1, 2)]
    setup = np.clip((pre-q)[:, None, :]*1000., -_PLAY, _PLAY)
    arc = (end-pre)[:, None, :]*1000.
    jac = _jacobians(engine, end, tool)
    def predict(fraction):
        memory = np.clip(setup + arc*fraction, -_PLAY, _PLAY)
        e = -np.einsum('ij,ijk->ik', _error(end, memory), jac)
        z = e @ normal
        lateral = e-z[:, None]*normal
        return z, lateral, np.linalg.norm(lateral, axis=1)
    z, lat, side = predict(1.)
    cross, cross_lat, side0 = predict(spec.height/(spec.height+spec.depth))
    # A projected gain cannot improve an already-good nominal endpoint.
    if not z[0] > .65:
        return None
    delta = np.linalg.norm(lat-cross_lat, axis=1)
    # The latest close view supports a more local estimate. Penalize
    # a gain which depends on a single fitted cross-axis interaction.
    diagonal, pose = _coefficients()
    same_joint = diagonal.reshape(5,7,7).diagonal(axis1=1,axis2=2)
    own = (np.clip(arc,-_PLAY,_PLAY)*same_joint).sum(axis=1)
    own += np.c_[np.ones(len(end)),np.sin(end),np.cos(end)] @ pose
    approx = -np.einsum('ij,ijk->ik',own,jac) @ normal
    cost = np.array([rows[i][0]-rows[0][0] for i in pool])
    merit = abs(z-.10) + .43*delta + .10*side + .07*side0 + .12*abs(cross-z) + .05*cost + .25*abs(approx-.10) + .025*np.linalg.norm(pre-q,axis=1)
    ok = ((z >= .06) & (z < z[0]-.13) & (side <= .78) & (delta <= .25)
          & (merit < merit[0]-.06))
    if not np.any(ok):
        return None
    best = int(np.argmin(np.where(ok, merit, np.inf)))
    return pool[best], float(z[0]), float(z[best]), float(cost[best])


def rank_views(candidates, command, tool, spec, cap, poll, *, max_extra=1.65, log=None):
    """Before exit ranking, never prune, synthesize or modify the original rows."""
    poll()
    start = perf_counter()
    try:
        choice = _rank(candidates, np.radians(command), tool, spec, cap, max_extra)
        if spec.height<=10. and (choice is None or choice[1]-choice[2]<.20):
            alternate = _long_view(candidates,np.radians(command),tool,spec,cap)
            if alternate is not None:choice=alternate
    except _FAILED:
        choice = None
    poll()
    if choice is None:
        return candidates
    i, before, after, difference = choice
    if log:
        log('posture_view', order=i, predicted_before_mm=before, predicted_after_mm=after,
            cost_delta=difference, elapsed_ms=1000.*(perf_counter()-start))
    return [candidates[i], *candidates[:i], *candidates[i+1:]]


def _history(route, cfg, now):
    monitor = route.compliance
    if (monitor is None or monitor is not cfg.get('_lateral_monitor')
            or not .00025 < np.max(abs(route.measured_start-route.start)) < .009
            or monitor.trace.error or monitor.trace.stage != 'press'
            or monitor.carrier is None or monitor.carrier.base is None
            or getattr(monitor, 'capture_ready', False) or route.axis is None
            or route.axis[2] < .95 or not route.protect or route.kind != 'MoveL'
            or route.done or route.elapsed or route.departing or route.free_alignment
            or route.micro_step is not None or route.entry_rejected is not None
            or getattr(route, 'axial_posture', None) is not None
            or cfg.get('_precontact_recover') or cfg.get('_clear_pull')
            or not abs(cfg['seat_depth_mm']-5.5) < .00001):
        return None
    gate = route.entry_gate
    if gate is not None and (gate.crossed or gate.allow_entry or min(gate.gap_mm, gate.command_gap_mm) < 1.5):
        return None
    origin, _, face, _, normal = monitor.carrier.base
    if (not np.linalg.norm(normal-route.axis) < .001
            or not 1.5 < float((origin-face) @ normal) <= 6.05):
        return None
    with monitor.trace.lock:
        rows = tuple(monitor.trace.references)[-256:]
    if len(rows) < 50:
        return None
    stamps, angles, velocities = map(np.asarray, zip(*rows))
    if (angles.shape != (len(rows), 7) or not np.isfinite(stamps).all()
            or not np.isfinite(angles).all() or not np.isfinite(velocities).all()
            or np.min(np.diff(stamps)) <= 0. or np.max(np.diff(stamps)) > .045
            or not 0. <= now-stamps[-1] <= .09 or np.max(abs(angles[-1]-route.start)) > .0005
            or np.max(abs(velocities[-1])) > .04):
        return None
    # The fitted posture term is only fully excited after 40 mrad of
    # measured command sweep. On a cold near start the unknown history
    # must not select an elbow change from an unexcited model.
    increments=np.diff(angles,axis=0)*1000.
    if np.linalg.norm(increments,axis=1).sum()<40.:return None
    state = np.zeros((5, 7))
    for increment in increments:
        state = np.minimum(_PLAY, np.maximum(-_PLAY, state+increment))
    return state


def _options(route, memory, tool, engine):
    x, y = route.start, route.goal
    delta = (y-x)*1000.
    u = _null_direction(engine, x, tool)
    if u is None:
        return []
    direction = delta + _A[:, None]*u
    bow = 4.*_B[:, None]*u
    # Analytic turning point for each joint. A single quadratic bow can
    # change its sign at most once along the entire insertion.
    s = np.zeros_like(direction)
    np.divide(direction+bow, 2.*bow, out=s, where=abs(bow) > 1.e-12)
    s = np.clip(s, 0., 1.)
    at_turn = s*(direction+bow*(1.-s))
    peak = np.clip(memory + at_turn[:, None, :], -_PLAY, _PLAY)
    rest = np.clip(peak + (direction-at_turn)[:, None, :], -_PLAY, _PLAY)
    lag = _error(x+direction*.001, rest)
    linear = -lag @ _jacobians(engine, y, tool)[0]
    z = linear @ route.axis
    lateral = linear-z[:, None]*route.axis
    side = np.linalg.norm(lateral, axis=1)
    i = _ZERO
    params = engine.params()
    kp, friction = params['kp'], params['coulomb']
    total = abs(at_turn) + abs(direction-at_turn)
    work = total @ friction / max(1.e-9, abs(delta) @ friction)
    joint = np.linalg.norm(total, axis=1)/max(1.e-9, np.linalg.norm(delta))
    spring = np.linalg.norm(direction*kp, axis=1)/max(1.e-9, np.linalg.norm(delta*kp))
    rates = np.maximum(abs(direction+bow), abs(direction-bow))
    power = np.linalg.norm(rates*kp, axis=1)/max(1.e-9, np.linalg.norm(delta*kp))
    torque = np.linalg.norm(lag*kp, axis=1)
    distance = np.linalg.norm(lateral-lateral[i], axis=1)
    cost = z + .30*distance + .15*side
    mask = ((work <= 1.15) & (joint <= 1.20) & (spring <= 1.20) & (power <= 2.1)
            & (z >= .06) & (z < z[i]-.04) & (cost < cost[i]-.025)
            & (side <= side[i]+.12) & (torque <= torque[i]))
    if not .30 < z[i] < 2. or not np.any(mask):
        return []
    valid = np.flatnonzero(mask)
    result = []
    for k in valid[np.argsort(cost[valid])[:3]]:
        result.append((u, dict(a_mrad=float(_A[k]), b_mrad=float(_B[k]),
            predicted_before_mm=float(z[i]), predicted_after_mm=float(z[k]),
            side_before_mm=float(side[i]), side_after_mm=float(side[k]),
            spring_ratio=float(torque[k]/torque[i]), work_ratio=float(work[k]))))
    return result


def _retime(route, tool, engine, direction, option, *, pull=False):
    before = route.samples[:, 0]
    n = route.axis
    start, end = route.start, route.goal
    command = engine.fk(start+OBS, tool)
    goal = engine.fk(end+OBS, tool)
    distance = 1000.*float((command[:3, 3]-goal[:3, 3]) @ n)
    if not (8.<distance<15. if pull else 6.5<distance<12.):
        return None
    path = end-start
    phase = ((before-start) @ path)/(path @ path)
    if np.min(np.diff(phase)) < -1.e-6:
        return None
    phase = np.clip(phase, 0., 1.)
    a, b = option['a_mrad'], option['b_mrad']
    power=option.get('power',1)
    scale=((power+1)/power)**power*(power+1)
    amount = (a*phase + scale*b*phase**power*(1.-phase))*.001
    seed = before+np.outer(amount, direction)
    ix = np.unique(np.r_[0, np.searchsorted(phase, np.linspace(0., 1., 29 if power>1 else 13)), len(before)-1])
    ix = ix[ix < len(before)]
    change = []
    for j in ix:
        pose = engine.fk(before[j]+OBS, tool)
        solution = engine.solve(seed[j], OBS, tool, pose, math.radians(2.65))
        change.append(solution-seed[j])
    correction = CubicSpline(phase[ix], np.array(change))(phase)
    if np.max(abs(correction)) > .004:
        return None
    nodes = seed+correction
    nodes[0] = start
    if not a:
        nodes[-1] = end
    new = RobotunePath(nodes, route.measured_start, float(route.limits[0].max()),
                       'MoveL', protect=True, axis=n, minimum=route.duration, c3=bool(getattr(route,'spline',None)))
    if (not np.array_equal(new.limits, route.limits) or not np.array_equal(new.start, start)
            or new.duration > route.duration*(1.45 if option.get('verified_return') else 1.20)):
        return None
    first = _axis_trace(engine, before, tool, command, goal, n)
    second = _axis_trace(engine, new.samples[:, 0], tool, command, goal, n)
    if first is None or second is None:
        return None
    endpoint = first[-1]-second[-1]
    if np.linalg.norm(endpoint) > 2.e-6 or endpoint @ n > 1.e-8:
        return None
    def speed(points):
        return np.max(np.linalg.norm(np.diff(points, axis=0), axis=1)) / DT
    if speed(second) > min(.010 if pull else .006, speed(first)+1.e-6):
        return None
    for trace in new.validation_paths():
        verify_usb_trace(trace, 'USB-C 行程重排')
    if route.capture_clock is not None and not new.set_capture_clock(route.capture_clock[0]):
        return None
    new.lowest_tip = min(float(route.lowest_tip), 26.+1000.*float(np.min(second[:, 2])))
    if route.entry_gate is not None:
        new.protect_entry(route.entry_gate, tool, OBS)
    new.compliance = route.compliance
    new.calibrated_tool = tool.copy()
    new.calibrated_offsets = OBS.copy() if pull else route.calibrated_offsets.copy()
    return new


def select_stroke(route, cfg, now, poll, log):
    """Select only before dispatch. Cancel and interlock callbacks remain outside fallbacks."""
    poll()
    begun = perf_counter()
    try:
        history = _history(route, cfg, now)
        if history is None:
            return route
        tool = route.calibrated_tool
        engine = geometry_core()
        options = _options(route, history, tool, engine)
        if not options or options[0][1]['predicted_after_mm']>.18:
            from .stroke_curve import options as curves
            extra=curves(route,history,tool,engine)
            bound=options[0][1]['predicted_after_mm'] if options else 2.
            better=[v for v in extra if v[1]['predicted_after_mm']<bound-.04][:2]
            options=better+options+[v for v in extra if not any(v is b for b in better)][:1]
        if (cfg.get('_depth_recovery') or {}).get('source')=='verified_extraction':
            from .return_posture import motion_samples,history as accumulated
            with route.compliance.trace.lock:
                refs=tuple(route.compliance.trace.references)
            stamps,commands,velocity=map(np.asarray,zip(*refs))
            if (len(refs)>=50 and np.isfinite(commands).all() and np.isfinite(velocity).all()
                and np.max(abs(commands[-1]-route.start))<.0005
                and np.min(np.diff(stamps))>0. and np.max(np.diff(stamps))<=.045):
                preferred=motion_samples(route,accumulated(commands),engine,tool)
                options=preferred[:6]+options
    except _FAILED:
        return route
    for direction, option in options:
        poll()
        try:
            proposed = _retime(route, tool, engine, direction, option)
        except _FAILED:
            proposed = None
        if proposed is None:
            continue
        poll()
        if not cfg.get('_depth_recovery'):
            from .aperture_drift import preserve_line
            try:use_original=preserve_line(route,proposed,history)
            except _FAILED:use_original=True
            if use_original:
                log('preserve_aperture',elapsed_ms=1000.*(perf_counter()-begun))
                return route
        log('posture_stroke', **option, duration_before=route.duration,
            duration_after=proposed.duration, elapsed_ms=1000.*(perf_counter()-begun))
        return proposed
    return route

def select_pull(route,cfg,monitor,now,poll,log):
    """Choose only for a fresh, first lift after confirmed clamping.

    The current feedback, contact zero and exact withdrawal line remain
    unchanged. Never intervene in an interrupted pull or a recovery lift.
    """
    poll()
    begun=perf_counter()
    if (not monitor or route.axis is None or not route.protect or route.done or route.elapsed
        or route.entry_gate is not None or route.micro_step is not None or route.free_alignment
        or route.kind!='MoveL' or route.departing or route.compliance is not None
        or route.axis[2]>-.96 or np.linalg.norm(monitor.axis-route.axis)>.00001
        or not .00025<np.max(abs(route.start-route.measured_start))<.009
        or not 0.<=now-monitor.start<.120 or not 0.<=now-monitor.last<.045
        or monitor.trace.stage!='extract' or monitor.trace.error):return route
    try:
        with monitor.trace.lock:
            rows=tuple(monitor.trace.references)[-256:]
        if len(rows)<50:return route
        stamps,angles,velocities=map(np.asarray,zip(*rows))
        if (angles.shape!=(len(rows),7) or not np.isfinite(stamps).all()
            or not np.isfinite(angles).all() or not np.isfinite(velocities).all()
            or not 0.<=now-stamps[-1]<=.045 or np.max(np.diff(stamps))>.045
            or np.min(np.diff(stamps))<=0 or np.max(abs(angles[-1]-route.start))>.0005
            or np.max(abs(velocities[-1]))>.04):return route
        memory=np.zeros((5,7))
        for increment in np.diff(angles,axis=0)*1000.:
            memory=np.clip(memory+increment,-_PLAY,_PLAY)
        from .cartesian import tool_frame
        from .stroke_curve import options
        tool=tool_frame(cfg)
        engine=geometry_core()
        variants=options(route,memory,tool,engine,pull=True)
    except _FAILED:
        return route
    for direction,option in variants:
        poll()
        try:proposed=_retime(route,tool,engine,direction,option,pull=True)
        except _FAILED:continue
        if proposed is None:continue
        poll()
        log('withdraw_posture',**option,duration_before=route.duration,
            duration_after=proposed.duration,elapsed_ms=1000.*(perf_counter()-begun))
        return proposed
    return route

