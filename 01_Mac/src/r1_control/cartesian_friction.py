"""Directional friction candidates from a0cf8ca4-a3a0-488b-8e39-33e8a3bf3d3a."""

import math
from .cartesian_calibration import live_parameters


# In this report Fs == Fc and the viscous terms are zero, so the recorded
# Stribeck curves reduce to each directional magnitude times tanh(dq / 0.02).
# Last column is the rounded maximum reference speed in the Cartesian replay.
CURVES = {
    0: (0.45238915910653443, 0.17184412689848771, 0.086),
    1: (0.3200362998389471, 2.2376779754040483, 0.047),
    4: (0.31710845456896264, 0.09694622598740615, 0.084),
    5: (0.4652773398394322, 0.21424266365164465, 0.026),
}

WRIST_LIMIT = math.radians(30)
WRIST_FADE = math.radians(2)


def apply_cartesian_friction(torque, previous, command, measured, effort_limits, dt):
    """Add the recorded curves to the existing gravity command in place."""
    for axis, (positive, negative, speed) in CURVES.items():
        velocity = (float(command[axis]) - float(previous[axis])) / dt
        gravity = float(torque[axis])
        limit = float(effort_limits[axis])
        if not all(map(math.isfinite, (velocity, gravity, limit))) or abs(gravity) >= limit:
            continue

        # Fade above the measured Cartesian speed band to avoid extrapolating
        # the low-speed correction into unrelated moves.
        weight = min(1.0, max(0.0, 2.0 - abs(velocity) / speed))
        if axis == 5:
            position = max(abs(float(command[axis])), abs(float(measured[axis])))
            weight *= min(1.0, max(0.0, (WRIST_LIMIT - position) / WRIST_FADE))

        magnitude = positive if velocity > 0.0 else negative
        correction = weight * magnitude * math.tanh(velocity / 0.02)
        torque[axis] = min(limit, max(-limit, gravity + correction))


def apply_alignment_friction(torque, previous, command, measured, effort_limits, dt, kp, *, route=None):
    """Low-speed free-space tracking only, with no state carried into contact.

    Restrict the directional trial to a fraction of the position restoring
    torque. A stopped reference, an axis ahead of its command or a reversal
    still taking up the previous lead must not generate an extra push.
    """
    if not math.isfinite(dt) or dt <= 0:
        return
    candidate = torque.copy()
    apply_cartesian_friction(candidate, previous, command, measured, effort_limits, dt)
    tuning=live_parameters()
    for axis in range(7):
        tuned=tuning.get(str(axis+1))
        if axis not in CURVES and not tuned:continue
        lag = float(previous[axis]) - float(measured[axis])
        extra = float(candidate[axis]) - float(torque[axis])
        local=0.
        if tuned and 'dynamic_fc_nm' in tuned:
            speed=(float(command[axis])-float(previous[axis]))/dt
            # Blend the local fitted model back to the original outside
            # the sampled velocity and pose region. Never apply static bias.
            half=max(.003,tuned['angle_half_rad'])
            pos=abs(float(measured[axis])-tuned['angle_center_rad'])
            vmax=max(.002,tuned['speed_max'])
            local=max(0.,min(1.,2.-pos/half,2.-abs(speed)/vmax))
            if axis==5:local*=max(0.,min(1.,(WRIST_LIMIT-max(abs(command[5]),abs(measured[5])))/WRIST_FADE))
            if local>0. and math.isfinite(speed):
                viscous=tuned.get('viscous',0.)
                dynamic=(tuned['dynamic_fc_nm']*math.tanh(speed/tuned.get('knee',.02))
                         +viscous*max(-vmax,min(speed,vmax)))
                weight=local*(.55 if axis in CURVES else 1.)
                extra+=weight*(dynamic-extra)
        gain = float(kp[axis])
        if not all(map(math.isfinite, (lag, extra, gain))) or gain <= 0 or lag * extra <= 0:
            continue
        # Scale the measured model before limiting it. The trial's large
        # negative J2 coefficient must never be sent directly to the arm.
        bound = min(.12, .25 * gain * abs(lag))
        scale=1.
        if route is not None and getattr(route,"micro_step",None) is not None:
            # The initial load holds the current position. Assess only travel
            # since this segment started, independently on each measured axis.
            wanted=float(route.goal[axis]-route.start[axis])
            actual=float(measured[axis]-route.measured_start[axis])
            if abs(wanted)<1.e-5 or wanted*extra<=0:continue
            progress=actual/wanted
            if not math.isfinite(progress) or progress>=1.:continue
            scale=min(1.,(1.-progress)/.35)
        if tuned:
            factor=tuned['scale'] if 'dynamic_fc_nm' not in tuned else 1.+local*(tuned['scale']-1.)
            if route is not None and hasattr(route,'measured_start'):
                # Only take up a reversal after lag has crossed the preload;
                # fade the trim over the measured effective dead travel.
                initial=float(route.start[axis]-route.measured_start[axis])
                if initial*extra<0.:
                    taken=abs(float(previous[axis]-route.start[axis]))
                    dead=tuned.get('dead_pos' if extra>0 else 'dead_neg',tuned['dead_deg'])
                    if 'dynamic_fc_nm' in tuned:taken=max(0.,taken-abs(initial))
                    fraction=max(0.,1.-taken/math.radians(dead))
                    if 'dynamic_fc_nm' in tuned:fraction*=local
                    factor=min(1.15,factor*(1.+tuned.get('reversal_gain',.12)*fraction))
            extra*=factor
        budget=max(0., float(effort_limits[axis])-abs(float(torque[axis])))
        torque[axis] += scale*math.copysign(min(bound,budget,.25*abs(extra)),extra)

def settling(route,dt):
    if not getattr(route,'free_alignment',False) or not hasattr(route,'hold_time'):return False
    if not route.compare_hold and not live_parameters():return False
    route.hold_time+=min(.02,max(0.,dt))
    return route.hold_time<.26

def pid_trim(route,snap,q,cmd,dt,base,tau,kp,kd,limits):
    """Versioned MIT feedback. Hold anti-windup adapted from robotune
    src/controller.cpp update_integral (Black AI Inc., MIT, robotune_core/LICENSE).
    Legacy profiles retain parallel feedback. New profiles return per-tick gains.
    """
    params=live_parameters()
    if not params or not hasattr(route,'hold_time') or not hasattr(snap,'arm'):return
    gains=None
    for key,tune in params.items():
        if 'kp_trim' not in tune:continue
        i=int(key)-1
        if abs(route.goal[i]-route.start[i])<1.e-5:continue
        e=float(cmd[i]-q[i]);speed=float(snap.arm[i].dq)
        if not math.isfinite(e+speed):continue
        age=route.hold_time
        if age>.07 and abs(speed)<.025:
            if route.integral[i]*e<0:route.frozen[i]=True;route.integral[i]=0.
            if not route.frozen[i]:
                route.integral[i]=max(-.04,min(.04,route.integral[i]+tune['ki']*kp[i]*e*min(.01,dt)))
        scale=min(1.,route.elapsed/.06,max(0.,(.26-age)/.07))
        correction=scale*(tune['kp_trim']*kp[i]*e-tune['kd_trim']*kd[i]*speed+route.integral[i])
        budget=min(.12,max(0.,float(limits[i])-abs(float(base[i]))))
        if tune.get('gain_mode')=='motor_v1':
            # Keep FF, integral and estimated incremental PD within one budget.
            # The motor computes PD with zero velocity target. Never add it twice.
            if gains is None:
                gains=(list(kp),list(kd))
            ff=max(-budget,min(budget,tau[i]-base[i]+scale*route.integral[i]))
            tau[i]=base[i]+ff
            dp=scale*tune['kp_trim']*kp[i]
            dd=scale*tune['kd_trim']*kd[i]
            ratio=min(1.,(budget-abs(ff))/max(1e-12,abs(dp*e)+abs(dd*speed)))
            gains[0][i]+=ratio*dp
            gains[1][i]+=ratio*dd
        else:
            tau[i]=base[i]+max(-budget,min(budget,tau[i]-base[i]+correction))
    return gains
