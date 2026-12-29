"""Per-axis identification using ONLY the current calibration's commanded sweeps.

No motion, device acquisition or live-controller mutation occurs while fitting.
Directional differences cancel local gravity bias. The reversal travel includes
stiction, play, servo delay and compliance; it is not a mechanical backlash test.
"""
from __future__ import annotations

from contextlib import contextmanager
import copy
import json
import math
import os
import tempfile
import threading
from pathlib import Path
from datetime import datetime

import numpy as np

FILE = Path.home() / 'Library/Application Support/R1-7A/arm3-usbc-alignment.json'
LOCK = threading.RLock()
AXES = tuple(range(1,8))


def _checked(record):
    if record.get('format') != 1 or record.get('arm') != 'arm3' or not isinstance(record['parameters'],dict):
        raise ValueError('profile')
    for key, v in record['parameters'].items():
        if int(key) not in AXES or str(int(key)) != key:
            raise ValueError('axis')
        if not isinstance(v,dict):raise ValueError('entry')
        for field, low, high in (('scale', .85, 1.15), ('dead_deg', .015, 1.5),
                                 ('friction_nm', .01, 2.), ('samples', 8, 100000)):
            if type(v[field]) not in (float,int) or not low <= v[field] <= high:
                raise ValueError(field)
        for field, low, high in (("dynamic_fc_nm",0.,2.),("viscous",0.,27.),
                ("speed_max",0.,.13),("angle_center_rad",-7.,7.),("angle_half_rad",0.,.25),
                ("kp_trim",0.,.15),("kd_trim",0.,.20),("ki",0.,1.5),("reversal_gain",0.,.16),("dead_pos",.015,1.5),("dead_neg",.015,1.5),("knee",.003,.04)):
            if field in v and (type(v[field]) not in (int,float) or not low<=v[field]<=high):
                raise ValueError(field)
        if "gain_mode" in v and (v["gain_mode"]!="motor_v1" or "kp_trim" not in v):
            raise ValueError("gain_mode")
        if "kp_trim" in v and not {"kd_trim","ki"}<=v.keys():raise ValueError('incomplete gains')
        if "dynamic_fc_nm" in v and not {"angle_center_rad","angle_half_rad","speed_max"}<=v.keys():raise ValueError('incomplete model')
    return record


def _read():
    try:
        return _checked(json.loads(FILE.read_text()))
    except (OSError, ValueError, AttributeError, KeyError, TypeError, OverflowError):
        return {'format': 1, 'arm': 'arm3', 'parameters': {}}


# Import once outside the realtime loop. Replace the whole snapshot atomically.
_ACTIVE = _read()


def _status(record, message, applied=False):
    params = record['parameters']
    return dict(applied=applied, message=message, axes=sorted(map(int, params)),
                samples=sum(int(v['samples']) for v in params.values()),
                timestamp=record.get('timestamp', ''))


def calibration_status():
    record = _ACTIVE
    names = '、'.join('J'+k for k in sorted(record['parameters']))
    return _status(record, f'{names} 标定已启用' if names else '当前使用原始补偿参数', bool(names))


def _observations(t,q,res,cmd,max_speed,previous=0):
    """One datum per sustained leg. Do not count a stuck leg as breakaway."""
    delta=np.diff(cmd)
    active=np.flatnonzero(abs(delta)>1.e-6)
    if len(active)<3:return
    rev=active[1:][np.diff(np.sign(delta[active]))!=0]
    for a,b in zip([active[0],*rev],[*rev,active[-1]+1]):
        direction=int(np.sign(delta[a]))
        reversal=(direction==-previous)
        previous=0
        idx=np.flatnonzero(abs(delta[a:b])>1.e-6)
        if len(idx)<5:continue
        b=a+int(idx[-1])+1
        step=direction*(cmd[b]-cmd[a])
        speed=step/(t[b]-t[a])
        if not .001<=speed<=max_speed*1.05 or step<math.radians(.10):continue
        previous=direction
        moved=direction*(q[a:b+1]-q[a])
        hits=moved>math.radians(.02)
        onset=np.flatnonzero(hits[:-1]&hits[1:])
        if not len(onset):continue
        k=int(onset[0])
        if np.min(moved[:k+1])<math.radians(-.12):continue
        # Use sustained measured movement for friction, not commanded speed
        # during stationary preload or the first spike during a reversal.
        u=q[a+k:b+1]
        if len(u)<5:continue
        vel=direction*(u[4:]-u[:-4])/(t[a+k+4:b+1]-t[a+k:b-3])
        accepted=(vel>.001)&(vel<max_speed*1.5)
        if np.count_nonzero(accepted)<3:continue
        signed=float(np.median(res[a+k+2:b-1][accepted]))
        lost=math.degrees(direction*(cmd[a+k]-cmd[a]))
        if abs(signed)<2.:
            yield direction,signed,(lost if reversal and .015<=lost<=1.5 else None)


def _fit(obs, curve):
    by_dir = [[x for x in obs if x[0]==d] for d in (1,-1)]
    if min(map(len,by_dir))<4:return None
    # The Fc*sign(v)+offset model follows rebot-sysid (Seeed-Solution/
    # rebot-armd docs/simulation.md). One median per round and direction
    # prevents long sessions from dominating the robust fit and hold-outs.
    from scipy.optimize import least_squares
    groups=sorted(set(x[3] for x in obs))
    if len(groups)<4:return None
    blocks=[]
    for idx,group in enumerate(groups):
        for direction in (1,-1):
            values=[x[1] for x in obs if x[0]==direction and x[3]==group]
            if values:blocks.append([idx,direction,np.median(values)])
    values=np.array(blocks)
    def fit(rows):
        signs=rows[:,1]
        if min(np.count_nonzero(signs==d) for d in (-1,1))<2:return None
        X=np.column_stack([signs,np.ones(len(rows))])
        estimate=least_squares(lambda y:X@y-rows[:,2],[.1,0.],jac=lambda y:X.copy(),
                               loss='soft_l1',f_scale=.06,max_nfev=40)
        if not estimate.success or not np.isfinite(estimate.x).all():return None
        return estimate.x
    params=fit(values)
    if params is None:return None
    friction,offset=map(float,params)
    if not .01<=friction<2.:return None
    errors=[];baseline=[]
    for idx in range(len(groups)):
        train=values[values[:,0]!=idx]
        test=values[values[:,0]==idx]
        held=fit(train)
        if held is None or held[0]<=0 or abs(held[0]-friction)>max(.05,.55*friction):return None
        errors.append(float(np.mean(abs(test[:,2]-test[:,1]*held[0]-held[1]))))
        baseline.append(float(np.mean(abs(test[:,2]-np.median(train[:,2])))))
    if np.mean(errors)>=np.mean(baseline):return None
    reversals = [[x[2] for x in g if x[2] is not None] for g in by_dir]
    if min(map(len,reversals))<2:return None
    dead = float(np.median(reversals[0]+reversals[1]))
    # Retain the established direction asymmetry. The fitted value can trim
    # the original feed-forward but never directly serve as a motor command.
    scale = float(np.clip(math.sqrt(friction/math.sqrt(curve[0]*curve[1])),.85,1.15)) if curve else 1.
    return dict(samples=len(obs),reversals=sum(map(len,reversals)),scale=scale,
                friction_nm=friction,dead_deg=dead,offset_nm=offset,rounds=len(groups),
                dead_pos=float(np.median(reversals[0])),dead_neg=float(np.median(reversals[1])),
                holdout_mae_nm=float(np.mean(errors)),null_mae_nm=float(np.mean(baseline)))


def fit_samples(samples):
    """Fit current-session (time_s, q_rad, tau_Nm, command_rad, axis0, round_id)."""
    from .cartesian_friction import CURVES
    from .config import load_config, repo_root
    from .kinematics import ArmKinematics
    kin=ArmKinematics.from_config(load_config(repo_root()/'config/profile.yaml').get_arm('arm3'))
    from .motion_identification import identify,motion_bins
    observations={axis:[] for axis in range(7)}
    bins={axis:[] for axis in observations}
    group_ids={}

    prior={}
    for time_s,actual,torque,command,axis,group in samples:
        if axis not in observations:continue
        t,q,tau,c=(np.asarray(x,dtype=float) for x in (time_s,actual,torque,command))
        if t.ndim!=1 or len(t)<8 or not all(x.shape==(len(t),7) for x in (q,tau,c)):continue
        if not all(np.isfinite(x).all() for x in (t,q,tau,c)):continue
        if np.min(np.diff(t))<=0 or np.max(np.diff(t))>.045:continue
        if np.max(abs(q-c))>math.radians(1.95):continue
        if axis==5 and np.max(abs(c[:,axis]))>=math.radians(28):continue
        residual=tau-np.stack([kin.gravity_torque(u) for u in q])
        if not np.isfinite(residual).all() or np.max(abs(residual))>2.5:continue
        group_id=group_ids.setdefault(str(group),len(group_ids))
        bins[axis].extend([*r,group_id] for r in motion_bins(t,q[:,axis],c[:,axis],residual[:,axis]))
        last=prior.get(axis)
        previous=0
        if last and 0<=t[0]-last[0]<2. and abs(c[0,axis]-last[1])<math.radians(.03):
            previous=last[2]
        diff=np.diff(c[:,axis])
        active=np.flatnonzero(abs(diff)>1.e-6)
        if len(active)>=5:prior[axis]=(t[-1],c[-1,axis],int(np.sign(diff[active[-1]])))
        rows=_observations(t,q[:,axis],residual[:,axis],c[:,axis],.09,previous)
        observations[axis].extend((*row,str(group)) for row in rows)
    result={}
    for axis,obs in observations.items():
        fitted=_fit(obs,CURVES.get(axis))
        if fitted is not None:
            fitted.update(identify(bins[axis]))
            if axis not in CURVES and "dynamic_fc_nm" not in fitted:continue
            result[str(axis+1)]=fitted
    return result


def _save(record):
    FILE.parent.mkdir(parents=True,exist_ok=True)
    tmp = None
    try:
        with tempfile.NamedTemporaryFile('w',dir=FILE.parent,delete=False) as f:
            tmp = Path(f.name)
            json.dump(_checked(record),f,allow_nan=False)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp,FILE)
    finally:
        if tmp is not None:tmp.unlink(missing_ok=True)


_LIVE = _ACTIVE['parameters']


def live_parameters():
    """Snapshot for one cycle. No locking, disk access or fitting in control loop."""
    return _LIVE


def _merged(fitted):
    return _checked(dict(format=1,arm='arm3',timestamp=datetime.now().isoformat(timespec='seconds'),
                         parameters={**_ACTIVE['parameters'],**copy.deepcopy(fitted)}))


@contextmanager
def trial_fitted(fitted):
    """Transient only. Always restore the previous snapshot after a trial."""
    global _LIVE
    with LOCK:
        prior=_LIVE
        _LIVE=_merged(fitted)['parameters']
        try:yield
        finally:_LIVE=prior


def apply_fitted(fitted):
    global _ACTIVE,_LIVE
    with LOCK:
        if not fitted:
            return _status(_ACTIVE,'双向有效样本不足，沿用原参数')
        try:
            record=_merged(fitted)
            _save(record)
            _ACTIVE=record
            _LIVE=record['parameters']
            done='、'.join('J'+i for i in sorted(fitted))
            kept='、'.join('J'+str(i) for i in AXES if str(i) not in fitted)
            return _status(record,done+' 已应用'+('，'+kept+' 沿用原值' if kept else ''),True)
        except Exception:
            return _status(_ACTIVE,'未能保存本次标定，沿用原参数')


def calibrate_from_samples(samples,validate=None):
    """A validation callback may return bool or a subset of accepted parameters."""
    with LOCK:
        try:
            fitted=fit_samples(samples)
            if fitted and validate is not None:
                with trial_fitted(fitted):result=validate(fitted)
                if isinstance(result,dict):
                    fitted={k:v for k,v in fitted.items() if result.get(k)}
                elif not result:fitted={}
            return apply_fitted(fitted)
        except Exception:
            return _status(_ACTIVE,'本轮数据无法完成拟合，沿用原参数')
