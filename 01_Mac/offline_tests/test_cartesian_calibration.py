"""Analytical calibration fixtures only, no physical movement or device I/O."""
import json
import math
from types import SimpleNamespace as NS

import numpy as np
import pytest

from r1_control import cartesian_calibration as cal
from r1_control.cartesian_friction import apply_alignment_friction
from r1_control.config import load_config,repo_root
from r1_control.kinematics import ArmKinematics


@pytest.fixture
def clean(tmp_path,monkeypatch):
    monkeypatch.setattr(cal,'FILE',tmp_path/'profile.json')
    monkeypatch.setattr(cal,'_ACTIVE',dict(format=1,arm='arm3',parameters={}))
    monkeypatch.setattr(cal,'_LIVE',{})


def sweeps(axis=1):
    kin=ArmKinematics.from_config(load_config(repo_root()/'config/profile.yaml').get_arm('arm3'))
    for i in range(4):
        speed=(.019,.025)[i//2]
        direction=1 if i%2==0 else -1
        t=[];x=[];y=[];r=[]
        cap=math.radians(.90)
        last=0.
        for target in [cap*direction,-cap*direction,0.]:
            count=math.ceil(abs(target-last)*2.1875/speed*100.)
            u=np.linspace(0.,1.,count)
            command=last+(target-last)*u**4*(35+u*(-84+u*(70-20*u)))
            measured=np.interp(abs(command-last),[0.,math.radians(.15),abs(target-last)],[last,last,target])
            x.extend(command);y.extend(measured);r.extend([.14+.23*np.sign(target-last)]*count)
            x.extend([target]*12);y.extend([target]*12);r.extend([.14]*12)
            last=target
        t=10.*i+np.arange(len(x))*.01
        q=np.tile(np.radians([35.,65.,22.,37.,2.,-24.,9.]),(len(x),1))
        cmd=q.copy();cmd[:,axis]+=x;q[:,axis]+=y
        tau=np.stack([kin.gravity_torque(row) for row in q])
        tau[:,axis]+=r
        yield t,q,tau,cmd,axis,f'round-{i}'


def test_fit_directions_and_holdout(clean):
    data=list(sweeps())
    p=cal.fit_samples(data)['2']
    assert p['friction_nm']==pytest.approx(.23,abs=.001)
    assert p['offset_nm']==pytest.approx(.14,abs=.001)
    assert .15<=p['dead_deg']<.20
    assert p['holdout_mae_nm']<p['null_mae_nm'] and p['rounds']==4
    assert .85<=p['scale']<=1.15
    assert not cal.fit_samples(data[:3])
    assert not cal.fit_samples(data[:1]*10)
    assert not cal.fit_samples([(t,np.repeat(q[:1],len(q),axis=0),tau,c,a,g) for t,q,tau,c,a,g in data])


def test_spikes_missing_feedback_and_busy_axes(clean):
    data=list(sweeps())
    data[0][0][10]+=.2
    data[1][2][10,2]=np.nan
    data[2][2][23,5]+=5.
    assert not cal.fit_samples(data)
    assert not cal.apply_fitted({})["applied"]
    assert not cal.FILE.exists()


def test_trial_rolls_back_even_on_failure(clean):
    fit=cal.fit_samples(list(sweeps()))
    with pytest.raises(RuntimeError),cal.trial_fitted(fit):
        assert cal.live_parameters()==fit
        assert not cal.calibration_status()['applied']
        assert not cal.FILE.exists()
        raise RuntimeError('interrupted')
    assert cal.live_parameters()=={}
    assert not cal.calibrate_from_samples(list(sweeps()),lambda candidate:False)['applied']
    assert not cal.FILE.exists()


def test_activation_and_rollback(clean,monkeypatch):
    fit=cal.fit_samples(list(sweeps()))
    result=cal.apply_fitted(fit)
    assert result['applied'] and result['axes']==[2]
    assert cal._read()['parameters']==fit==cal.live_parameters()
    other=cal.fit_samples(list(sweeps(0)))
    monkeypatch.setattr(cal,'_save',lambda _:(_ for _ in ()).throw(OSError()))
    assert not cal.apply_fitted(other)['applied']
    assert cal.live_parameters()==fit==cal._read()['parameters']
    cal.FILE.write_text(json.dumps({'format':1,'arm':'arm3','parameters':{'1':{'scale':float('nan')}}}))
    assert cal._read()['parameters']=={}


def test_reversal_trim_is_limited_and_directional(clean):
    fit=cal.fit_samples(list(sweeps()))
    def correction(start_lag):
        cmd=np.zeros(7);cmd[1]=fit["2"]["angle_center_rad"];measured=cmd-.005;effort=np.zeros(7)
        route=NS(start=cmd,measured_start=cmd-start_lag)
        apply_alignment_friction(effort,cmd,cmd+.00001,measured,cmd+20.,.01,cmd+60.,route=route)
        return effort
    original=correction(-.001)
    with cal.trial_fitted(fit):
        forward=correction(.001);reverse=correction(-.001)
        assert 0.<forward[1]<reverse[1]<=.12
        assert forward[1]<original[1]
        np.testing.assert_allclose(np.delete(forward,1),np.delete(original,1))
    np.testing.assert_allclose(correction(-.001),original)
