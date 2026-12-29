"""Geometric and identification boundaries of the R10.1 native reference."""
from dataclasses import replace,asdict
import numpy as np
import pytest

from r1_control.r1line import Model,Line,Tune,Sequence
from r1_control.r1line.simulation import VIRTUAL_Q as Q
from r1_control.r1line.friction import predict,identify_curve,redundancy_weights
from r1_control.r1line.qualify import measure
from r1_control.r1line.measurement import Measurement
from r1_control.r1line.core import rotation_error


def reference(line,*,blocked=False):
    q=line.q0.copy()
    dq=np.zeros(7)
    refs=[np.stack([line.cmd,dq,dq])]
    for k in range(2200):
        state,ref,m=line.step(q,dq,.01,stamp=(1+k)*.01)
        if ref is not None:refs.append(ref.copy())
        if state in ('settling','done','timeout','fault'):break
        if not blocked:
            dq=(ref[0]-q)/.01
            q=ref[0].copy()
    assert state=='settling'
    return np.array(refs)


@pytest.mark.parametrize('axis',range(3))
@pytest.mark.parametrize('L',[.5,1.,2.7,5.,14.])
def test_absolute_pair_never_carries_previous_physical_miss(axis,L):
    model=Model();model.native_follow=True
    # A changed measured start must not add the prior miss to a new request.
    lead=np.array([-.004,.007,.001,-.003,.003,-.003,.001])
    start=Q.copy()
    seq=Sequence(start,model)
    delta=np.eye(3)[axis]*L
    a=seq.move(start-lead,delta,8.,command=start)
    x=reference(a,blocked=True)
    seq.active=None
    b=seq.move(start+.7*lead,-delta,8.,command=x[-1,0])
    y=reference(b,blocked=True)
    np.testing.assert_allclose(x[:,0],y[::-1,0],atol=1.e-10)
    np.testing.assert_allclose(x[:,1],-y[::-1,1],atol=1.e-9)
    np.testing.assert_allclose(x[:,2],y[::-1,2],atol=1.e-8)
    p,R,_=model.fk(start)
    end,final,_=model.fk(x[-1,0])
    np.testing.assert_allclose(end-p,delta,atol=1.e-5)
    assert np.linalg.norm(rotation_error(R,final))<1.e-7
    assert np.max(abs(x[:,1]))<=a.tune.vmax
    assert np.max(abs(x[:,2]))<=a.tune.amax
    np.testing.assert_array_equal(x[[0,-1],1:],np.zeros((2,2,7)))
    assert not np.any(a.I) and not np.any(b.I)
    assert not np.any(a.correction) and not np.any(b.correction)


def test_static_with_no_response_fails_normal_motion_and_never_counts_as_hit():
    model=Model();model.native_follow=True
    line=Line(Q,[.5,0.,0.],2.,model=model)
    nominal=line.nodes[-1].copy()
    for _ in range(600):
        state,ref,metrics=line.step(Q,np.zeros(7))
        if ref is None:break
        if state=='settling':
            np.testing.assert_array_equal(ref[0],nominal)
            np.testing.assert_array_equal(ref[1:],0.)
    assert state=='timeout' and metrics['remaining_mm']==pytest.approx(.5)
    assert not measure(np.zeros((40,3)),[.5,0.,0.])['passed']


def test_oscillation_is_not_classified_as_a_sample():
    m=Model();m.native_follow=True
    probe=Measurement(Line(Q,[1.,0.,0.],2.,model=m))
    with pytest.raises(RuntimeError,match='未将振荡'):
        for i in range(500):
            result=probe.step(Q+.001*(-1.)**i,np.ones(7)*.04,.01)
            assert result[0]!='sampled'


def test_slow_profile_changes_pace_not_geometry_and_cannot_raise_limits():
    m=Model();m.native_follow=True
    t=Tune()
    with pytest.raises(ValueError):replace(t,translation_scale=1.01)
    with pytest.raises(ValueError):replace(t,translation_scale=.49)
    normal=Line(Q,[1.,0.,0.],2.,model=m,tune=t)
    slower=Line(Q,[1.,0.,0.],2.,model=m,tune=replace(t,translation_scale=.75))
    np.testing.assert_array_equal(normal.nodes,slower.nodes)
    a,b=reference(normal),reference(slower)
    assert len(b)>len(a) and np.max(abs(b[:,1]))<np.max(abs(a[:,1]))
    assert not np.any(normal.I) and not np.any(slower.I)


def test_stationary_clamp_never_fitted_as_motion():
    samples=[(k//16,k//16,k*.01,Q.copy(),np.zeros(7),np.ones(7),np.ones(7)*.1)
             for k in range(16*17)]
    fitted,diagnostic=identify_curve(samples,[.67,0.,-.0603,0.])
    assert not any(fitted)
    assert len(diagnostic)==7 and all(not d['accepted'] for d in diagnostic)


def test_friction_is_directional_continuous_at_zero_and_bounded_in_geometry():
    plus=[.25,.15,.03,.04,.005]
    minus=[.35,.28,.05,.05,.006]
    curves=[[plus,minus] for _ in range(7)]
    tiny=predict(np.array([-1.e-12,0.,1.e-12]),curves[0])
    assert max(abs(tiny))<1.e-9 and tiny[1]==0.
    assert predict(.1,curves[0])>0. and predict(-.1,curves[0])<0.
    assert abs(predict(-.1,curves[0]))>abs(predict(.1,curves[0]))
    with pytest.raises(ValueError):Tune(friction_curve=curves[:6])
    m=Model();m.native_follow=True
    a=Line(Q,[1.,0.,0.],model=m)
    b=Line(Q,[1.,0.,0.],model=m,tune=Tune(friction_curve=curves))
    assert np.max(abs(a.nodes-b.nodes))<=.003
    np.testing.assert_allclose(m.fk(a.nodes[-1])[0],m.fk(b.nodes[-1])[0],atol=1.e-5)
    w=redundancy_weights(a.nodes,a.duration,curves)
    assert w.shape==(len(a.nodes)-1,7) and min(w.ravel())>=1. and max(w.ravel())<=2.
    assert asdict(Tune(**asdict(b.tune)))==asdict(b.tune)


def test_equal_half_mm_is_not_strict_sub_half_but_micro_endpoint_includes_quarter():
    points=np.array([[0.,0.,0.],[0.,.5,0.],[5.,0.,0.]])
    assert not measure(points,[5.,0.,0.])['passed']
    assert measure([[0.,0.,0.],[.25,0.,0.]],[.5,0.,0.])['passed']
    assert not measure([[0.,0.,0.],[.249,0.,0.]],[.5,0.,0.])['passed']
