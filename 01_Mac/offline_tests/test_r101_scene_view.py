"""Offline joint-limit branch regressions. Inputs were logged before planning."""
from pathlib import Path
import math
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from r1_control.usbc import cartesian,view_pacing
from r1_control.usbc.geometry_usb import profile
from r1_control.usbc.path_safety import verify_usb_trace
from r1_control.rev123_path import DT

ROOT=Path(__file__).resolve().parents[2]/'验证'/'R10.1验收'/'取景'/'原规划'


def inputs(name):
    with np.load(ROOT/(name+'.npz'),allow_pickle=False) as data:
        cfg=profile()
        cfg.update(_servo_entry=True,_single_stroke=True)
        cfg.update(dict(zip(('tip_mm','tip_side_mm','tip_cross_mm'),data['tip'])))
        if data['live'].size:cfg['_live_face']=data['live']
        return (data['q'],data['command'],data['xyz'],data['R'],cfg,float(data['velocity']))


@pytest.fixture(scope='module',params=['123529','130022'])
def segment(request):
    args=inputs(request.param)
    bare=list(args)
    bare[4]=dict(args[4],_single_stroke=False)
    return args,cartesian.plan(*bare),cartesian.plan(*args)


def test_c3_retimed_view_preserves_endpoints_and_limits(segment):
    args,original,new=segment
    assert original.duration>40 and new.duration<3.
    assert new.original_view_seconds==original.duration
    np.testing.assert_array_equal(original.start,new.start)
    np.testing.assert_array_equal(original.goal,new.goal)
    np.testing.assert_array_equal(original.limits,new.limits)
    assert new.spline and new.protect and new.kind=='MoveL'
    assert np.all(new.peaks<=new.limits*(1.+1.e-8))
    curve,rate=new.spline
    for k in range(1,4):
        # Differentiate the spline controls first. Subtracting nearby large
        # absolute poses in a third-derivative evaluation loses precision.
        rest=curve.derivative(k)([0.,new.duration*rate])*rate**k
        np.testing.assert_allclose(rest,0,atol=1.e-9)
    assert new.axis is None and new.lowest_tip>=args[4]['face_z_mm']+18.
    for trace in new.validation_paths():verify_usb_trace(trace,'offline')


def test_fk_even_between_ticks(segment):
    (q,cmd,xyz,R,cfg,velocity),old,new=segment
    engine=cartesian.geometry_core()
    tool=cartesian.tool_frame(cfg)
    points=np.array([new.at(t)[0] for t in np.linspace(0,new.duration,(len(new.samples)-1)*4+1)])
    params=engine.params()
    lo=params['lo']+np.maximum(-cartesian.OBS,0.)
    hi=params['hi']-np.maximum(cartesian.OBS,0.)
    assert np.min(np.minimum(points-lo,hi-points))>=math.radians(2.65)-1.e-9
    verify_usb_trace(np.degrees(points),'between ticks')
    pose=engine.batch_fk(points,cartesian.OBS,tool)
    p=pose[:,:3]*1000.+[0,0,26]
    step=p[-1]-p[0]
    f=(p-p[0])@step/(step@step)
    assert np.min(np.diff(f))>-1.e-7
    assert np.max(np.linalg.norm(p-p[0]-np.clip(f,0.,1.)[:,None]*step,axis=1))<.005
    assert np.linalg.norm(p[-1]-xyz)<.04
    rot=Rotation.from_matrix(pose[:,3:].reshape(-1,3,3).transpose(0,2,1))
    arc=(rot[-1]*rot[0].inv()).as_rotvec()
    expected=Rotation.from_rotvec(f[:,None]*arc)*rot[0]
    assert (rot*expected.inv()).magnitude().max()<.0001
    assert (rot[-1]*Rotation.from_matrix(R).inv()).magnitude()<.0003
    assert (rot[1:]*rot[:-1].inv()).magnitude().max()/(DT/4)<.50
    assert np.max(np.linalg.norm(np.diff(p,axis=0),axis=1))/(DT/4)<100.0001


def test_rejected_candidate_falls_back_to_original(monkeypatch,segment):
    args,old,_=segment
    def reject(*args):
        raise RuntimeError('candidate fails independent sweep')
    monkeypatch.setattr(view_pacing,'verify_usb_trace',reject)
    fallback=cartesian.plan(*args)
    np.testing.assert_array_equal(old.samples,fallback.samples)


def test_near_surface_does_not_rewrite_motion(monkeypatch,segment):
    args,old,_=segment
    args=list(args)
    args[4]=dict(args[4],face_z_mm=old.lowest_tip-3.)
    def unexpected(*args):pytest.fail('attempted to optimize near-surface trajectory')
    monkeypatch.setattr(view_pacing,'_lift',unexpected)
    fallback=cartesian.plan(*args)
    np.testing.assert_array_equal(old.samples,fallback.samples)


def test_monotonic_redundant_basis_is_bounded():
    A=view_pacing._basis(np.linspace(0,1,2001))
    assert np.all(A[0]==0) and np.all(A[-1]==1)
    assert np.min(np.diff(A,axis=0))>-1.e-12

