"""Device-free regression of the measured R8.14 retreat incidents."""
import time
from types import SimpleNamespace as NS
from unittest.mock import patch,Mock
from dataclasses import replace
import numpy as np
import pytest
from test_r813_guard_recovery import job_at,window
from r1_control.usbc import insertion_guard as guard
from r1_control.usbc.geometry_usb import orientation


class Lip:
    confidence=.86
    def __getitem__(self,k):return np.array([930.,520.])


def setup(gap,observations,*,metal=32.,dark=35,weak=False):
    j=job_at(gap,gap,[.03,.06,-.10])
    points=[np.array([0.,0.,75.+gap])]
    view=window(j.d.cam,160.,metal)
    for s in view:
        s.seat=replace(s.seat,dark_run_px=dark,tail_darkness=6.,tail_recovery=.57)
    if not weak:view[-1].held=Lip()
    shots=list(view)
    faces=[NS(xyz=np.array([0.,0.,75.]))]
    for travel,shift,drop,cross in observations:
        points.append(points[0]+[cross,0.,travel])
        faces.append(NS(xyz=np.array([0.,0.,75.])+shift))
        shots.extend(window(j.d.cam,160.-drop,32.))
    j.fresh=Mock(side_effect=shots)
    j.pose=Mock(side_effect=[(np.zeros(7),p,orientation(0.)) for p in points])
    j.arm.commanded_tip.side_effect=[points[0]+[.03,.06,-.10],points[0]+[.03,.06,-.10]]+points[1:]
    return j,faces


def retry(j,faces,go,precontact=True):
    with patch('r1_control.usbc.geometry_usb.edge_target',side_effect=[f for f in faces for _ in range(2)]),\
         patch('r1_control.usbc.geometry_usb.register_edges',side_effect=lambda q,frames,*a,**k:frames),\
         patch('r1_control.cartesian_pacing.hold_measured'),patch.object(guard,'watch_axis',go):
        guard.retry_after_contact(j,'入口偏心' if precontact else '持续高阻力',precontact=precontact)


def test_existing_high_clearance_never_dispatches_a_lift():
    j,faces=setup(5.14,[])
    go=Mock();retry(j,faces,go)
    go.assert_not_called()
    assert j.target is faces[0] and j.recenter_once and not j.engaged


@pytest.mark.parametrize('weak,flag',[(False,'_precontact_recover'),(True,'_guarded_probe')])
def test_125825_intermittent_lip_keeps_a_bounded_axis(weak,flag):
    j,faces=setup(1.723,[(2.4,[.6,0.,.02],3.6,.44)],metal=None,weak=weak)
    def motion(job,point,r,n,rate,**kw):
        assert kw['retain'] and kw['withdraw'] and job.cfg.get(flag)
        assert rate==.20 and 2.4<point[2]-76.723<3.10
        if weak:assert not job.cfg.get('_precontact_recover')
    go=Mock(side_effect=motion);retry(j,faces,go)
    assert go.call_count==1 and j.target is faces[-1] and flag not in j.cfg


def test_125846_baseline_jump_requires_stationary_new_observation_not_second_lift():
    j,faces=setup(1.82,[(2.758,[8.25,2.02,16.26],-36.61,.355),
                         (2.759,[.65,.20,.01],3.84,.35)])
    go=Mock();retry(j,faces,go)
    go.assert_called_once()
    assert j.target is faces[-1] and j.target is not faces[1]


def test_sideways_reacquisition_requires_two_new_matching_windows():
    j,faces=setup(1.78,[(3.02,[3.2,-.4,-.055],3.57,.36),
                         (3.01,[3.1,-.3,-.045],3.5,.35)])
    go=Mock();retry(j,faces,go)
    go.assert_called_once()
    assert j.target is faces[-1] and j.recenter_once


@pytest.mark.parametrize('bad',[(2.75,[8.25,2.,16.26],-36.61,.35),(2.75,[.1,.2,2.4],.15,.15),
                                 (.30,[0.,0.,0.],3.,0.),(2.74,[0.,0.,0.],3.2,.9)])
def test_unconfirmed_separation_or_lateral_violation_never_retries_blindly(bad):
    j,faces=setup(1.82,[bad]*3);go=Mock()
    with pytest.raises(RuntimeError,match='停止抬升'):retry(j,faces,go)
    go.assert_called_once()
    j.jaw.assert_not_called()


def test_130000_verified_outside_still_consumes_a_contact_retry():
    j,faces=setup(1.65,[(2.543,[.43,.37,-.306],4.637,.4)])
    j.engaged=True
    j.baseline=(np.array([0.,0.,77.62]),orientation(0.),faces[0].xyz,0.,np.array([0.,0.,1.]))
    j.immersion_state=NS(phase='exposed',shortened=False,conflict=False,
                        stamp_ns=time.monotonic_ns(),depth_mm=-1.708)
    j.last_effort=dict(status='measured',axial_travel_mm=.84,load_break=None)
    j.refine=Mock();j.report_effort=Mock()
    j.arm.commanded_tip.side_effect=[np.array([0.,0.,79.2])]
    go=Mock();retry(j,faces,go,precontact=False)
    go.assert_called_once();assert go.call_args.args[4]==.20
    assert j.contact_retries==1 and j.target is faces[-1] and j.recenter_once


@pytest.mark.parametrize('same',[True,False])
def test_130022_no_resume_after_a_real_side_stop(same):
    dx=.75 if same else 0.
    j,faces=setup(1.91,[(2.87,[dx,.03,.01],4.2,.875)]*3)
    go=Mock(side_effect=guard.Blocked('退离时横向偏离孔轴'))
    with patch.object(guard,'StrokeMonitor') as monitor:
        if same:
            retry(j,faces,go)
            assert j.target is faces[2] and j.recenter_once
            monitor.return_value.stationary_bias.assert_called_once()
        else:
            with pytest.raises(RuntimeError,match='停止抬升'):retry(j,faces,go)
    go.assert_called_once();j.jaw.assert_not_called()


def test_130158_high_load_is_not_an_observation_exception():
    j,faces=setup(1.25,[(3.5,[.7,0.,0.],4.,.4)]*3)
    go=Mock(side_effect=guard.Blocked('持续高阻力'))
    with pytest.raises(RuntimeError,match='持续高阻力'):retry(j,faces,go)
    go.assert_called_once();j.jaw.assert_not_called()
    assert j.fresh.call_count==3


def test_125932_weak_shadow_requires_two_stationary_clear_views():
    j,faces=setup(1.784,[(3.022,[.87,-.21,-.055],3.58,.363)]*2)
    shots=list(j.fresh.side_effect)
    for s in shots[3:]:
        s.seat=replace(s.seat,shadow=.108,visible_metal_px=None,dark_run_px=33)
    j.fresh.side_effect=shots
    go=Mock();retry(j,faces,go)
    go.assert_called_once();assert j.target is faces[2]
