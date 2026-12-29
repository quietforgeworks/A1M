"""Local calibration with the real host, known plane, fresh worker and test bus."""
import numpy as np
import pytest
from test_r101_motion_handoff import actual,BACKENDS
from test_rt123_flow import entry_pose
from r1_control.r1line import Line
from r1_control.r1line.host import LiveHost,LocalWindow
from r1_control.usbc.geometry_usb import profile


def low_pose():
    p=profile()
    p.update(tip_mm=154.2969,tip_side_mm=-2.4644,tip_cross_mm=4.7861)
    return entry_pose(p,5.75,0.,0.)

def window(x,watch=lambda:True):
    return dict(face=x.p-[0.,0.,5.75],normal=x.n,min_gap_mm=4.,max_radius_mm=3.,
                max_lift_mm=5.,max_angle_deg=1.,watch=watch)

def line(host,x,delta,phase='local'):
    s=host.read()
    line=Line(s['q'],delta,2.,model=x.svc.model,command=s['command'])
    fb=host.preview(line.nodes+line.bias,phase)
    for _ in range(800):
        status,ref,m=line.step(fb['q'],fb['dq'],dt=.01)
        assert ref is not None,status
        fb=host.tick(ref,x.svc.profile.load,.01,phase)
        if status=='done':return m
    raise AssertionError('command never settled')

@pytest.mark.parametrize('backend',BACKENDS)
def test_low_translation_uses_actual_held_tip_and_continuous_watch(tmp_path,backend):
    with actual(tmp_path,backend,q0=low_pose()) as x:
        host=x.svc._host(calibration=True)
        calls=[]
        host.local_window=window(x,lambda:calls.append(len(x.bus.sent)))
        try:
            for delta in ([0.,0.,1.],[.5,0.,0.],[-.5,0.,0.],[0.,0.,-1.]):
                m=line(host,x,delta)
                assert m['remaining_mm']<.16
            assert len(calls)>len(x.bus.sent)
            assert np.min([x.svc.model.fk(q)[0][2] for q in x.bus.samples])>78.
            assert np.linalg.norm(x.svc.model.fk(x.bus.q)[0]-x.p)<.25
        finally:host.finish()

@pytest.mark.parametrize('why',['no_watcher','normal','drift','lean','below','high','sweep','no_volume','lost'])
def test_local_envelope_denies_unsafe_begin(tmp_path,why):
    with actual(tmp_path,'legacy',q0=low_pose()) as x:
        host=x.svc._host(calibration=True)
        region=window(x)
        phase='local'
        cmd=np.array([.5,0.,0.])
        if why=='no_watcher':region.pop('watch')
        elif why=='normal':region['normal']=-region['normal']
        elif why=='drift':cmd=np.array([0.,4.,0.])
        elif why=='lean':region['normal']=np.array([0.,.3,.9539392014169457])
        elif why=='below':cmd=np.array([0.,0.,-2.])
        elif why=='high':cmd=np.array([0.,0.,6.])
        elif why=='sweep':phase='sweep'
        elif why=='lost':region['watch']=lambda:False
        host.local_window=None if why=='no_volume' else region
        try:
            with pytest.raises((RuntimeError,ValueError)):
                line(host,x,cmd,phase=phase)
            assert not x.bus.sent
        finally:host.finish()

def test_occlusion_aborts_before_following_tick(tmp_path):
    with actual(tmp_path,'legacy',q0=low_pose()) as x:
        host=x.svc._host(calibration=True)
        host.local_window=window(x,lambda:len(x.bus.sent)<14)
        try:
            with pytest.raises(RuntimeError,match='负载'):
                line(host,x,[.5,0.,0.])
            assert len(x.bus.sent)==14
        finally:host.abort(x.svc.profile)
        assert x.arm._cartesian_trajectory is None

def consume(action,host):
    item=next(action);frames=[];previews=[];trace=[]
    while True:
        if item['event']=='preview':
            previews.append((item['phase'],item['nodes'].copy()))
            frames.append([])
            result=host.preview(item['nodes'],item['phase'])
        else:
            frames[-1].append(item['reference'].copy())
            result=host.tick(item['reference'],item['load'],item['dt'],item['phase'])
            trace.append(host.model.fk(result['q'])[0])
        try:item=action.send(result)
        except StopIteration as finish:return finish.value,previews,frames,np.array(trace)


@pytest.mark.parametrize('backend',BACKENDS)
def test_local_whole_probe_for_both_writers(tmp_path,backend):
    from r1_control.r1line.local import local_probe
    with actual(tmp_path,backend,q0=low_pose()) as x:
        host=x.svc._host(calibration=True)
        host.local_window=window(x)
        stages=[]
        try:
            initial=host.stationary()
            action=local_probe(initial,model=host.model,current=x.svc.profile,basis=np.eye(3),
                observe=lambda event,phase,**kw:stages.append((event,phase,kw)))
            result,previews,frames,trace=consume(action,host)
            assert len(previews)==20 and len(stages)==40
            assert max(abs(trace[-1]-trace[0]))<.005 and np.min(trace[:,2])>79.
            assert len(result['metrics'])==20
            assert all(v['passed'] for v in result['metrics'])
            for i in range(0,len(previews),2):
                assert previews[i][0]==previews[i+1][0]=='local'
                np.testing.assert_array_equal(previews[i][1][::-1],previews[i+1][1])
            assert not result['accepted'] or result['profile']['tune']['translation_scale']<1.
        finally:host.finish()

@pytest.mark.parametrize('backend',BACKENDS)
def test_centered_six_axis_qualification(tmp_path,backend):
    from r1_control.r1line.qualify import qualify
    with actual(tmp_path,backend,q0=low_pose()) as x:
        host=x.svc._host(calibration=True)
        host.local_window=window(x) | dict(max_lift_mm=6.,max_radius_mm=4.)
        try:
            initial=host.stationary()
            action=qualify(initial,model=host.model,profile=x.svc.profile,source='simulation',
                           repeat=1,centered=True)
            result,previews,frames,trace=consume(action,host)
            assert len(previews)==16 and len(result['rows'])==12
            assert len(result['auxiliary'])==4 and result['overview']['passed']==12
            assert np.max(abs(trace[:,:2]-x.p[:2]))<=2.501
            assert np.min(trace[:,2])>=x.p[2]-.001
            assert np.max(trace[:,2])<=x.p[2]+5.001
            assert not result['physical_pass']
        finally:host.finish()
