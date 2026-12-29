"""No device reads. Test the actual estimator and typed simulated trajectory samples."""
from pathlib import Path
from types import SimpleNamespace as NS
from collections import deque
from dataclasses import replace
import numpy as np
import pytest

from r1_control.rev123_path import RobotunePath,geometry_core,DT
from r1_control.usbc import exit_profile,mating,geometry_usb as geo
from r1_control.usbc.seating import Contact
from r1_control.usbc.presentation import AssemblyView
from r1_control.usbc.seat_proof import metal_trend
from test_r811_axis_vision import rendered
from transfer import OBS

BASE=Path(__file__).resolve().parents[2]/'验证/本轮/接触复核'
def load(mode):
    with np.load(BASE/'exit_cases.npz',allow_pickle=False) as f:
        return {k[len(mode)+1:]:f[k] for k in f.files if k.startswith(mode+'_')}

@pytest.mark.parametrize('mode',['open','pull'])
def test_same_endpoints_full_feedback_bounds_and_lateral_geometry(mode):
    data=load(mode);q=data['q'];tool=data['tool'];core=geometry_core()
    if mode=='open':
        velocity=data['limits'][0,0];limit=.1;opening=.40
        axis=None;actual=q[0]
    else:
        velocity=float(data['velocity']);limit=float(data['limit']);opening=float(data['opening'])
        axis=data['axis'];actual=data['measured']
    original=RobotunePath(q,actual,velocity,'MoveL',protect=True,minimum=.10)
    route=exit_profile.candidate(q,actual,core,tool,velocity,limit,opening,pull_axis=axis)
    assert route and route.duration<original.duration*.4 and route.protect
    np.testing.assert_array_equal(route.samples[[0,-1],0],q[[0,-1]])
    assert not np.any(route.samples[[0,-1],1:])
    assert np.all(route.peaks<=route.limits*(1.+1.e-8))
    p=core.batch_fk(route.samples[:,0],OBS,tool)[:,:3]*1000
    unit=axis if axis is not None else np.array([0.,0.,1.])
    delta=p-p[0]
    assert np.min(np.diff(delta@unit))>=-.0005
    assert np.max(np.linalg.norm(delta-(delta@unit)[:,None]*unit,axis=1))<=.04
    assert not core.path_check(route.samples[:,0],OBS)
    assert not route.samples.flags.writeable

@pytest.mark.parametrize('reason',['closed','cross','reverse','limit','nan','not_a_lift','tilt','unloaded'])
def test_resampling_does_not_apply_to_unconfirmed_or_invalid_strokes(reason):
    d=load('open');q=d['q'];opening=.4
    limit=.1;axis=None
    if reason=='closed':opening=.035
    if reason=='cross':q[len(q)//2,0]+=.022
    if reason=='reverse':q=q[::-1].copy()
    if reason=='limit':limit=.125
    if reason=='nan':q[0,0]=np.nan
    if reason=='not_a_lift':q=q[:43]
    if reason=='tilt':axis=np.array([1.,0.,0.]);opening=.04
    if reason=='unloaded':axis=np.array([0.,0.,1.]);opening=.38
    assert exit_profile.candidate(q,q[0],geometry_core(),d['tool'],.36,limit,opening,pull_axis=axis) is None

def test_relative_estimate_is_continuous_but_not_an_authorization():
    view=AssemblyView()
    row=np.r_[[0.,0.,4.],np.eye(3).ravel(),15.,0.,[.15,1.,19.],np.eye(3).ravel(),.04]
    def draw(ns,delta=0):
        r=row.copy();r[[0,14]]+=delta
        result=view.update(dict(modelPose=r.tolist(),modelLive=True),ns)
        out=np.asarray(result['modelPose'])
        np.testing.assert_allclose(out[14:17]-out[:3],r[14:17]-r[:3],atol=2.e-6)
        return result
    first=draw(1_000_000_000)
    move=draw(1_032_000_000,5.)
    assert first['modelPose'][0]==0. and 0.<move['modelPose'][0]<1.3
    assert not move['modelLive'] and move==draw(1_032_000_000,6.)
    for k in range(2,29):end=draw(1_000_000_000+k*32_000_000,5.)
    assert abs(end['modelPose'][0]-5.)<.004

def test_overlapping_ferrule_and_single_reflection_cannot_license_a_flat_trace():
    z=np.linspace(.5,4.45,36)
    metal=np.round(34.-4.6*z)
    metal[:6]-=3.
    rows=np.c_[np.arange(36)*35_000_000,z,metal,np.full(len(z),34.)]
    assert abs(metal_trend(NS(shaft=rows),5.5))<.20
    for mode in ('flat','back','reverse','late','jumps'):
        a=rows.copy()
        if mode=='flat':a[:,2]=29.
        if mode=='back':a[15,1]-=1.
        if mode=='reverse':a=a[::-1]
        if mode=='late':a[25:,2]+=5.
        if mode=='jumps':a[:,2]+=(np.arange(len(a))%2)*4
        assert metal_trend(NS(shaft=a),5.5) is None

def continuity():
    s,q,t,cfg,_=rendered(.05,-.04,2.)
    n=np.array([0.,0.,1.]);p,r=geo.tip_pose(q,cfg);end=1_000_000_000;now=1_170_000_000
    live=NS(live=lambda:True,wrist=NS(ns=end),cam=object(),face=NS(measured_marks=2,edge=s.face.edge))
    seq=deque(Contact(end-40_000_000*j,928.,482.,162.,.015,.72,.18,False,False,
          visible_metal_px=32.,sleeve_quality=.95) for j in (2,1,0))
    live.seat=seq[-1]
    monitor=NS(last=now*1e-9,buffer=[(now*1e-9-j*.01,.05,0.) for j in range(6,-1,-1)])
    cfg['_lateral_monitor']=monitor
    job=NS(engaged=True,baseline=(p,r,t.xyz,t.angle,n),stroke_stage=0,arm=NS(dispatched=True),
           contact_sent=False,hold_for_contact=False,effort=NS(error=None),tr=NS(latest=live),d=NS(cam=live.cam),
           seats=NS(samples=seq),cfg=cfg,exposure_pose=lambda stamp:q,corrected_tip=lambda a,b:a,
           grip_ready=lambda:True)
    return job,now,(end,t),p-.55*n,r

@pytest.mark.parametrize('reason',['valid','late','new_frame','wrong_cam','one','drop','obstructed','load','stall','unpaired','lateral','slip','unarmed','second_motion'])
def test_frame_bridge_uses_encoder_and_uninterrupted_measurements(reason):
    j,now,live,p,r=continuity();shot=j.tr.latest
    if reason=='late':now+=100_000_000
    if reason=='new_frame':shot.wrist.ns+=1
    if reason=='wrong_cam':j.d.cam=object()
    if reason=='one':j.seats.samples.popleft()
    if reason=='drop':shot.face.edge=None
    if reason=='obstructed':shot.contact_occluded=True
    if reason=='load':j.cfg['_lateral_monitor'].buffer[-1]=(.0,.86,0.)
    if reason=='stall':j.cfg['_lateral_monitor'].last-=.08
    if reason=='unpaired':j.exposure_pose=lambda stamp:None
    if reason=='lateral':p[0]+=.3
    if reason=='slip':j.grip_ready=lambda:False
    if reason=='unarmed':j.engaged=False
    if reason=='second_motion':j.stroke_stage=1
    assert bool(mating.between_exposures(j,now,live,p,r))==(reason=='valid')


@pytest.mark.parametrize('source',['raw','ideal'])
def test_visible_metal_delayed_rim_must_not_release(monkeypatch,tmp_path,source):
    """Previously commanded a release at simulated 4.82 / 4.84 mm."""
    from test_r816_scenarios_journey import DIR,run
    from r1_control import arrival,protection
    monkeypatch.syspath_prepend(str(DIR))
    monkeypatch.setenv('HOME',str(tmp_path))
    monkeypatch.setattr(protection,'file',tmp_path/'protection541.json')
    monkeypatch.setattr(protection,'jaw_speed_file',tmp_path/'jaw-speeds551.json')
    monkeypatch.setattr(arrival,'FILE',tmp_path/'arrival.json')
    from batch import suite
    args=list(suite(source))[16]
    record=run(args)['rows'][0]
    assert record['stopped'] and not record['false_release']
    if record['released']:
        assert record['release_gap']<=-4.85 and record['lifted']
    else:
        assert not record['release_command'] and record['held']
        assert record['events'].get('terminal_height_mismatch')


@pytest.mark.parametrize('kind',['base','ordinary','unknown','slipped','stale','duplicate','unseen','later','excess','loose','unverified'])
def test_overlap_compensation_uses_real_early_growth_only(kind):
    from r1_control.usbc.seat_proof import measured_bias
    stamp=2_500_000_000
    z=np.linspace(.9,4.1,18)
    shaft=np.c_[stamp+np.arange(18)*45_000_000,z,34.-5.5*(z-.55),np.full(18,34.)]
    early=np.array([[stamp-300_000_000,-1.4,34.,34.],[stamp-220_000_000,-1.,39.,34.],
                    [stamp-145_000_000,-.74,38.,34.],[stamp-90_000_000,-.4,37.,34.]])
    t=NS(shaft=shaft,lip_transition=early)
    j=NS(cfg={'_plane_normal':[0,0,1], '_depth_recovery':{'source':'verified_extraction'}},
        immersion=t,slip_mm=np.zeros(2),frozen_slip=np.zeros(2),crossed_rim=True,
        log=lambda *a,**kw:None)
    if kind=='ordinary':j.cfg.pop('_depth_recovery')
    if kind=='unknown':j.cfg.pop('_plane_normal')
    if kind=='slipped':j.slip_mm[0]=.25
    if kind=='stale':early[:,0]-=800_000_000
    if kind=='duplicate':early[1,0]=early[0,0]
    if kind=='unseen':early[:,2]=34.
    if kind=='later':early[:,0]+=450_000_000
    if kind=='excess':early[2,2]+=10
    if kind=='loose':j.coupled_shift=np.array([.3,0,0])
    if kind=='unverified':j.crossed_rim=False
    before=shaft.copy()
    if kind=='base':
        assert measured_bias(j,5.5)==pytest.approx(.55-1./5.5)
    else:
        assert measured_bias(j,5.5)==pytest.approx(.55)
    np.testing.assert_equal(before,shaft)

