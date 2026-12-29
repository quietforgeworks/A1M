"""Independent geometry, permission and correction checks. No hardware."""
from dataclasses import replace
from types import SimpleNamespace as NS
from unittest.mock import Mock
import time
import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from r1_control.usbc import tasks
from r1_control.usbc.alignment import axes
from r1_control.usbc.precision import fuse_planar_axis,locked_planar_goal
from test_usb89 import make


def sample(value,confidence=.92,sigma=.10):
    return NS(error_mm=value,confidence=confidence,sigma_mm=sigma,source='observed')


def trial(a,b,gap=4.8,optic=None):
    j=make(gap)
    j.baseline=None
    q,_,r=j.pose()
    basis=axes(j.target)
    p=j.target.xyz+basis@np.asarray([a,b,gap])
    j.pose=lambda:(q,p,r)
    j.arm.commanded_tip.return_value=p.copy()
    if optic is not None:
        j.axis_evidence=NS(stamp_ns=j.seats.samples[-1].stamp,long=sample(optic[0]),
                           short=sample(optic[1]),as_dict=lambda:{})
    return j


@pytest.mark.parametrize('value,conf,sigma',[
    (None,.99,.15),(.6,.3,.1),(.5,.95,.47),(.9,.95,0.),
    (np.nan,.95,.1),(.9,np.inf,.1),(.9,.86,np.nan)])
def test_invalid_optical_axis_leaves_original_signal(value,conf,sigma):
    assert fuse_planar_axis(.96,.91,sample(value,conf,sigma),.24)==.91


@pytest.mark.parametrize('geometric,visual',[(.6,-.45),(-.45,.32),(.55,5.),(-.25,-.05)])
def test_observation_cannot_reverse_or_erase_a_real_miss(geometric,visual):
    assert fuse_planar_axis(geometric,geometric,sample(visual),.24)==geometric


@pytest.mark.parametrize('axis',[0,1])
def test_each_exposure_dimension_has_its_own_weight(axis):
    values=[1.1,-1.1]
    image=[None,None];image[axis]=values[axis]*.7
    j=trial(*values,optic=image)
    _,p,r=j.pose()
    fused=j.entry_error(j.target,p,r)[:2]
    np.testing.assert_allclose(j.axis_geometric,values)
    assert abs(fused[axis])<abs(values[axis])
    assert fused[1-axis]==pytest.approx(values[1-axis])
    assert not j.axis_eligible


@pytest.mark.parametrize('reason',['old','unmatched','engaged','hold','pending','occupied'])
def test_no_image_increment_from_a_different_frame_or_during_contact(reason):
    j=trial(.75,-.8,optic=[.52,-.55])
    if reason=='old':
        for i,s in enumerate(j.seats.samples):
            j.seats.samples[i]=replace(s,stamp=s.stamp-220_000_000)
        j.axis_evidence.stamp_ns=j.seats.samples[-1].stamp
    if reason=='unmatched':j.axis_evidence.stamp_ns-=1
    if reason=='engaged':j.engaged=True
    if reason=='hold':j.hold_for_contact=True
    if reason=='pending':j.contact_start=object()
    if reason=='occupied':j.occupied=True
    _,p,r=j.pose()
    np.testing.assert_allclose(j.entry_error(j.target,p,r)[:2],[.75,-.8])
    assert j.axis_evidence is None


@pytest.mark.parametrize('a,b',[(.34,0.),(0.,.29)])
def test_even_a_favorable_sleeve_projection_cannot_authorize_entry(a,b):
    j=trial(a,b,3.)
    for i,s in enumerate(j.seats.samples):
        j.seats.samples[i]=replace(s,span=165.,separation=.72,side=-.006)
    _,p,r=j.pose();j.entry_error(j.target,p,r)
    assert max(np.abs(j.axis_entrance)/[.32,.24])<=1.
    assert not j.axis_eligible
    assert not j.advance()
    assert not j.engaged
    assert j.arm.go.called and j.arm.go.call_args.kwargs.get('axial') is None


@pytest.mark.parametrize('lock,index',[('along',0),('across',1)])
@pytest.mark.parametrize('command_z',[-.85,.4])
def test_fallback_projection_respects_the_actual_port_frame(lock,index,command_z):
    B=Rotation.from_rotvec([.18,-.09,.7]).as_matrix()
    tip=np.array([-50.,-310.,78.])
    command=tip+B@np.array([1.,-.6,command_z])
    point=tip+B@np.array([.2,-.1,-1.])
    end=locked_planar_goal(point,tip,command,B,lock)
    assert abs((end-command)@B[:,index])<1.e-9
    assert abs((end-point)@B[:,1-index])<1.e-9
    assert (end-tip)@B[:,2]>=-1.e-9 and (end-command)@B[:,2]>=-1.e-9


@pytest.mark.parametrize('lock,initial,desired',[
    ('along',(.12,-1.51),(0.,-1.51)),('across',(-1.42,.08),(-1.42,0.))])
def test_lock_only_changes_the_micro_endpoint(monkeypatch,lock,initial,desired):
    from r1_control.usbc import axis_control
    j=trial(*initial)
    j.effort=NS(error=None)
    _,p,r=j.pose()
    B=axes(j.target)
    lead=np.array([.8,-.21,-.36])
    command=p+B@lead
    j.arm.commanded_tip.return_value=command
    fn=Mock(return_value=(*desired,lock))
    monkeypatch.setattr(axis_control,'select_correction',fn)
    assert not j.align(2.5)
    fn.assert_called_once()
    assert not j.engaged and not j.axis_eligible
    np.testing.assert_allclose(j.axis_geometric,initial)
    np.testing.assert_allclose(j.axis_fused,fn.call_args.args[4:6])
    assert min(abs(z) for z in j.axis_fused)>0.
    opts=j.arm.go.call_args.kwargs
    micro=opts['micro']
    assert micro.lock==lock
    np.testing.assert_allclose(micro.basis,B)
    index=0 if lock=='along' else 1
    for _,point,aim,free in opts['options']:
        assert not free and abs((point-command)@B[:,index])<1.e-8
        assert (point-p)@B[:,2]>=-1.e-8
    _,point,aim,_=opts['options'][0]
    end,_,delta=micro.resolve(p,r,command,r,point,aim)
    assert abs((end-command)@B[:,index])<1.e-8
    assert delta@B[:,2]>=-1.e-8
    assert (delta@B[:,1-index])*desired[1-index]<0.


@pytest.mark.parametrize("field",["near","engaged","contact_sent","hold_for_contact","moving","hidden","obstructed"])
def test_plug_axis_never_changes_in_flight_or_in_contact(field):
    j=trial(.1,1.)
    j.near=field=='near'
    if field in ('engaged','contact_sent','hold_for_contact'):setattr(j,field,True)
    j.plug_axis=Mock()
    j.slip_tracker=Mock()
    j.slip_tracker.allow_reference=False
    ns=time.monotonic_ns()
    j.grip_slip=NS(status='stable',stamp_ns=ns-40_000_000)
    j.slip_log_ns=ns
    j.slip_tracker.update.return_value=NS(status='stable',stamp_ns=ns,confidence=.91,
        axial_mm=0.,lateral_mm=0.,rotation_deg=0.)
    seat=replace(j.seats.samples[-1],stamp=ns,hidden=field=='hidden',obstructed=field=='obstructed')
    shot=NS(wrist=NS(ns=ns),held=object(),seat=seat)
    j.track_slip(shot,{},moving=field=='moving')
    j.plug_axis.add.assert_not_called()
    j.plug_axis.commit.assert_not_called()


@pytest.mark.parametrize('lock,vals',[
    ('along',(0.,1.52)),('across',(-1.48,0.)),(None,(.83,-.74))])
@pytest.mark.parametrize('gap',[3.3,5.6])
def test_reversal_damps_overshoot_and_respects_original_ceiling(lock,vals,gap):
    from r1_control.cartesian_micro import MicroMove
    B=Rotation.from_rotvec([.1,-.12,.53]).as_matrix()
    tip=np.array([-50.,-310.,78.])
    n=B[:,2]
    error=B[:,:2]@np.array(vals)
    target=tip-gap*n+error
    command=tip+B@np.array([.78,-.66,0.])
    def step(prior):
        move=MicroMove(target,n,prior,lock=lock,basis=B)
        return move.resolve(tip,B,command,B,tip+error,B)[-1]
    a=step(None)
    b=step(-error)
    assert 0<np.linalg.norm(a)<=min(np.linalg.norm(error),.60 if gap<=4. else 1.65)+1.e-9
    assert 0<np.linalg.norm(b)<=min(.4*np.linalg.norm(error),np.linalg.norm(a))+1.e-9
    assert abs(a@n)<1.e-9 and abs(b@n)<1.e-9
    assert float(a@error)>0. and float(b@error)>0.
    # A deliberately stronger follower is allowed to cross zero, but must
    # not be mistaken for an aligned observation if it leaves the band.
    remaining=B[:,:2].T@(error-1.10*a)
    overshoot=-np.sign(vals)*remaining
    assert np.all(overshoot<[.32,.24])


@pytest.mark.parametrize('cause',['tipped','yaw','contact','uncertain','unseen','not_clear','wrong_axis'])
def test_previously_held_axis_no_longer_eligible(cause):
    from r1_control.usbc.axis_control import select_correction
    j=trial(.012,-1.31)
    _,p,r=j.pose()
    vals=list(j.entry_error(j.target,p,r))
    def query():return select_correction(j,j.target,p,r,*vals)
    assert query()[2]=='along'
    if cause=='tipped':vals[4]=np.deg2rad(1.13)
    if cause=='yaw':vals[3]=np.deg2rad(-1.13)
    if cause=='contact':j.contact_sent=True
    if cause=='uncertain':j.hold_for_contact=True
    if cause=='unseen':j.edge_mode=False
    if cause=='not_clear':vals[2]=2.39
    if cause=='wrong_axis':j.axis_geometric=(.64,-1.31)
    assert query()==(vals[0],vals[1],None)


@pytest.mark.parametrize('kind',['missing','mismatched','occluded'])
def test_loss_after_transverse_step_does_not_start_insertion(monkeypatch,kind):
    import test_rt123_flow as flow
    from hardware import StopRequest
    pose=flow.entry_pose
    class Camera(flow.Camera):
        def expose(self,stamp,q,gap):
            super().expose(stamp,q,gap)
            if getattr(self.sim.job,'axis_lock',None) and not hasattr(self,'begin'):
                self.begin=stamp
            if not hasattr(self,'begin'):return
            if stamp-self.begin>900_000_000:self.sim.cancel.set()
            if kind=='missing':
                self.latest.seat=self.latest.face=None
            elif kind=='mismatched':
                self.sim.trace.pose_at=lambda ns:None
            elif self.latest.seat:
                self.latest.seat=replace(self.latest.seat,obstructed=True)
    monkeypatch.setattr(flow,'entry_pose',lambda cfg:pose(cfg,5.4,-.01,-1.45))
    monkeypatch.setattr(flow,'Camera',Camera)
    sim=flow.SimClock(monkeypatch,'axis_loss')
    sim.usb.frames=10
    with pytest.raises((StopRequest,RuntimeError)):sim.run()
    assert hasattr(sim.usb,'begin')
    assert not sim.press_starts
    assert min(z for _,_,z,_ in sim.trajectory)>5.
    sim.assert_held()


@pytest.mark.parametrize('sign',[-1.,1.])
@pytest.mark.parametrize('long,short,height,priority',[
    (-.89,.17,5.24,'across'),(.01,1.45,5.74,'along'),(2.28,.02,5.31,'across')])
def test_observed_offset_magnitudes_in_both_directions(monkeypatch,sign,long,short,height,priority):
    import test_rt123_flow as flow
    pose=flow.entry_pose
    monkeypatch.setattr(flow,'entry_pose',lambda cfg:pose(cfg,height,-sign*long,-sign*short))
    sim=flow.SimClock(monkeypatch,'axis_sign')
    sim.usb.frames=10
    sim.run()
    records=sim.records
    first=next(r for r in records if r['event']=='axis_priority')
    assert first['hold']==priority
    secondary=1 if priority=='across' else 0
    motion=next(r['report'] for r in records if r['event']=='receipt' and
                r['report'].get('axis_lock')==priority)
    request=np.array(motion['axis_request_mm'])
    feedback=np.array(motion['axis_actual_mm'])
    assert abs(request[2])<1.e-7
    assert abs(request[secondary])<=.30*abs(request[1-secondary])+1.e-7
    assert np.linalg.norm(request)<=1.650001
    assert np.linalg.norm(request-feedback)<.05
    actual=first['geometric']
    assert np.sign(actual[1-secondary])==np.sign(sign*[long,short][1-secondary])
    assert request[1-secondary]*actual[1-secondary]<0.
    assert len(sim.press_starts)==len(sim.grip_calls)==1
    assert sim.grip_calls[0][2]==pytest.approx(-5.5,abs=.12)
    events=[r['event'] for r in records]
    assert events.count('seat_confirmed')==events.count('released')==events.count('lifted')==1
    assert events.index('axis_priority')<events.index('seat_confirmed')<events.index('released')
    assert events.index('released')<events.index('lifted')
    sim.assert_rev123()
