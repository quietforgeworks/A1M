"""Synthetic frames and measured joint samples only. No device access."""
from types import SimpleNamespace as NS
import numpy as np
import pytest

from r1_control.usbc.high_recovery import MeasuredArc,allow_offscreen,pull_view,pull_options
from r1_control.usbc.geometry_usb import profile,Target,orientation,tip_pose
from r1_control.usbc.alignment import axes,tool_rotation


def curve():
    # The first leg initially moves farther away from its final pose.
    p=np.zeros((301,3,7))
    p[:101,0,0]=np.linspace(0.,10.,101)
    p[100:201,0,0]=10.
    p[100:201,0,1]=np.linspace(0.,10.,101)
    p[200:,0,0]=np.linspace(10.,0.,101)
    p[200:,0,1]=10.
    return NS(kind='MoveJ/curve',axis=None,samples=np.radians(p),elapsed=0.)


def sample(arc,f,q,offset=0):
    stamp=round((10.+.01*f)*1.e9)+offset
    return arc.advance(q,[stamp]*7,10.+.01*f,native_ns=stamp+2_000_000)


def test_movej_credits_only_monotone_encoder_arc():
    c=curve();arc=MeasuredArc(c)
    x=[sample(arc,i,q) for i,q in enumerate(np.degrees(c.samples[:,0]),1)]
    assert sum(x[:100])>15 and sum(x[100:200])>15 and sum(x[200:])>15
    assert c.elapsed==0.


def test_native_and_host_epochs_need_explicit_conversion():
    c=curve();arc=MeasuredArc(c)
    q=np.degrees(c.samples[:,0])
    assert any([sample(arc,i,q[i],offset=189_200_000_000_000) for i in range(12)])
    arc=MeasuredArc(c)
    assert not any(arc.advance(q[i],[189_200_000_000_000+i*10_000_000]*7,10.+.01*i)
                   for i in range(12))


@pytest.mark.parametrize('kind',['MoveL','MoveL/arc','MoveJ/other','departure','axial','micro'])
def test_not_available_to_contact_or_other_kinds(kind):
    c=curve()
    if kind=='departure':c.departing=True
    elif kind=='axial':c.axis=np.array([0.,0.,1.])
    elif kind=='micro':c.micro_step=np.ones(3)
    else:c.kind=kind
    arc=MeasuredArc(c)
    assert not arc.enabled
    assert not any(sample(arc,i,q) for i,q in enumerate(np.degrees(c.samples[:,0])))


@pytest.mark.parametrize('failure',['static','noise','reverse','off_path','repeated','expired',
                                   'future','one_stale','unsynced','teleport','nan','replay'])
def test_references_and_bad_samples_cannot_prevent_timeout(failure):
    c=curve();arc=MeasuredArc(c);path=np.degrees(c.samples[:,0])
    for i in range(21):sample(arc,i,path[i])
    credited=[]
    for k in range(1,501):
        i=k+20;c.elapsed=.01*i
        now=10.+.01*i
        stamps=np.full(7,round(now*1.e9),dtype=np.int64)
        q=path[min(20+k,100)].copy()
        if failure=='static':q=path[20].copy()
        if failure=='noise':q=path[20]+np.full(7,.028*(-1)**k)
        if failure=='reverse':q=path[max(0,20-k)]
        if failure=='off_path':q[3]=1.05
        if failure=='repeated':stamps[:]=10_200_000_000
        if failure=='expired':stamps-=55_000_000
        if failure=='future':stamps+=5_000_000
        if failure=='one_stale':stamps[3]=10_200_000_000
        if failure=='unsynced':stamps[6]-=17_000_000
        if failure=='teleport':q=path[220]
        if failure=='nan':q[0]=np.nan
        if failure=='replay':q=path[abs((k+20)%40-20)]
        credited.append(arc.advance(q,stamps,now))
    assert not any(credited)


def job_at_target():
    cam=object();now=100_000_000_000
    cfg=profile()
    xyz=np.array([123.49859,-280.34465,79.41820])
    yaw=2.397
    a,b=orientation(yaw)[:,2],orientation(yaw)[:,1]
    t=Target(np.stack([xyz+l*a+w*b for l,w in
                ((-16.5,-9.75),(-16.5,9.75),(16.5,-9.75),(16.5,9.75),(0.,0.))]),True)
    q=np.array([38.0269845,86.0430090,58.1469621,88.9951500,-24.2652396,-26.3313110,-15.8030148])
    p,r=tip_pose(q,cfg)
    f=NS(stamp_ns=now-40_000_000,confidence=.95,observed=True,uncertainty_px=1.5)
    s=NS(cam=cam,face=None,scene=NS(age=.04,ns=f.stamp_ns),forecast=f,
         wrist=NS(age=.07,ns=now-70_000_000,image=NS(shape=(1080,1920,3))),
         point=np.array([419.54,321.77]),live=lambda:True)
    job=NS(d=NS(cam=cam),cfg=cfg,target=t,engaged=False,contact_sent=False,
           hold_for_contact=False,baseline=None,contact_start=None,finishing=False,
           occupied=False,effort=NS(error=None),arm=NS(dispatched=True,commanded_tip=lambda:p),
           vision_lost=99.57,grip_ready=lambda:True,tr=NS(latest=s),
           _wrist_scene_pair=(cam,now-450_000_000,s.point.copy()))
    return job,s,q,now


@pytest.mark.parametrize('why',['valid','moved','other_camera','old_anchor','old_frame','no_pose',
    'coasting','hidden','stale_global','uncertain','low','sleeve_lost','grasped','engaged',
    'contact_sent','hold_for_contact','finishing','missing_pair','not_sent','wrist_back'])
def test_only_a_current_stationary_global_observation_can_bridge_high_turn(why):
    j,s,q,now=job_at_target()
    if why=='moved':s.point[0]+=4.
    if why=='other_camera':s.cam=object()
    if why=='old_anchor':j._wrist_scene_pair=(s.cam,now-5_000_000_000,s.point)
    if why=='old_frame':s.wrist.ns-=180_000_000
    if why=='no_pose':q=None
    if why=='coasting':s.forecast.observed=False
    if why=='hidden':s.contact_occluded=True
    if why=='stale_global':s.scene.age=.4
    if why=='uncertain':s.forecast.confidence=.25
    if why=='low':j.arm.commanded_tip=lambda:np.array([123.,-280.,99.])
    if why=='sleeve_lost':j.grip_ready=lambda:False
    if why=='grasped':j.occupied=True;j.closed=True
    if why in ('engaged','contact_sent','hold_for_contact','finishing'):setattr(j,why,True)
    if why=='missing_pair':j._wrist_scene_pair=None
    if why=='not_sent':j.arm.dispatched=False
    if why=='wrist_back':s.face=object()
    assert allow_offscreen(j,s,q,now)==(why=='valid')


@pytest.mark.parametrize('why',['valid','low','held','missing','three','weak','covered','closed'])
def test_preview_never_targets_a_contact_or_an_unmeasured_post(why):
    j,s,q,now=job_at_target();t=j.target;t.slot=False
    j.occupied=True
    s.face=NS(measured_marks=4,confidence=.92,plugged=True)
    p=t.xyz+np.array([0.,0.,42.])
    r=orientation(t.angle+.95)
    if why=='low':p[2]-=25.
    if why=='held':j.occupied=False
    if why=='missing':s.face.plugged=False
    if why=='three':s.face.measured_marks=3
    if why=='weak':s.face.recenter_only=True
    if why=='covered':s.contact_occluded=True
    if why=='closed':j.closed=True
    v=pull_view(j,t,p,r,now)
    if why!='valid':assert v is None;return
    np.testing.assert_allclose(v.center-v.normal*v.depth,t.xyz+j.cfg['grasp_height_mm']*axes(t)[:,2])
    assert v.height+v.depth>=12.


def test_ignore_the_same_oblique_pose_only_when_real_alternatives_exist():
    j,s,q,now=job_at_target();j.occupied=True
    t=j.target;p=t.xyz+np.array([29.,0.,30.])
    r=tool_rotation(t,np.eye(3),j.cfg)
    same=(0.,p+.02,r,True);better=(2.,p+[0.,0.,8.],r,True)
    assert pull_options(j,t,p,r,[same,better])==[better]
    assert pull_options(j,t,p,r,[same])==[same]
    j.engaged=True
    assert pull_options(j,t,p,r,[same,better])==[same,better]


@pytest.mark.parametrize('mode',['continuous','without_arc','stopped','dither','off_path','old_stamp','blocked'])
def test_real_arrival_watchdog_still_times_out_without_measured_advancement(monkeypatch,mode):
    from r1_control import cartesian_pacing as pacing
    # Fifteen seconds along three physical legs. Cartesian distance to
    # the final point increases continuously during the first five.
    raw=curve()
    x=np.linspace(0.,300.,1501)
    q=np.stack([np.interp(x,np.arange(301),s) for s in raw.samples[:,0].T],axis=1)
    raw.samples=np.zeros((len(q),3,7));raw.samples[:,0]=q
    arc=MeasuredArc(raw)
    class Clock:
        ticks=0
        def monotonic(self):return 20.+.01*self.ticks
        def sleep(self,_):self.ticks+=1
    clock=Clock()
    monkeypatch.setattr(pacing,'time',clock)
    kin=NS(fk=lambda v:NS(position=v[:3]*.1,rotation=np.eye(3)),orientation_error_rad=lambda a,b:0.)
    def read():
        i=clock.ticks
        measured=q[min(i,len(q)-1)].copy()
        now=round(clock.monotonic()*1.e9)
        if mode=='stopped':measured=q[0]
        if mode=='dither':measured=q[0]+np.radians(.012*(-1)**i)
        if mode=='off_path':measured[4]=np.radians(.92)
        if mode=='old_stamp':now-=70_000_000
        js=[dict(q_rad=v,q_cmd_deg=float(np.degrees(a)),dq_rad_s=0.,stamp_ns=now)
            for v,a in zip(measured,q[min(i,len(q)-1)])]
        return dict(joints=js,cartesian_trajectory_active=i<len(q),
                    mode='cartesian',fault=None,stale_channels=[],j2_blocked=mode=='blocked')
    args=dict(since=[1]*7,timeout=18.,poll_interval=.010,tolerance=pacing.arrival.Tolerance(.2,.2),
              arc_progress=arc.advance if mode!='without_arc' else None)
    if mode=='continuous':
        result=pacing.arrived(kin,read,np.degrees(q[-1]),**args)
        assert not result['cartesian_trajectory_active'] and clock.ticks>=1503
    else:
        with pytest.raises(TimeoutError,match='未取得有效进展'):
            pacing.arrived(kin,read,np.degrees(q[-1]),**args)
        assert 400<=clock.ticks<410
