"""Continuity and lateral impedance checks from controller output, with no device."""
import numpy as np
import pytest
from types import SimpleNamespace as NS
from scipy.spatial.transform import Rotation
from r1_control.rev123 import geometry_core,DT
from r1_control.rev123_path import RobotunePath,quintic_sample
from r1_control.usbc.geometry_usb import Target,profile,tip_pose
from r1_control.usbc.cartesian import tool_frame,plan
from r1_control.usbc.alignment import axes,tool_rotation,errors
from r1_control.usbc.plug_axis import plug_rotation,local_rotation,PlugAxisFilter
from r1_control.usbc.path_safety import verify_usb_trace
from geometry import verify_paper_trace
from transfer import OBS
from model import fk
Q=np.array([5.8,112.,11.87,89.27,-94.66,27.59,-66.09])

@pytest.mark.parametrize('tilt',[-5.,-3.,-.8,0.,.9,2.6,4.9])
def test_tip_axis_matches_oblique_surface(tilt):
    cfg=profile()
    tracker=PlugAxisFilter()
    for k in range(4):
        sleeve=NS(tilt_deg=tilt,width_px=36.,confidence=.9,support=20,
                  shoulder_observed=True,wall_rms_px=.3)
        tracker.add(NS(wrist=NS(age=.04,ns=1_000_000_000+40_000_000*k),sleeve=sleeve,
                       seat=None,held=object()))
    tracker.commit(cfg,lambda *a,**k:None)
    assert tracker.ready and cfg['_plug_tilt_deg']==tilt and cfg['_plug_depth_deg'] is None
    for angle in np.arange(-90,91,15):
        xyz=np.array([3.,-284.,75.])
        raw=np.array([[-16.5,-9.75,0.],[-16.5,9.75,0.],[16.5,-9.75,0.],[16.5,9.75,0.],[0,0,0.]])
        R=Rotation.from_euler('zyx',[angle,4.,-6.],degrees=True).as_matrix()
        t=Target(xyz+raw@R.T,True);n=axes(t)[:,2]
        hand=tool_rotation(t,np.eye(3),cfg)
        tip=plug_rotation(hand,cfg)
        assert abs(np.linalg.det(hand)-1)<1.e-12
        np.testing.assert_allclose(tip[:,0],-n,atol=1e-10)
        np.testing.assert_allclose(errors(t,xyz+n*3.,hand,cfg),[0.,0.,3.,0.,0.],atol=1e-7)
        assert np.isclose(-hand[:,0]@n,np.cos(np.deg2rad(tilt)))

def test_tilt_rejects_false_depth_and_duplicates():
    cfg=profile()
    cfg['_plug_depth_deg']=4.
    np.testing.assert_allclose(local_rotation(cfg),np.eye(3))
    tracker=PlugAxisFilter()
    s=NS(wrist=NS(age=.05,ns=100_000_000),sleeve=NS(tilt_deg=3.,width_px=36.,confidence=.9,
        support=20,shoulder_observed=True,wall_rms_px=.3),held=object(),seat=None)
    for _ in range(6):tracker.add(s)
    assert not tracker.commit(cfg,print) and not tracker.ready

@pytest.mark.parametrize('axis',[0,1,2])
def test_quintic_c2_at_every_waypoint(axis):
    cfg=profile()
    p,r=tip_pose(Q,cfg)
    route=plan(Q,Q,p+np.eye(3)[axis]*8.,r,cfg,.336)
    q=route.samples
    np.testing.assert_allclose(q[[0,-1],1:],0.,atol=1.e-10)
    joins=[]
    for a,b in zip(q,q[1:]):
        np.testing.assert_allclose(quintic_sample(a,b,0.),a,atol=1e-10)
        np.testing.assert_allclose(quintic_sample(a,b,1.),b,atol=1e-8)
        for u in (.2,.4,.6,.8):
            joins.append(quintic_sample(a,b,u))
    samples=np.asarray(joins)
    assert np.all(abs(samples[:,1])<=route.limits[0]+1.e-6)
    assert np.all(abs(samples[:,2])<=route.limits[1]+1.e-6)
    assert np.all(route.peaks<=route.limits+1.e-7)

def test_native_batch_matches_scalar_and_reference_validator():
    rng=np.random.default_rng(123)
    tool=tool_frame(profile())
    core=geometry_core()
    q=Q+rng.normal(0,.4,(64,7))
    poses=core.batch_fk(np.radians(q),OBS,tool)
    for point,row in zip(q,poses):
        p,r=tip_pose(point,profile())
        np.testing.assert_allclose(row[:3]*1000.+[0,0,26],p,atol=1.e-7)
        np.testing.assert_allclose(row[3:].reshape(3,3).T,r,atol=1.e-7)
    for _ in range(120):
        a=rng.uniform((-157,-2,-20,0,-130,-44,-90),(157,180,200,180,130,44,90))
        b=a+rng.normal(0.,1.6,7);path=np.linspace(a,b,31)
        def ok(test):
            try:test(path,'test')
            except RuntimeError:return False
            return True
        assert ok(verify_usb_trace)==ok(verify_paper_trace)

def test_relief_preserves_axial_reference_and_dissipates():
    rng=np.random.default_rng(123)
    core=geometry_core();cfg=profile()
    q=np.radians(Q);p,r,J=fk(q+OBS,cfg['tip_mm'],True)
    J[:3]+=np.cross(J[3:].T,r[:,1]*cfg['tip_side_mm']+r[:,2]*cfg['tip_cross_mm']).T
    n=-r[:,0]
    params=core.params()
    nonzero=0
    for _ in range(128):
        cmd=np.column_stack([q+rng.normal(0,.002,size=7),np.zeros((7,2)),params['kp'],params['kd']])
        relief=core.lateral_relief(q,OBS,tool_frame(cfg),n,cmd,.24)
        if np.linalg.norm(relief)<1e-9:continue
        nonzero+=1
        assert abs(n@J[:3]@relief)<1e-6
        assert np.max(abs(relief))<=.0800001
        assert relief@(cmd[:,0]-q)<=1e-9
        equivalent=J@(relief/params['kp'])
        assert abs(n@equivalent[:3])<1.e-6
        assert np.linalg.norm(equivalent[:3])<=.2500001
        assert np.linalg.norm(equivalent[3:])<1.e-7
    assert nonzero>85

def test_relief_gated_by_load_contact_and_freshness():
    q=np.radians(Q)
    c=geometry_core();cfg=profile();k=c.params()['kp']
    v=np.zeros(7);n=np.array([0.,0.,1.])
    path=RobotunePath(c.joint(q,q+.01,.3,.4),q,.3,'MoveJ',axis=n)
    path.calibrated_tool=tool_frame(cfg);path.calibrated_offsets=OBS
    path.compliance=NS(last=1.,carrier=NS(last=999_000_000,shift=np.zeros(3),good=[(1.,.3),(1.,.5)]),
                            buffer=[(1.,.2,.6)]*6)
    # Pure lateral error, with zero axial and rotational components.
    _,r,J=fk(q+OBS,cfg['tip_mm'],True)
    J[:3]+=np.cross(J[3:].T,r[:,1]*cfg['tip_side_mm']+r[:,2]*cfg['tip_cross_mm']).T
    p=np.column_stack((q+np.linalg.pinv(J)[:,0],v,v,k,c.params()['kd']))
    def run():return path.transverse_compliance(c,p.copy(),q,1.01,.01)
    value=run()
    assert np.any(value[:,2]) and np.all(value[:,[0,1,3,4]]==p[:,[0,1,3,4]])
    path.compliance.buffer=[(1.,.88,.6)]*6
    np.testing.assert_array_equal(run(),p)
    path.compliance.buffer=[(1.,.20,.6)]*6
    path.compliance.carrier.last=100_000_000
    np.testing.assert_array_equal(run(),p)
