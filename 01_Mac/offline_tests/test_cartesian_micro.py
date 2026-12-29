import numpy as np
import pytest
from types import SimpleNamespace as NS
from r1_control.cartesian_micro import MicroMove,TipWindow,landing_metrics
from r1_control.cartesian_friction import apply_alignment_friction
from r1_control.usbc.cartesian import plan,tip_pose
from r1_control.usbc.geometry_usb import profile
from r1_control.usbc.seating import SeatHistory,Contact
from r1_control.usbc.precision import observed_along

@pytest.mark.parametrize('clockwise',[1,-1])
def test_translation_preserves_reference(clockwise):
    n=np.array([0.,0.,1.])
    p=np.array([0.,0.,6.])
    cmd=p+[3.9,.7,-.3]
    move=MicroMove(np.array([clockwise*1.,0.,0.]),n)
    end,rot,step=move.resolve(p,np.eye(3),cmd,np.eye(3),p,np.eye(3))
    assert step[0]*clockwise>.5
    np.testing.assert_allclose(step[1:],0.,atol=1e-10)
    np.testing.assert_allclose(cmd+step,end)
    assert np.linalg.norm((end-p)[:2])<=4.85

def test_trajectory_samples_oblique():
    cfg=profile()
    q=np.array([18.,108,10,95,-82,-5,-77])
    command=q+np.array([.10,.15,.05,0.,.21,0.,.15])
    p,r=tip_pose(q,cfg);cmd,_=tip_pose(command,cfg)
    n=-r[:,0];u=r[:,1]
    move=MicroMove(p-6*n+u,n)
    path=plan(q,command,p+u,r,cfg,.336,micro=move)
    assert path.micro_step is not None and path.duration>=.16
    xyz=np.array([tip_pose(j,cfg)[0] for j in next(path.validation_paths())])
    assert np.min(np.diff((xyz-cmd)@u))>=-1e-6
    assert np.max(abs((xyz-cmd)@n))<.005
    assert np.linalg.norm(xyz[-1]-cmd-path.micro_step)<.005

def test_window_and_feedback():
    w=TipWindow()
    for i in range(3):assert not w.add([0,0,0],[i]*7)
    assert not w.add([0,0,0],[3]*6+[2])
    assert w.add([0,0,.03],[4]*7)
    assert not w.add([0,0,.03],[180000000]*7)
    assert not landing_metrics(np.zeros(3),np.array([.1,.3,0]),np.array([1.,0,0]))['within_micro']

def test_measured_axis_fade():
    zero=np.zeros(7)
    route=NS(micro_step=np.ones(3),goal=zero+.001,start=zero,measured_start=zero-.003)
    def calc(progress):
        torque=zero.copy()
        apply_alignment_friction(torque,zero,zero+.0002,route.measured_start+.001*progress,zero+20,.01,zero+50,route=route)
        return torque[0]
    assert calc(0)>calc(.85)>calc(1.1)==0

def test_clean_sleeve_needs_approach():
    for prior in (False,True):
        history=SeatHistory()
        if prior:history.add(Contact(1000000000,929,466,164,.01,.72,.15,False,False))
        for stamp in [1200000000,1250000000,1300000000]:
            history.add(Contact(stamp,929,465,173,.01,.585,.03,True,False,True))
        assert history.confirmed()==prior

def test_long_axis_estimator_uses_fresh_consistent_marks():
    shots=[Contact(t,929,465,165,.01,.72,.15,False,False) for t in [1000000000,1030000000,1060000000]]
    assert .20<observed_along(.36,2.,0.,0.,shots,1100000000)<.3
    assert observed_along(.36,2.,0.,0.,shots,2100000000)==.36
    assert observed_along(2.,2.,0.,0.,shots,1100000000)==2.

@pytest.mark.parametrize("travel,drop,expected",[(6.9,.2,True),(4.1,.2,False),(6.9,.02,False)])
def test_clean_contact_discounts_free_travel(travel,drop,expected):
    from r1_control.usbc.seating import seated_after_settling
    history=SeatHistory()
    history.add(Contact(1000000000,929,466,164,.01,.72,.15,False,False))
    for stamp in [1400000000,1450000000,1500000000]:
        history.add(Contact(stamp,929,465,173,.01,.585,.03,True,False,True))
    p=np.array([0.,0.,78.]);face=NS(xyz=np.array([0.,0.,75.]),angle=0.)
    baseline=(p,None,face.xyz,0.,np.array([0.,0.,1.]))
    effort=dict(status='measured',load_break=dict(start_s=1.1,end_s=1.3,travel_mm=2.,drop_nm=drop))
    assert seated_after_settling(history,baseline,p-[0,0,travel],face,effort,1550000000)==expected
