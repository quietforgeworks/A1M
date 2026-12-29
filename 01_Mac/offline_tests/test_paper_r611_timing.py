from types import SimpleNamespace as Namespace

import numpy as np
import pytest

import geometry
import motion
import paper_ring_flow as paper
from r1_control import cartesian_pacing as pacing
from r1_control.controller import paper_jaw_velocity


@pytest.mark.parametrize("period", [.008, .010, .016, .033])
@pytest.mark.parametrize("residual", [1.53, 2.55, 4.02, 5.83])
def test_landing_observation_uses_elapsed_time(monkeypatch, period, residual):
    now=0.
    sequence=0

    def sleep(duration):
        nonlocal now
        now+=duration

    def read():
        nonlocal sequence
        sequence+=1
        return dict(mode="cartesian",fault=None,stale_channels=[],
                    cartesian_trajectory_active=False,joints=[
                        dict(q_rad=0.,q_cmd_deg=1.,stamp_ns=sequence,dq_rad_s=0.)
                        for _ in range(7)])

    def match(_kin,_pose,_goal,_tol,report,_branch):
        report.update(position_mm=residual,rotation_deg=.83,branch_max_deg=0.)
        return False

    monkeypatch.setattr(pacing,"time",Namespace(monotonic=lambda:now,sleep=sleep))
    monkeypatch.setattr(pacing,"pose_match",match)
    report={}
    pacing.arrived(None,read,np.zeros(7),since=np.zeros(7),report=report,
                   observe_settled=True,poll_interval=period,timeout=.5)
    assert report["arrival_check"]=="measured_landing_observation"
    assert .30<=now<=.30+3*period


@pytest.mark.parametrize("opening", [.62,.68])
def test_wrist_candidate_keeps_original_preparation_width(monkeypatch, opening):
    monkeypatch.setattr(geometry,"_ik",lambda pos,rot,seed:np.r_[pos,np.zeros(4)])
    monkeypatch.setattr(geometry,"grip",lambda q:q[:3])
    monkeypatch.setattr(geometry,"tool",lambda _q:np.eye(4))
    monkeypatch.setattr(geometry,"fixed_env",lambda *_:{})
    p=np.array([120.,-325.])
    prior=Namespace(opened=opening,hold=np.zeros(7),hover=np.r_[p,106.,np.zeros(4)],orientation=np.eye(3),
                    details={"yaw":0.,"grasp_z":38.})
    candidate=next(geometry.paper_battery_candidates(Namespace(roll=None),
        {"center":p}, {"pickup_only":True}, np.zeros(7), p, prior, None))
    assert candidate.opened==opening


@pytest.mark.parametrize("case", ["clear", "still_holding", "closing"])
def test_paper_release_issues_one_goal_and_waits_for_actual_clearance(monkeypatch, case):
    now=[0.]
    writes=[]
    def read(**kw):
        opening=min(.62,.15+.65*now[0]) if writes else .15
        moving_inward=case=="closing"
        stamp=round(now[0]*1e9)
        claw=dict(opening=opening,tau_nm=.12,active=True,
                  goal_opening=.68 if writes else .1415,force_scale=.25,mode=1,
                  stamp_ns=stamp,grasping=case=="still_holding",
                  dq_rad_s=-.2 if moving_inward else .9,torque_limited=False,fault=None)
        return dict(gripper=claw,joints=[
            dict(q_rad=0.,q_cmd_deg=0.,dq_rad_s=0.,stamp_ns=stamp) for _ in range(7)])

    monkeypatch.setattr(motion,"clock",lambda:now[0])
    m=motion.Motion.__new__(motion.Motion)
    m.kind="battery"
    m.paper_cycle=True
    m.stable=lambda *a,**kw:pytest.fail("release should reuse the fresh settled arm")
    m.gate=lambda *a:None
    m.poll=lambda:None
    m.state=read
    m.ctrl=Namespace(grip=lambda *_:pytest.fail("paper-specific motor mode expected"),
                     grip_paper_open=lambda goal,force:writes.append((goal,force)))
    m.stop=Namespace(wait=lambda dt:now.__setitem__(0,now[0]+dt))
    m.log=Namespace(note=lambda *a,**kw:None,snap=lambda *a:None)
    if case=="clear":
        result=m.jaw(.68,.25,purpose="release",settled=read())
        assert .38<=result["gripper"]["opening"]<.44
    else:
        with pytest.raises(motion.NoArrival):
            m.jaw(.68,.25,purpose="release",settled=read())
    assert writes==[(.68,.25)]


@pytest.mark.parametrize("remaining",[-1.4,1.4])
def test_free_travel_request_respects_motor_effort_and_leash(remaining):
    cap, squeeze = .45,.0875
    dq,position=paper_jaw_velocity(np.sign(remaining)*squeeze,0.,.2,remaining,
                                  np.sign(remaining)*3.2,.010,5.,5.,.05,cap,squeeze)
    assert dq*remaining>0. and abs(dq)==pytest.approx(3.2)
    assert abs(5.*position+.05*(dq-.2))<=cap-.025+1.e-9
    assert abs(position)<=squeeze
    dq,_=paper_jaw_velocity(0.,0.,0.,.02,3.2,.010,5.,5.,.05,cap,squeeze)
    assert dq==0.


def test_landing_calibration_is_local_and_bounded():
    cycle=paper.RingCycle(6)
    center=np.array([40.,-350.])
    for _ in range(4):
        cycle.learn_release_offset(np.array([.2,-4.6,5.2]),3,center)
    offset=cycle.release_offset(3,center)
    assert np.linalg.norm(offset[:2])<=2.
    assert -2.<=offset[1]<-1.
    assert 1.<offset[2]<=1.5
    np.testing.assert_array_equal(cycle.release_offset(3,center+[46.,0.]),np.zeros(3))
    np.testing.assert_array_equal(cycle.release_offset(4,center),np.zeros(3))


@pytest.mark.parametrize("inside", [True,False])
def test_quick_landing_respects_measured_bottom_region(monkeypatch, inside):
    now=[0.]
    def sleep(duration):
        now[0]+=duration
    def read():
        seq=round(now[0]*1e9)+1
        return dict(mode="cartesian",fault=None,stale_channels=[],cartesian_trajectory_active=False,
                    joints=[dict(q_rad=0.,q_cmd_deg=1.,stamp_ns=seq,dq_rad_s=0.)]*7)
    def match(_kin,_q,_goal,_tol,report,_branch):
        report.update(position_mm=4.6,rotation_deg=.9,branch_max_deg=0.)
        return False
    monkeypatch.setattr(pacing,"time",Namespace(monotonic=lambda:now[0],sleep=sleep))
    monkeypatch.setattr(pacing,"pose_match",match)
    report={}
    pacing.arrived(None,read,np.zeros(7),since=np.zeros(7),report=report,observe_settled=True,
                   measured_tolerance=pacing.arrival.Tolerance(6.,1.5),
                   measured_ready=lambda _q:inside,poll_interval=.01)
    if inside:
        assert report["arrival_check"]=="measured_landing_fast"
        assert .02<=now[0]<=.04
    else:
        assert report["arrival_check"]=="measured_landing_observation"
        assert .30<=now[0]<=.34
