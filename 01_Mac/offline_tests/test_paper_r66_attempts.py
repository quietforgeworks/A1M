import itertools
from types import SimpleNamespace

import numpy as np
import pytest

import paper_ring_flow as paper
from r1_control import cartesian_pacing as pacing


def target(x=0., y=0.):
    center=np.array([x,y])
    return dict(center=center,layout_xy=center+np.array([[0.,0.],[0.,90.],[140.,0.],[140.,90.]]))




@pytest.mark.parametrize("residual",[4.49,4.74,6.57,6.59,3.82,5.99])
def test_landing_stationary_pose_is_observed_without_matching_tcp_command(monkeypatch,residual):
    monotonic=itertools.count(start=0.,step=.04)
    monkeypatch.setattr(pacing,"time",SimpleNamespace(monotonic=lambda:next(monotonic),sleep=lambda _:None))
    timestamp=itertools.count(start=1)
    def read():
        seq=next(timestamp)
        return dict(mode="cartesian",fault=None,stale_channels=[],cartesian_trajectory_active=False,
                    joints=[dict(q_rad=0.,q_cmd_deg=1.,stamp_ns=seq,dq_rad_s=0.) for _ in range(7)])
    def match(_kin,_pose,_goal,_tol,report,_branch):
        if report is not None:report.update(position_mm=residual,rotation_deg=1.,branch_max_deg=0.)
        return report is None
    monkeypatch.setattr(pacing,"pose_match",match)
    report={}
    state=pacing.arrived(None,read,np.zeros(7),since=np.zeros(7),report=report,observe_settled=True)
    assert state["mode"]=="cartesian"
    assert report["arrival_check"]=="measured_landing_observation"


def test_ordinary_non_landing_route_keeps_original_endpoint_rule(monkeypatch):
    monotonic=itertools.count(start=0.,step=.04)
    monkeypatch.setattr(pacing,"time",SimpleNamespace(monotonic=lambda:next(monotonic),sleep=lambda _:None))
    timestamp=itertools.count(start=1)
    def read():
        seq=next(timestamp)
        return dict(mode="cartesian",fault=None,stale_channels=[],cartesian_trajectory_active=False,
                    joints=[dict(q_rad=0.,q_cmd_deg=1.,stamp_ns=seq,dq_rad_s=0.) for _ in range(7)])
    def match(_kin,_pose,_goal,_tol,report,_branch):
        if report is not None:report.update(position_mm=4.7,rotation_deg=1.,branch_max_deg=0.)
        return report is None
    monkeypatch.setattr(pacing,"pose_match",match)
    with pytest.raises(pacing.SettledMiss):
        pacing.arrived(None,read,np.zeros(7),since=np.zeros(7))



def test_observation_gate_never_accepts_active_motion(monkeypatch):
    clock=itertools.count(start=0.,step=.05)
    monkeypatch.setattr(pacing,"time",SimpleNamespace(monotonic=lambda:next(clock),sleep=lambda _:None))
    frame=itertools.count(start=1)
    def read():
        stamp=next(frame)
        return dict(mode="cartesian",fault=None,stale_channels=[],cartesian_trajectory_active=True,
                    joints=[dict(q_rad=0.,q_cmd_deg=1.,stamp_ns=stamp,dq_rad_s=0.) for _ in range(7)])
    def match(_kin,_pose,_goal,_tol,report,_branch):
        if report is not None:
            report.update(position_mm=4.7,rotation_deg=1.,branch_max_deg=0.)
        return False
    monkeypatch.setattr(pacing,"pose_match",match)
    with pytest.raises(TimeoutError):
        pacing.arrived(None,read,np.zeros(7),since=np.zeros(7),timeout=.5,observe_settled=True)




def test_checkpoint_waits_for_reconnected_fresh_feedback(monkeypatch):
    from r1_control import legacy_cart_motion as cart

    def frame(i,*,connected=True,stale=False):
        return dict(connected=connected,mode="cartesian",fault=None,stop_unconfirmed=False,
                    stream_blocked=False,motion_active=False,cartesian_trajectory_active=False,
                    stale_channels=["J6"] if stale else [], velocity_events=(0,0),
                    gripper=dict(stamp_ns=i),
                    joints=[dict(q_rad=0.,dq_rad_s=0.,stamp_ns=i) for _ in range(7)])

    frames=iter((frame(1,connected=False),frame(1,stale=True),frame(2),
                 frame(2),frame(3),frame(4)))
    m=cart.CartesianMotion.__new__(cart.CartesianMotion)
    holds=[];notices=[]
    m.arm=object()
    m.stop=SimpleNamespace(wait=lambda _:False)
    m.ctrl=SimpleNamespace(state=lambda:next(frames))
    m.cam=SimpleNamespace(epoch=2,eye="calibrated-source",
                          shutdown=SimpleNamespace(is_set=lambda:False),
                          wait_frames=lambda *a,**kw:(object(),object()))
    m.paper_camera_eye=m.cam.eye
    m.epoch=1
    m.reset_pick_evidence=lambda:None
    m.poll=lambda:None
    m.notify=lambda *args:notices.append(args)
    m.log=SimpleNamespace(note=lambda key,**kw:notices.append((key,kw)))
    monkeypatch.setattr(cart,"hold_measured",lambda arm:holds.append(arm))
    monkeypatch.setattr(cart,"healthy",lambda *_a,**_k:None)
    import motion
    monkeypatch.setattr(motion,"healthy",lambda *_a,**_k:None)
    result=m.wait_paper_checkpoint(hold=True)
    assert result["gripper"]["stamp_ns"]==4
    assert holds==[m.arm]
    assert m.epoch==2
    assert any(notice[0]=="paper_camera_feedback_recovered" for notice in notices)
    assert notices[-1][0]=="paper_checkpoint_restored"
