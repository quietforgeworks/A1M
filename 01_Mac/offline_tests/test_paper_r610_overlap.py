from types import SimpleNamespace as S

import numpy as np
import pytest

from motion import Motion
from hardware import FeedbackError
from paper_ring_flow import PaperRingFlow, paper_blended_route
from r1_control.cartesian_trajectory import CartesianTrajectory


def jaw(opening,goal):
    return dict(opening=opening,goal_opening=goal,active=True,mode=1,
                fault=None,error_code=0,grasping=False,tau_nm=0.,speed_percent=100.)


def test_empty_retreat_continues_the_existing_release_command(monkeypatch):
    import paper_ring_flow as paper
    start=np.array([4.,8.,40.,0.,0.,0.,0.])
    high=start+np.array([0.,0.,75.,0.,0.,0.,0.])
    path=lambda u:start+u*(high-start)
    events=[]
    flow=PaperRingFlow.__new__(PaperRingFlow)
    flow.landing=np.zeros(2)
    flow.index=0
    flow.cycle=S()
    flow.next_source_observer=lambda:(lambda _:None,lambda:[])
    flow.transition=lambda name,**_:events.append(name)
    flow.released_ring=True
    flow.m=Motion.__new__(Motion)
    m=flow.m
    m.ctrl=S(grip=lambda goal,force:events.append(("open",goal,force)))
    m.poll=lambda:None
    m.gate=lambda *_:None
    m.log=S(note=lambda *a,**k:None)
    monkeypatch.setattr(paper,"grip",lambda q:q[:3])
    def state(q,g):
        return {"joints":[{"q_rad":r,"q_cmd_deg":d} for r,d in zip(np.radians(q),q)],"gripper":g}
    def move(label,route,title,**kwargs):
        assert label=="ready_raise" and route is path
        assert m.paper_empty_jaw==(paper.PAPER_JAW_OPENING,.38)
        m.validate_empty_jaw_motion(jaw(.39,paper.PAPER_JAW_OPENING))
        with pytest.raises(FeedbackError):
            m.validate_empty_jaw_motion(dict(jaw(.43,paper.PAPER_JAW_OPENING),grasping=True))
        with pytest.raises(FeedbackError):
            m.validate_empty_jaw_motion(jaw(.35,paper.PAPER_JAW_OPENING))
        events.append("arm_dispatched")
        kwargs["check"](jaw(.51,paper.PAPER_JAW_OPENING))
        return state(high,jaw(.53,paper.PAPER_JAW_OPENING))
    flow.move=move
    flow.finish_paper_return(state(start,jaw(.39,paper.PAPER_JAW_OPENING)),S(retreat=path,box={"center":np.zeros(2)}))
    assert events==["raise_empty","arm_dispatched","local_observation"]
    assert m.paper_empty_jaw is None


def test_blended_transfer_has_no_zero_velocity_barrier():
    p0=np.array([20.,80.,25.,40.,0.,20.,0.])
    via=p0+np.array([9.,-4.,4.,5.,3.,-1.,6.])
    final=via+np.array([3.,-8.,-.5,-10.,-.7,3.,.5])
    path=paper_blended_route(lambda u:p0+u*(via-p0),lambda u:via+u*(final-via))
    points=path(np.linspace(0.,1.,81))
    route=CartesianTrajectory.build(points,p0,p0,.48,np.full(7,1.5))
    times=np.linspace(.10*route.duration,.90*route.duration,160)
    steps=np.linalg.norm(np.diff([route.position(t) for t in times],axis=0),axis=1)
    assert min(steps)>1e-4
    np.testing.assert_allclose(route.position(route.duration),np.radians(final))


def test_startup_jaw_goal_overlaps_checked_approach_and_keeps_one_write(monkeypatch):
    import paper_ring_flow as paper
    flow=paper.PaperRingFlow.__new__(paper.PaperRingFlow)
    flow.position="park"
    q=np.zeros(7)
    goal=paper.PAPER_JAW_OPENING
    def sample(opening,target,stamp):
        return dict(joints=[dict(q_rad=0.,q_cmd_deg=0.)]*7,
                    gripper=dict(active=True,mode=1,fault=None,error_code=0,grasping=False,
                                 torque_limited=False,opening=opening,goal_opening=target,stamp_ns=stamp))
    initial=sample(.68,.68,1)
    flow.task=S(opened=goal,approach=lambda u:q,park=q)
    order=[]
    m=flow.m=S(cam=S(rgb_only=True),load=None,log=S(note=lambda *a,**k:None),
               ctrl=S(grip_paper_open=lambda target,_:order.append(("jaw",target)),
                      cartesian_trajectory=lambda _:None),
               paper_handoff=lambda *a,**k:initial,poll=lambda:None,gate=lambda *a:None)
    def move(label,path,title):
        assert m.paper_prepare_sweep[0]<goal and m.paper_prepare_sweep[1]>.68
        order.append(("arm",label))
        return sample(goal,goal,2)
    flow.move=move
    after=sample(goal,goal,5)
    flow.await_paper_open_receipt=lambda target,state:after
    assert flow.prepare_during_approach(initial)==(True,after)
    assert order==[("jaw",goal),("arm","approach")]
    assert m.paper_prepare_sweep is None and m.paper_empty_jaw is None
