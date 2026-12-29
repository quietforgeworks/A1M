from types import SimpleNamespace as S

import numpy as np
import pytest

from geometry import PAPER_PICK_DELTA,paper_battery_candidates,verify_paper_trace
from motion import timing_points
from paper_ring_flow import join_paper_paths
from r1_control import legacy_cart_motion as cart
from r1_control.cartesian_trajectory import CartesianTrajectory


def recorded_pick():
    # December 22 09:23 R7.1 fault. Source and pre-dispatch joint pose.
    origin=np.array([81.360,86.116,7.188,97.710,.287,-11.087,-.387])
    xy=np.array([-9.805,-332.456])
    obj={"center":xy,"z":50.5,"kind":"battery"}
    box={"center":xy,"half":np.zeros(2),"angle":0.,"z":0.,"paper_ring":True,"pickup_only":True}
    task=next(paper_battery_candidates(S(box=box,roll=None),obj,box,origin,
                                      xy+PAPER_PICK_DELTA,None,None))
    path,seam=join_paper_paths(task.approach,task.descend)
    return task,path,seam,origin


def test_recorded_pick_does_not_require_a_buffered_contact_envelope(monkeypatch):
    task,path,seam,origin=recorded_pick()
    with pytest.raises(ValueError,match="validated phase too long"):
        timing_points(path,"lower","battery",2.,100.,1.5)
    backend=cart.CartesianMotion.__new__(cart.CartesianMotion)
    backend.task_geometry=task
    backend.state=lambda **_:dict(buffered_rate_hz=100.,stream_cap=1.5)
    backend.arm=S(config=S(max_joint_speed_rad_s=1.5),
                  state_dict=lambda:dict(stream_cap=1.5))
    backend.feed=2.
    backend.kind="battery"
    monkeypatch.setattr(cart,"observed_rate",lambda _arm,rate:rate)
    backend.ctrl=S()
    def execute(label,fn,load,progress,check,native,rate,peak,deadline,quality):
        assert label==native=="lower"
        points=fn(np.linspace(0.,1.,111))
        route=CartesianTrajectory.build(points,origin,origin,.48,quality.thresholds,
                                        jerk_continuous=True,local_retiming=True)
        route.guard_transition(seam,lambda:False)
        for trace in route.validation_paths():
            verify_paper_trace(trace,"真实样本回放")
        assert 0.<route.transition_time<route.duration<deadline
        return route
    backend._execute=execute
    assert backend.segment("lower",path).duration>0


def test_other_paths_retain_their_original_validation(monkeypatch):
    backend=cart.CartesianMotion.__new__(cart.CartesianMotion)
    backend.task_geometry=S(box={})
    backend.state=lambda **_:dict(buffered_rate_hz=100.,stream_cap=1.5)
    backend.feed=2.
    backend.kind="battery"
    def validate(*_a,**_k):
        raise ValueError("legacy buffered envelope")
    monkeypatch.setattr(cart,"timing_points",validate)
    with pytest.raises(ValueError,match="legacy buffered envelope"):
        backend.segment("lower",lambda _:np.zeros(7))
