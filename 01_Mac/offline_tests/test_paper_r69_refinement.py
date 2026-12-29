import numpy as np
import pytest

import paper_ring_flow as paper


def test_measured_pickup_height_plus_one_is_a_soft_target():
    assert paper.release_height_from_pickup(37.8)==pytest.approx(38.3)
    assert paper.release_height_from_pickup(41.7,plane_shift=.4)==pytest.approx(42.6)
    assert paper.release_height_from_pickup(40.,clearance=2.75)==42.75
    for recorded_clearance in (3.495,8.287,10.035,12.042):
        assert paper.paper_release_height_ok(recorded_clearance,.999)
    assert not paper.paper_release_height_ok(50.,.999)


def test_large_wrist_disagreement_cannot_override_registered_circle():
    coarse=np.array([-75.3,-262.])
    np.testing.assert_allclose(paper.fused_paper_aim(coarse,coarse+[11.,11.]),coarse)
    np.testing.assert_allclose(paper.fused_paper_aim(coarse,coarse+[10.,0.]),coarse+[4.,0.])
    np.testing.assert_allclose(paper.fused_paper_aim(coarse,coarse+[2.,-2.]),coarse+[.8,-.8])


def test_one_descent_keeps_endpoint_and_monotonic_tail(monkeypatch):
    start=np.array([20.,-50.,160.,0.,0.,0.,0.])
    end=np.array([36.,-61.,39.,0.,0.,0.,0.])
    monkeypatch.setattr(paper,"grip",lambda q:np.asarray(q)[:3])
    monkeypatch.setattr(paper,"tool",lambda q:np.eye(4))
    monkeypatch.setattr(paper,"_ik",lambda point,orientation,seed:np.r_[point,np.zeros(4)])
    path=paper.smooth_descent(start,end)
    np.testing.assert_allclose(path(0.),start)
    np.testing.assert_allclose(path(1.),end)
    tail=np.array([path(u) for u in np.linspace(.86,1.,21)])
    np.testing.assert_allclose(tail[:,:2],np.tile(end[:2],(len(tail),1)))
    assert np.max(np.diff(tail[:,2]))<=0.


def test_confirmed_open_jaw_reuses_the_retreat_without_another_stop(monkeypatch):
    from types import SimpleNamespace as S
    import paper_ring_flow as paper
    start=np.array([4.,8.,40.,0.,0.,0.,0.])
    high=start+np.array([0.,0.,75.,0.,0.,0.,0.])
    path=lambda u:start+u*(high-start)
    def state(q):
        return {"joints":[{"q_rad":r,"q_cmd_deg":d} for r,d in zip(np.radians(q),q)],
                "gripper":{"opening":.48}}
    transition=[]
    flow=paper.PaperRingFlow.__new__(paper.PaperRingFlow)
    flow.m=S(poll=lambda:None)
    flow.transition=lambda name,**_:transition.append(name)
    flow.check_empty=lambda *_:None
    flow.ascent_path=lambda *_a,**_k:pytest.fail("retreat should use the released state")
    flow.index=0
    flow.landing=np.zeros(2)
    flow.cycle=S()
    flow.next_source_observer=lambda:(lambda _:None,lambda:[])
    monkeypatch.setattr(paper,"grip",lambda q:q[:3])
    def move(label,route,title,**kwargs):
        assert label=="ready_raise" and route is path
        assert flow.m.paper_reverse_exit
        return state(high)
    flow.move=move
    assert not flow.finish_paper_return(state(start),S(retreat=path,box={"center":np.zeros(2)}))
    assert flow.cycle.pending_deposit[0]==0
    assert transition==["raise_empty","local_observation"]
    np.testing.assert_allclose(flow.park,high)


def test_next_round_starts_without_a_fixed_wait(monkeypatch):
    from types import SimpleNamespace as S
    import paper_ring_flow as paper

    class Finished(Exception):
        pass

    calls=[]
    class Flow:
        def __init__(self,m,report,park,paper,cycle):
            self.index=cycle.ring
            self.park=park
            self.position="park"
            self.released_ring=True
            self.release_confirmed=True
        def prepare(self):
            calls.append(self.index)
            if self.index==0:
                raise Finished
        def grasp_once(self):
            pass
        def wait_for_next_attempt(self):
            pytest.fail("successful round must not wait")
    monkeypatch.setattr(paper,"PaperRingFlow",Flow)
    m=S(poll=lambda:None,set_task_geometry=lambda _:None,log=S(note=lambda *a,**k:None))
    cycle=paper.RingCycle(count=6)
    cycle.step=5
    with pytest.raises(Finished):
        paper.run_paper_cycle(m,lambda *_:None,np.zeros(7),S(expected_count=6),
                             lambda _:None,lambda _:None,cycle)
    assert calls==[5,0]
