from types import SimpleNamespace as S

import numpy as np
import pytest

import paper_ring_flow as paper


def test_second_ring_without_solution_tries_third_directly():
    flow=paper.PaperRingFlow.__new__(paper.PaperRingFlow)
    flow.index=1
    flow.cycle=paper.RingCycle(count=6)
    notes=[]
    flow.m=S(stable=lambda **_:dict(),log=S(note=lambda *a,**k:notes.append((a,k))))
    flow.held_offset=lambda:np.zeros(3)
    flow.update=lambda *a:None
    visited=[]
    def place(offset):
        visited.append(flow.index)
        if flow.index==1:
            raise paper.CannotRoute("无可行转运")
        return "released"
    flow.place_once=place
    assert flow.deliver_battery([])=="released"
    assert visited==[1,2]
    assert flow.index==2
    assert not flow.m.paper_single_move


def test_paper_movement_before_descent_skips_ring_without_replay():
    flow=paper.PaperRingFlow.__new__(paper.PaperRingFlow)
    flow.index=1
    flow.cycle=paper.RingCycle(count=6)
    flow.m=S(log=S(note=lambda *_a,**_kw:None))
    flow.held_offset=lambda:np.zeros(3)
    flow.update=lambda *_:None
    visited=[]
    def place(_offset):
        visited.append(flow.index)
        if len(visited)==2:
            return "released"
        raise paper.MovingRim("纸面位置已变化")
    flow.place_once=place
    assert flow.deliver_battery([])=="released"
    assert visited==[1,2]


def test_six_unreachable_rings_finish_single_pass_without_origin_move():
    flow=paper.PaperRingFlow.__new__(paper.PaperRingFlow)
    flow.index=0
    flow.cycle=paper.RingCycle(count=6)
    flow.m=S(stable=lambda **_:dict(),log=S(note=lambda *a,**k:None))
    flow.held_offset=lambda:np.zeros(3)
    flow.update=lambda *a:None
    seen=[]
    def place(offset):
        seen.append(flow.index)
        raise paper.CannotRoute("无法求解")
    flow.place_once=place
    flow.wait_for_next_attempt=lambda **_:pytest.fail("不可重复访问")
    with pytest.raises(paper.CannotRoute,match="各圆环"):
        flow.deliver_battery([])
    assert seen==[0,1,2,3,4,5]


def test_target_height_is_offset_compensated_but_is_not_release_veto():
    rotation=np.array([[1.,0.,0.],[0.,0.,-1.],[0.,1.,0.]])
    held=np.array([3.,4.,2.])
    target=paper.paper_release_target([10.,20.],.5,38.,rotation,held)
    bottom=target+rotation@held-[0.,0.,38.]
    np.testing.assert_allclose(bottom,[10.,20.,1.7])
    for height in (1.2,2.1,4.855,7.304,12.):
        assert paper.paper_release_height_ok(height,.999)
    assert not paper.paper_release_height_ok(50.,.999)
    assert not paper.paper_release_height_ok(1.2,.90)


def test_small_tracking_jitter_is_not_sheet_motion():
    layout=np.array([[0.,0.],[0.,90.],[140.,0.],[140.,90.]])
    ring=dict(center=layout[0],layout_xy=layout)
    minor=np.array([-.76,-3.53])
    large=np.array([-84.,-12.])
    assert paper.same_release_sheet(ring,dict(center=minor,layout_xy=layout+minor))
    assert not paper.same_release_sheet(ring,dict(center=large,layout_xy=layout+large))


@pytest.mark.parametrize("offset_mm,tracker_drift,missing_low_frame",
                         [(1.,False,False),(13.,False,False),(13.,True,False),(13.,False,True)])
def test_release_opens_once_without_low_camera_admission(monkeypatch, offset_mm, tracker_drift, missing_low_frame):
    ring=dict(center=np.array([0.,0.]),radius=5.,z=0.,layout_xy=np.zeros((4,2)))
    frame=S(seq=5,age=0.)
    start=np.array([0.,0.,150.,0.,0.,0.,0.])
    settled=np.array([offset_mm,0.,45.3,0.,0.,0.,0.])
    candidate=S(carry=lambda u:start,loaded_gap=14.5,env={},box=ring,grip=np.array([0,0,38.]),
                orientation=np.eye(3),pose=lambda q:(q[:3],np.eye(3)))
    def state(q):
        return dict(joints=[dict(q_rad=x,q_cmd_deg=float(y)) for x,y in zip(np.radians(q),q)],gripper=dict(opening=.15))
    events=[]
    flow=paper.PaperRingFlow.__new__(paper.PaperRingFlow)
    flow.index=0
    flow.task=candidate
    flow.pickup_height=38.
    flow.pickup_plane=0.
    flow.cycle=paper.RingCycle()
    flow.cycle.bias=np.zeros(2)
    flow.cycle.ring_bias.clear()
    flow.update=lambda *a:None
    flow.transition=lambda *a:None
    flow.observations=lambda **kw:(frame,ring,None)
    flow.target_from_frame=lambda _:ring
    if tracker_drift:
        later=S(seq=6,age=0.)
        drift=dict(ring,center=ring["center"]+[7.,0.],layout_xy=ring["layout_xy"]+[7.,0.])
        flow.paper=S(metric_offsets=np.zeros((4,2)),history=[])
        flow.observations=lambda **kw:(later,drift,None) if kw.get("timeout")==1.25 else (frame,ring,None)
        flow.target_from_frame=lambda _:drift
        flow.unchanged_release_view=lambda frame,reference:reference is ring
    flow.prepared_carry=lambda *_:iter(())
    flow.transfer_observer=lambda *_:(None,lambda:None)
    flow.cloud=lambda *_:None
    flow.wrist_ring_center=lambda *_a,**_k:None
    flow.checked=lambda _current,q,*_a,**_k:(lambda _u:q)
    flow.plan_local_exit=lambda *_a:None
    flow.check_empty=lambda *_a:None
    def move(phase,path,title,**kwargs):
        events.append(title)
        return state(settled if "下放" in title else start)
    flow.move=move
    def jaw(goal,force,**kw):
        kw["vision"](state(settled))
        events.append(("open",goal))
        return state(settled)
    def low_frame():
        if missing_low_frame:
            return None
        return frame
    flow.m=S(stable=lambda **kw:state(start), cam=S(pair_now=low_frame),
             preview=lambda *_a,**_k:None,log=S(note=lambda *_a,**_k:None),
             poll=lambda:None,arm=object(),feed=2.0,jaw=jaw)
    monkeypatch.setattr(paper,"battery_transfer_candidates",lambda *_a,**_k:iter([candidate]))
    monkeypatch.setattr(paper,"verify_segment",lambda *_a,**_k:None)
    monkeypatch.setattr(paper,"load_evidence",lambda *_a,**_k:None)
    monkeypatch.setattr(paper,"hold_measured",lambda *_a:None)
    monkeypatch.setattr(paper,"tool",lambda _q:np.eye(4))
    monkeypatch.setattr(paper,"_ik",lambda xyz,*_a:np.r_[xyz,np.zeros(4)])
    flow.place_once(np.zeros(3))
    assert events==["移到圆环 1","一次下放至近纸位",("open",paper.PAPER_JAW_OPENING)]
    assert flow.released_ring


def test_six_ring_screenshots_in_clockwise_order():
    from pathlib import Path
    import cv2 as cv
    from paper_ring_flow import PaperRings

    fixtures=Path(__file__).resolve().parents[2]/"性能核验"/"六环回放"
    tracked=PaperRings(expected_count=6)
    for p in sorted(fixtures.glob("*.png")):
        image=cv.imread(str(p))
        rings=PaperRings(expected_count=6).read(image)
        assert len(rings)==6
        measured=tracked.read(image)
        assert len(measured)==6
        biggest=max(rings,key=lambda x:x["radius"])
        registered_biggest=max(measured,key=lambda x:x["radius"])
        assert np.linalg.norm(biggest["center"]-registered_biggest["center"])<8.
        pixels=np.array([tracked.cal.project_legacy_world_m(np.r_[r["center"]/1000.,0.]) for r in rings])
        angles=np.arctan2(*(pixels-pixels.mean(axis=0)).T[::-1])
        assert np.all((np.diff(np.r_[angles,angles[0]])%(2*np.pi))>0.)
        assert np.sum(np.diff(np.r_[angles,angles[0]])%(2*np.pi))==pytest.approx(2*np.pi)
    assert len(list(fixtures.glob("*.png")))==4


def test_six_ring_cycle_wraps_only_after_six():
    cycle=paper.RingCycle(count=6)
    for index in range(6):
        assert cycle.ring==index
        assert cycle.advance(index)==(index==5)
    assert cycle.ring==0


@pytest.mark.parametrize("error",[paper.SettledMiss,paper.MovingRim,paper.VisionLoss])
def test_interrupted_low_motion_lifts_before_next_ring(error):
    flow=paper.PaperRingFlow.__new__(paper.PaperRingFlow)
    flow.index=0
    flow.cycle=paper.RingCycle(count=6)
    flow.m=S(log=S(note=lambda *_a,**_kw:None))
    flow.held_offset=lambda:np.zeros(3)
    flow.update=lambda *args:None
    events=[]

    def place(_offset):
        events.append(("place",flow.index))
        if flow.index==0:
            flow.placement_committed=True
            raise error("夹持下降已发送")
        return "released"

    def recover(exc):
        events.append(("raise",flow.index))
        flow.placement_committed=False

    flow.place_once=place
    flow.recover_unreleased_placement=recover
    assert flow.deliver_battery([])=="released"
    assert events==[("place",0),("raise",0),("place",1)]


def test_visible_ink_checks_stationary_sheet_without_relying_on_occluded_target():
    layout=np.array([[-62.,20.],[-31.,45.],[32.,38.],[64.,-3.],[17.,-48.],[-41.,-36.]])
    radii=np.array([14.,19.,12.,21.,14.,31.])
    visible=np.array([0,3,4,5])
    points=layout[visible]+[.6,-.7]
    assert paper.visible_release_layout_unchanged(layout,radii,2,points,radii[visible])
    assert not paper.visible_release_layout_unchanged(layout,radii,2,points+[14.,-3.],radii[visible])
    assert not paper.visible_release_layout_unchanged(layout,radii,2,points[:2],radii[visible][:2])


def test_confirmed_relocations_keep_following_same_ring_above_paper():
    flow=paper.PaperRingFlow.__new__(paper.PaperRingFlow)
    flow.index=2
    flow.placement_committed=False
    flow.m=S(log=S(note=lambda *_a,**_kw:None))
    flow.update=lambda *_:None
    visits=[]

    def place(_offset):
        visits.append(flow.index)
        if len(visits)<=3:
            flow.relocated_ring=(flow.index,len(visits),paper.monotonic(),
                                 dict(center=np.array([len(visits),0.])))
            raise paper.MovingRim("纸面继续移动")
        flow.placement_committed=True
        return "released"

    flow.place_once=place
    assert flow.follow_paper_to_release(np.zeros(3))=="released"
    assert visits==[2,2,2,2]
