from types import SimpleNamespace as S

import cv2 as cv
import numpy as np
import pytest

import paper_ring_flow as paper
import perception


def test_short_oblique_descent_reverses_without_ik(monkeypatch):
    flow=paper.PaperRingFlow.__new__(paper.PaperRingFlow)
    flow.index=0
    start=np.array([30.,98.,20.,53.,-15.,-20.,-25.])
    mid=start.copy();mid[2]+=2.;mid[5]+=5.
    current=mid.copy();current[2]+=1.;current[5]+=3.
    flow.descent_waypoints=[start,mid]
    flow.m=S(poll=lambda:None,log=S(note=lambda *_a,**_kw:None))
    monkeypatch.setattr(paper,"grip",lambda q:np.array([q[2],100.,170.-(q[5]-start[5])*12.]))
    monkeypatch.setattr(paper,"verify_segment",lambda *a,**k:None)
    monkeypatch.setattr(paper,"_ik",lambda *a,**k:pytest.fail("reverse route does not need new IK"))
    task=S(env={},box={"paper_ring":True})
    fn=flow.ascent_path(task,current,.48,loaded=False)
    np.testing.assert_allclose(fn(0.),current)
    np.testing.assert_allclose(fn(1.),start)
    assert all(paper.grip(fn(u))[2]>=paper.grip(current)[2] for u in np.linspace(0.,1.,25))
    assert np.ptp([fn(u)[2] for u in np.linspace(0.,1.,25)])>0.


def test_offaxis_correction_is_local_and_stays_clear_before_side_shift():
    np.testing.assert_allclose(paper.local_correction([0.,-22.,-7.],low=False),[0.,-11.,-7.])
    np.testing.assert_allclose(paper.local_correction([6.,8.,-4.],low=True),[6.,8.,2.])


def test_sheet_tracker_does_not_time_out_during_nonmoving_handoff(monkeypatch):
    baseline=np.array([[0.,0.],[0.,90.],[140.,0.],[140.,90.]])
    ring=dict(center=baseline[0],layout_xy=baseline)
    class Worker:
        def __init__(self,**kw):
            pass
        def submit(self,fn,image):
            return S(done=lambda:True,result=lambda:ring,cancel=lambda:None)
        def shutdown(self,**kw):
            pass
    clock=iter([0., .1, .2, 1.8, 1.91])
    monkeypatch.setattr(paper,"monotonic",lambda:next(clock))
    monkeypatch.setattr(paper,"ThreadPoolExecutor",Worker)
    seq=iter(range(8))
    flow=paper.PaperRingFlow.__new__(paper.PaperRingFlow)
    flow.index=0
    flow.paper=S(registration=lambda:{})
    flow.m=S(cam=S(pair_now=lambda:S(seq=next(seq),age=0.,image=None)),paper_drop_position_mm=3.)
    watch,close=flow.transfer_observer(ring)
    for _ in range(4):
        watch()
    close()


def test_landing_roi_reacquires_cap_when_dark_ring_touches_body(monkeypatch):
    center=np.array([-75.,-280.])
    cap=np.rint(perception.project(perception.CAM,np.r_[center,50.5])).astype(int)
    foot=np.rint(perception.project(perception.CAM,np.r_[center,0.])).astype(int)
    assert foot[1]>cap[1]+7
    image=np.full((480,640,3),205,dtype="uint8")
    x,y=cap
    cv.circle(image,tuple(foot),14,(28,28,28),1)
    cv.line(image,(x,y+3),tuple(foot),(28,29,30),4)
    cv.rectangle(image,(x-2,y-1),(x+2,y+3),(25,138,200),-1)
    monkeypatch.setattr(perception,"_score",lambda *args:100.)
    monkeypatch.setattr(perception,"_detector",lambda:S(config={"threshold":0.}))
    observation=perception.battery_near_landing(image,center)
    assert observation is not None
    assert np.linalg.norm(observation["center"]-center)<8.
    blank=np.full_like(image,205)
    cv.circle(blank,tuple(foot),14,(28,28,28),1)
    assert perception.battery_near_landing(blank,center) is None



def test_replay_wide_rotation_prefers_existing_reverse_branch(monkeypatch):
    flow=paper.PaperRingFlow.__new__(paper.PaperRingFlow)
    flow.index=3
    start=np.array([30.,98.,20.,53.,-15.,-20.,-25.])
    q=start.copy()
    q[4]+=8.;q[5]-=9.
    flow.descent_waypoints=[start]
    flow.m=S(poll=lambda:None,log=S(note=lambda *_a,**_kw:None))
    monkeypatch.setattr(paper,"grip",lambda pose:np.array([pose[4],0.,140.+(pose[5]-start[5])*10.]))
    monkeypatch.setattr(paper,"verify_segment",lambda *a,**k:None)
    monkeypatch.setattr(paper,"_ik",lambda *a,**k:pytest.fail("no new vertical solve for a reverse branch"))
    task=S(env={},box={"paper_ring":True})
    settled=flow.ascent_path(task,q,.15,loaded=True)
    np.testing.assert_allclose(settled(0.),q)
    np.testing.assert_allclose(settled(1.),start)
    assert paper.grip(settled(1.))[2]>paper.grip(settled(0.))[2]+35.


def test_loaded_ascent_can_request_actual_required_clearance(monkeypatch):
    flow=paper.PaperRingFlow.__new__(paper.PaperRingFlow)
    flow.index=0
    flow.cycle=S(count=6)
    flow.m=S(poll=lambda:None)
    monkeypatch.setattr(paper,"grip",lambda q:q[:3])
    monkeypatch.setattr(paper,"tool",lambda q:np.eye(4))
    monkeypatch.setattr(paper,"_ik",lambda xyz,*_:np.r_[xyz,np.zeros(4)])
    monkeypatch.setattr(paper,"verify_segment",lambda *a,**k:None)
    start=np.array([0.,0.,37.,0.,0.,0.,0.])
    task=S(env={},pose=lambda q:(q[:3],np.eye(3)))
    path=flow.ascent_path(task,start,.15,loaded=True,minimum_height=149.)
    assert path(1.)[2]>=149.


def test_loaded_ascent_stall_keeps_grip_and_replans_next_candidate_from_measured():
    flow=paper.PaperRingFlow.__new__(paper.PaperRingFlow)
    flow.update=lambda *_:None
    def state(z):
        return dict(joints=[dict(q_rad=np.radians(i)) for i in (0,0,z,0,0,0,0)],
                    gripper=dict(opening=.15))
    held=state(44.)
    m=flow.m=S(feed=5.,poll=lambda:None,
               wait_paper_checkpoint=lambda **_:held,log=S(note=lambda *a,**k:None))
    origins=[]
    def plan(_task,q,_opening,*,excluded,**_):
        origins.append((round(q[2]),set(excluded)))
        return S(ascent_candidate="second" if excluded else "first")
    flow.ascent_path=plan
    def dispatch(path,_title):
        if path.ascent_candidate=="first":
            raise paper.SettledMiss("跟随限速")
        return state(152.)
    task=S(pose=lambda q:(q[:3],np.eye(3)))
    recovered=flow.recover_loaded_ascent(task,state(37.),minimum_height=149.,
                                       check=lambda g:None,dispatch=dispatch)
    assert round(paper.qdeg(recovered)[2])==152
    assert origins==[(37,set()),(44,{"first"})]
    assert m.feed==5.


def test_empty_return_stall_advances_to_next_candidate_after_stop_receipt():
    from workflow import JobFlow

    flow=JobFlow.__new__(JobFlow)
    flow.task=S(box={"paper_ring":True})
    receipts=[]
    flow.m=S(poll=lambda:None,wait_paper_checkpoint=lambda:receipts.append("held"))
    flow.update=lambda *_:None
    candidates=[]
    def attempt(_reason,*,rejected):
        candidates.append(set(rejected))
        if not rejected:
            rejected.add((None,0.,0.))
            raise paper.SettledMiss("跟随限速")
        raise paper.BatteryReturned("已回原位")
    flow._return_battery_once=attempt
    with pytest.raises(paper.BatteryReturned):
        flow.return_battery("下探超时")
    assert candidates==[set(),{(None,0.,0.)}]
    assert receipts==["held"]


def test_interrupted_descent_still_at_overhead_requires_replan():
    flow=paper.PaperRingFlow.__new__(paper.PaperRingFlow)
    flow.pickup_height=38.
    flow.pickup_plane=0.
    flow.m=S()
    state=dict(joints=[dict(q_rad=0.) for _ in range(7)])
    flow.move=lambda *a,**kw:state
    task=S(pose=lambda q:(np.array([0.,0.,172.]),np.eye(3)),orientation=np.eye(3))
    with pytest.raises(paper.SettledMiss,match="尚未到近纸位"):
        flow.dispatch_descent(task,lambda u:np.zeros(7),"下放",{"z":0.},np.zeros(2),np.zeros(3))
    assert flow.placement_committed
    assert flow.m.paper_drop_position_mm is None


def test_verified_release_stays_empty_when_initial_exit_has_no_route(monkeypatch):
    flow=paper.PaperRingFlow.__new__(paper.PaperRingFlow)
    state=dict(joints=[dict(q_rad=0.) for _ in range(7)],gripper={"opening":.68})
    events=[]
    flow.m=S(arm=object(),stable=lambda **_:state,log=S(note=lambda key,**_:events.append(key)))
    monkeypatch.setattr(paper,"hold_measured",lambda _:None)
    flow.check_empty=lambda jaw,opening:events.append("empty")
    flow.transition=lambda event:events.append(event)
    def rejected(*_):
        raise paper.CannotRoute("撤离候选需重算")
    flow.plan_local_exit=rejected
    task=S(retreat=object())
    assert flow.finish_jaw_release(task) is state
    assert task.retreat is None
    assert events==["empty","paper_release_exit_deferred","release_reconciled_from_feedback"]


@pytest.mark.parametrize("height,opens",[(38.,True),(33.,True),(41.,False),(100.,False)])
def test_ambiguous_partial_close_can_only_open_at_supported_pickup(monkeypatch,height,opens):
    flow=paper.PaperRingFlow.__new__(paper.PaperRingFlow)
    flow.position="at_pick"
    flow.wrist_offsets=[]
    flow.update=lambda *a:None
    flow.transition=lambda *a,**k:None
    q=np.array([0.,0.,height,0.,0.,0.,0.])
    state=dict(joints=[dict(q_rad=x) for x in np.radians(q)],
              gripper=dict(active=True,mode=1,fault=None,error_code=0,tau_nm=.01,
                           grasping=False,torque_limited=False,opening=.2287,
                           goal_opening=.2226,dq_rad_s=0.))
    task=S(hold=np.array([0.,0.,38.,0.,0.,0.,0.]),goal=.1415,opened=paper.PAPER_JAW_OPENING,env={})
    writes=[]
    m=flow.m=S(poll=lambda:None,arm=object(),load=None,stable=lambda **_:state,
               reset_pick_evidence=lambda:None,log=S(note=lambda *a,**k:None))
    m.jaw=lambda opening,*a,**k:writes.append(opening) or state
    flow.check_empty=lambda *a:None
    def retreat(_):
        raise paper.BatteryReturned("safe return")
    flow.return_battery=retreat
    monkeypatch.setattr(paper,"hold_measured",lambda _:None)
    monkeypatch.setattr(paper,"grip",lambda pose:pose[:3])
    monkeypatch.setattr(paper,"verify_segment",lambda *a,**kw:None)
    with pytest.raises(paper.BatteryReturned if opens else paper.FeedbackError):
        flow.recover_close(task,paper.JawArmDrift("夹爪动作中手臂变化"))
    assert writes==([paper.PAPER_JAW_OPENING] if opens else [])
