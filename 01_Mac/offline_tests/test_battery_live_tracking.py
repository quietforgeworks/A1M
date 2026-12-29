from pathlib import Path
from types import SimpleNamespace as S
import json

import numpy as np
import pytest

from r1_control.auto_pick_native import legacy
from r1_control.live_bin import StableRim,same_rim

legacy()
import perception
import workflow
from geometry import battery_drop_ready, battery_transfer_candidates, fixed_env


def box_at(x,y=-250.):
    corners=np.array([[-30.,-30.],[30.,-30.],[30.,30.],[-30.,30.]])
    return dict(center=np.array([x,y]),angle=0.,half=np.array([60.,55.]),z=76.,
                marker_px=corners+[x+300.,y+500.])


def test_stable_rim_tracks_changed_pose_and_accepts_rotated_corner_order():
    before=box_at(30.)
    moved=box_at(110.)
    assert not same_rim(before,moved)
    assert same_rim(moved,dict(moved,marker_px=np.roll(moved["marker_px"][::-1],2,axis=0)))
    tracker=StableRim()
    frames=[S(generation=1,seq=i,ns=i*55_000_000) for i in range(6)]
    assert tracker.add(frames[0],before) is None
    assert tracker.add(frames[1],moved) is None
    assert tracker.add(frames[2],moved) is None
    assert tracker.add(frames[2],moved) is None
    assert tracker.add(frames[3],moved) is moved


def test_held_battery_retargets_twice_and_releases_once(monkeypatch):
    a,b,c=box_at(25.),box_at(90.),box_at(175.)
    t=S(kind="battery",box=a,retreat=lambda u:np.zeros(7),retargeted=False,
        carry=lambda u:np.zeros(7),park=np.zeros(7))
    claw=dict(active=True,mode=1,fault=None,error_code=0,opening=.15,goal_opening=.1415,
              force_scale=.38,tau_nm=-.25,torque_limited=False,grasping=True)
    state=dict(joints=[dict(q_rad=0.,q_cmd_deg=0.)]*7,gripper=claw)
    motion=S(preview=lambda *a:None,poll=lambda:None,log=S(note=lambda *a,**kw:None))
    flow=workflow.JobFlow(motion,lambda *a:None)
    flow.task=t
    flow.position="raised"
    flow.cloud=lambda *a:None
    frames=iter([(state,S(age=0.,image=None),rim) for rim in [b,b,c,c]])
    flow.current_drop_rim=lambda *a:next(frames)
    proof=iter([c,c])
    flow.fresh=lambda:S(age=0.,image=None)
    import r1_control.live_bin as lb
    monkeypatch.setattr(lb,"current_rim",lambda *a,**kw:next(proof))
    monkeypatch.setattr(workflow,"verify_position",lambda *a,**kw:None)
    monkeypatch.setattr("geometry.battery_drop_ready",lambda *a:True)
    actions=[]
    def transfer(s,f,box,moved):
        assert moved
        actions.append(("transfer",box["center"][0]))
        flow.task.box=box
        flow.task.retargeted=True
        flow.position="over_bin"
    def jaw(opening,force,*,purpose,expect,vision):
        vision(state)
        actions.append((purpose,opening))
        return state
    flow.transfer_battery_to=transfer
    motion.jaw=jaw
    flow.deliver_battery(())
    assert actions==[("transfer",90.),("transfer",175.),("release",.48)]


@pytest.mark.parametrize("changed",["battery","box"])
def test_pick_scene_change_is_discovered_before_closing(monkeypatch,changed):
    box=box_at(100.)
    obj=dict(center=np.array([-80.,-300.]),rect=[300,300,8,15])
    flow=workflow.JobFlow(S(preview=lambda:None),lambda *a:None)
    flow.task=S(kind="battery")
    flow.scene=S(box=box,battery=obj)
    seen=S(box=box_at(135.) if changed=="box" else box,
           battery=dict(obj,center=np.array([-120.,-300.])) if changed=="battery" else obj)
    monkeypatch.setattr(perception,"inspect_color",lambda *a,**kw:seen)
    monkeypatch.setattr(workflow,"projected",lambda *a,**kw:np.zeros((480,640)))
    with pytest.raises(workflow.SceneChanged,match="位置更新"):
        flow.check_live_pick(S(age=0.,image=None),S())


def test_retargeted_route_starts_from_actual_raised_pose():
    from geometry import _battery_candidate, SEED, verify_segment
    from r1_control.cartesian_pacing import CannotRoute
    root=Path(__file__).resolve().parents[2]
    record=json.loads((root/"电池摆放核验/R5.41实测参考.json").read_text())[0]
    obj=dict(record["battery"],center=np.array(record["battery"]["center"]))
    box=dict(record["box"],center=np.array(record["box"]["center"]))
    scene=S(box=box,roll=None)
    angles=record["angle"]
    t=_battery_candidate(scene,obj,box,np.asarray(record["park"]),np.asarray(record["observed_cap"]),
                         SEED,angles["yaw"],angles["tilt"],angles["exit_yaw"])
    start=t.lift(1.)
    shifted=dict(box,center=box["center"]+[22.,-10.])
    found=[]
    for candidate in battery_transfer_candidates(t,shifted,start):
        try:
            verify_segment(candidate.carry,candidate.loaded_gap,candidate.env,"搬运",
                           task=candidate,loaded=True,allow_target=True)
        except (RuntimeError,CannotRoute):
            continue
        found.append(candidate)
    assert found
    assert all(np.max(np.abs(t.carry(0.)-start))<1e-6 and battery_drop_ready(t,t.carry(1.)) for t in found)


def test_transfer_watch_tracks_rim_when_it_leaves_previous_search_region(monkeypatch):
    from r1_control import live_bin
    old,new=box_at(10.),box_at(125.)
    frames=iter(S(age=0.,image=None,generation=1,seq=i,ns=i*160_000_000) for i in range(3))
    timestamps=iter([0.,.01,.01,.17,.17,.33,.33])
    def detect(image,prior=None,**kwargs):
        if prior is old:raise ValueError("outside the last search region")
        return new
    monkeypatch.setattr(workflow,"clock",lambda:next(timestamps))
    monkeypatch.setattr(live_bin,"current_rim",detect)
    flow=workflow.JobFlow(S(cam=S(pair_now=lambda:next(frames))),lambda *a:None)
    watch=flow.transfer_rim_watch(old)
    watch()
    watch()
    with pytest.raises(live_bin.MovingRim):
        watch()
