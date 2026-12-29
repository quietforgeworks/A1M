from pathlib import Path
from types import SimpleNamespace
import json
import pytest

import numpy as np
from r1_control import arrival
from r1_control.auto_pick_native import legacy
from r1_control.cartesian_pacing import arrived, pose_match
from r1_control.config import load_config
from r1_control.kinematics import ArmKinematics

legacy()
from geometry import OBS, battery_drop_clearance, battery_drop_ready, fixed_env
from model import fk

ROOT=Path(__file__).resolve().parents[2]


def replay():
    capture=json.loads((ROOT/"电池摆放核验/R5.42入桶回放.json").read_text())
    pose=lambda q:fk(np.radians(q)+OBS,130.6)
    task=SimpleNamespace(box=capture["box"],obj=capture["battery"],grip=np.array(capture["grip"]),
                         orientation=pose(capture["hold_deg"])[1],radius=12.,pose=pose,kind="battery")
    return capture,task


def test_recorded_stopped_pose_can_deposit_without_centering():
    capture,task=replay()
    cfg=load_config(ROOT/"01_Mac/config/profile.yaml").get_arm("arm3")
    kin=ArmKinematics.from_config(cfg)
    sample=0
    def read():
        nonlocal sample
        sample+=1
        joints=[dict(q_rad=x,q_cmd_deg=c,dq_rad_s=0.,stamp_ns=sample) for x,c in
                zip(np.radians(capture["measured_deg"]),capture["command_deg"],strict=True)]
        return dict(mode="cartesian",fault="",stale_channels=[],joints=joints)
    goal=capture["placement_deg"]
    tolerance=arrival.Tolerance(20.,3.)
    assert not pose_match(kin,capture["measured_deg"],goal,tolerance,check_branch=False)
    inside,above=battery_drop_clearance(task,capture["measured_deg"])
    assert min(inside,above)>0.
    print(f"实测回放桶沿余量 {inside:.2f} mm，电池下沿余量 {above:.2f} mm")
    assert arrived(kin,read,goal,since=[0]*7,tolerance=tolerance,region=lambda q:battery_drop_ready(task,q))


def test_region_edges_and_clearance():
    _,task=replay()
    task.orientation=np.eye(3)
    task.pose=lambda q:(np.asarray(q),np.eye(3))
    x,y=task.box["center"]
    assert battery_drop_ready(task,[x+17,y+11,230.])
    assert battery_drop_ready(task,[x+12,y-7,164.])
    assert not battery_drop_ready(task,[x+100,y,180.])
    assert not battery_drop_ready(task,[x,y,120.])

@pytest.mark.parametrize(("obstacle","name"), [
    ("desk","桌面"),("left","左臂"),("bin","桶沿"),("other","另一目标"),
    ("source","抓取目标"),("deposited","已放物体"),
])
def test_battery_environment_blocks_contact_without_clearance_margin(monkeypatch,obstacle,name):
    import geometry
    _,task=replay()
    q=np.zeros(7)
    path=lambda _:q
    monkeypatch.setattr(geometry,"sweep",lambda *args,**kwargs:{obstacle:(0.4,0,0)})
    assert geometry.verify_segment(path,40.,{},"准备位",task=task,minimum=65)[obstacle]==.4
    monkeypatch.setattr(geometry,"sweep",lambda *args,**kwargs:{obstacle:(-.01,0,0)})
    with pytest.raises(RuntimeError,match=f"模型预测接触{name}"):
        geometry.verify_segment(path,40.,{},"准备位",task=task,minimum=65)
