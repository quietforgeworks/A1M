from pathlib import Path
from types import SimpleNamespace as S
import json

import numpy as np
import pytest
from r1_control.auto_pick_native import legacy
from r1_control.config import load_config
from r1_control.kinematics import ArmKinematics

legacy()
import motion
from geometry import fixed_env, segment
from r1_control.cartesian_pacing import CheckedPath
from r1_control.legacy_cart_motion import CartesianMotion

ROOT=Path(__file__).resolve().parents[2]


def replay():
    return json.loads((ROOT/"电池摆放核验/R5.48循环第五轮回放.json").read_text())


@pytest.mark.parametrize("phase",[
    None,"park","approach","wrist_refine","lower","test_lift",
    "lift","transfer","back_out","return_empty","return",
])
def test_recorded_cycle_handoff_no_longer_compares_with_previous_target(monkeypatch,phase):
    row=replay()["handoff"]
    feedback={"joints":[{"q_rad":np.radians(m),"q_cmd_deg":c} for m,c in
                        zip(row["actual_deg"],row["command_deg"],strict=True)]}
    driver=CartesianMotion.__new__(CartesianMotion)
    driver.kind="battery"
    def settled(*args,**kwargs):
        assert kwargs["expect"] is None
        return feedback
    monkeypatch.setattr(motion.Motion,"stable",settled)
    def old_gate(*args,**kwargs):
        pytest.fail("battery stages must not call the nominal handoff tolerance")
    driver._anchor_result=old_gate
    assert driver.stable(phase,expect=np.array(row["reference_deg"])) is feedback


def test_exact_next_approach_is_checked_from_both_live_origins():
    case=replay()
    row=case["handoff"]
    origin=np.array(row["command_deg"])
    actual=np.array(row["actual_deg"])
    goal=np.array(case["approach"])
    obj=case["obj"]
    obj["center"]=np.asarray(obj["center"])
    box=case["box"]
    box["center"]=np.asarray(box["center"])
    task=S(kind="battery",obj=obj,env=fixed_env(S(box=box,roll=None),"battery"))
    cfg=load_config(ROOT/"01_Mac/config/profile.yaml").get_arm("arm3")
    driver=CartesianMotion.__new__(CartesianMotion)
    driver.kin=ArmKinematics.from_config(cfg)
    driver.arm=S(config=cfg,mock=False)
    driver.poll=lambda:None
    path=CheckedPath(driver.kin,segment(origin,goal))
    validate=driver._path_validator("approach","approach",path,task,None,case["opening"],None)
    from r1_control.cartesian_pacing import predict_native_leg
    target,_=predict_native_leg(driver.kin,origin,goal,rate=85.,peak=.74,
                               floor_m=cfg.workspace_min_z_m,timeout=30.,poll=driver.poll)
    origins=[]
    def validate_origin(trace):
        origins.append(trace[0])
        validate(trace)
    driver._verify_live_leg(goal,target,actual,origin,85.,.74,30.,validate_origin)
    np.testing.assert_allclose(origins,[actual,origin])

def test_lowering_log_enters_wrist_check_despite_nominal_rotation_residual():
    from geometry import battery_pick_ready
    from wrist import grip,tool
    from r1_control import arrival
    from r1_control.cartesian_pacing import arrived

    record=json.loads((ROOT/"电池摆放核验/R5.50低位退出回放.json").read_text())
    measured=np.asarray(record["low"]["measured_deg"])
    command=np.asarray(record["low"]["command_deg"])
    task=S(obj=record["obj"],grip=np.asarray(record["wrist"]["grip"]),
           pose=lambda q:(grip(q),tool(q)[:3,:3]))
    cfg=load_config(ROOT/"01_Mac/config/profile.yaml").get_arm("arm3")
    kin=ArmKinematics.from_config(cfg)
    sample=0
    def state():
        nonlocal sample
        sample+=1
        joints=[dict(q_rad=r,q_cmd_deg=c,dq_rad_s=0.,stamp_ns=sample)
                for r,c in zip(np.radians(measured),command,strict=True)]
        return dict(mode="cartesian",fault="",stale_channels=[],joints=joints)
    assert record["low"]["rotation_deg"]>3.
    assert battery_pick_ready(task,measured,20.)
    assert not battery_pick_ready(task,record["plan"]["approach"],20.)
    assert arrived(kin,state,command,since=[0]*7,tolerance=arrival.Tolerance(20.,3.),
                   region=lambda q:battery_pick_ready(task,q,20.),region_name="pickup_region")
