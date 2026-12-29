import json
from pathlib import Path
from types import SimpleNamespace as S

import numpy as np
import pytest

from r1_control.battery_cycle import BatteryPlacement
from r1_control.auto_pick_native import legacy
from r1_control.config import load_config
from r1_control.kinematics import ArmKinematics

legacy()
import workflow
from r1_control import desktop_bridge
from r1_control.legacy_cart_motion import CartesianMotion

ROOT=Path(__file__).resolve().parents[2]
BOX=dict(center=np.array([80.,-290.]),angle=0.,half=[60.,60.],z=76.)
OBJ=dict(center=np.array([-120.,-290.]),angle=0.,z=50.5,size=[14.5,14.5])


def frame(n,epoch=1):
    return S(generation=epoch,seq=n,ns=n*250_000_000)


def test_upright_candidate_must_be_stable_outside_bin_for_two_seconds():
    gate=BatteryPlacement()
    inside=dict(OBJ,center=BOX["center"])
    assert gate.observe(frame(0),inside,BOX)==0.
    for n in range(1,9):
        assert gate.observe(frame(n),OBJ,BOX)<2.
    assert gate.observe(frame(9),OBJ,BOX)==2.
    assert gate.observe(frame(9),OBJ,BOX)==0.
    moved=dict(OBJ,center=OBJ["center"]+[18.,0.])
    assert gate.observe(frame(10),moved,BOX)==0.
    assert gate.observe(frame(11),None,BOX)==0.
    assert gate.observe(frame(12),moved,BOX)==0.
    assert gate.observe(frame(17),moved,BOX)==0.
    assert gate.observe(frame(18,2),moved,BOX)==0.


def test_missed_pick_does_not_keep_regrasping_the_same_stationary_article():
    gate=BatteryPlacement(OBJ["center"])
    assert all(gate.observe(frame(n),OBJ,BOX)==0. for n in range(18))
    moved=dict(OBJ,center=OBJ["center"]+[18.,0.])
    assert [gate.observe(frame(n),moved,BOX) for n in range(18,27)][-1]==2.


def test_desktop_keeps_cycling_until_stop(monkeypatch):
    calls=[]
    class Flow:
        def __init__(self,motion,report,park):
            self.park=park
            self.contact=False
        def wait_battery_placement(self,pending,previous_view):
            calls.append("wait")
            if calls.count("wait")==3:raise desktop_bridge.hw.StopRequest("stop")
            return S(),S(battery=OBJ)
        def prepare(self,*,placement):
            calls.append("prepare")
        def grasp(self):
            calls.append("pick")
            return True
    monkeypatch.setattr(desktop_bridge,"Flow",Flow)
    monkeypatch.setattr(desktop_bridge,"phase",lambda *a:calls.append(a[0]))
    desktop=S(task=None,park=np.zeros(7))
    driver=S(poll=lambda:None,set_task_geometry=lambda *a:None)
    desktop_bridge.Desktop.battery_cycle(desktop,driver,lambda *a:None,S(note=lambda *a,**kw:None))
    assert calls==["wait","prepare","pick","wait","prepare","pick","wait","ready"]


def test_reported_wrist_handoff_correction_starts_at_measured_pose(monkeypatch):
    record=json.loads((ROOT/"电池摆放核验/R5.47腕部交接回放.json").read_text())
    measured=np.array(record["actual_deg"])
    command=np.array(record["command_deg"])
    state=dict(gripper={"opening":.8},joints=[
        dict(q_rad=x,q_cmd_deg=y) for x,y in zip(np.radians(measured),command,strict=True)])
    planned=command+[0.,0.,0.,0.,0.,0.,1.]
    candidate=S(hover=planned,env={},kind="battery")
    task=S(kind="battery",obj=OBJ,offset=np.zeros(2),hover=command,park=command,box=BOX,opened=.8)
    def stable(**kwargs):
        assert "expect" not in kwargs
        return state
    driver=S(stable=stable,poll=lambda:None)
    flow=workflow.JobFlow(driver,lambda *a:None)
    flow.task=task
    flow.scene=S()
    flow.cloud=lambda *a:None
    monkeypatch.setattr(workflow,"plan_battery",lambda *a,**k:candidate)
    monkeypatch.setattr(workflow,"verify_segment",lambda *a,**k:None)
    steps=[]
    flow.move=lambda label,path,*a,**kw:steps.append((label,path(0.),path(1.)))
    flow._correct_hover(OBJ["center"]+[2.,2.],(state,None,None,{}),4.)
    assert steps[0][0]=="wrist_refine"
    np.testing.assert_allclose(steps[0][1],measured)
    np.testing.assert_allclose(steps[0][2],planned)


def test_battery_park_allows_approximate_arrival():
    cfg=load_config(ROOT/"01_Mac/config/profile.yaml").get_arm("arm3")
    driver=CartesianMotion.__new__(CartesianMotion)
    driver.kin=ArmKinematics.from_config(cfg)
    driver.kind="battery"
    assert driver._view_tolerance(phase="return").accepts(32.,10.)
    assert not driver._view_tolerance(phase="lower").accepts(32.,10.)
