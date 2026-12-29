from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace as S

import numpy as np
import pytest
from r1_control.auto_pick_native import legacy
from r1_control.config import load_config

legacy()
import workflow
from geometry import segment
from r1_control.cartesian_pacing import CannotRoute


@dataclass
class Task:
    kind: str
    obj: dict
    box: dict
    other: object
    park: np.ndarray
    env: dict
    opened: float
    offset: np.ndarray
    approach: object
    descend: object

    @property
    def hover(self):
        return self.approach(1.)

    @property
    def hold(self):
        return self.descend(1.)


@pytest.mark.parametrize("blocked",[False,True])
@pytest.mark.parametrize("position",["at_pick","hover"])
def test_battery_abort_uses_wrist_location_and_returns_once(monkeypatch,blocked,position):
    q=np.zeros(7)
    box=dict(marker_px=[],center=np.array([100.,-250.]),half=[60.,60.],angle=0.)
    task=Task("battery",dict(center=np.array([25.,29.])),box,None,q,{},.68,np.array([0.,25.]),
              segment(q,q+5),segment(q+5,q+10))
    state=dict(joints=[dict(q_rad=np.radians(10.),q_cmd_deg=10.)]*7,gripper=dict(opening=.68))
    calls=[]
    def preview(t,origin,cloud,stage):
        assert stage=="withdraw"
        np.testing.assert_allclose(t.obj["center"],[24.,54.])
        np.testing.assert_allclose(origin,q+10)
        calls.append("preview")
        if blocked:raise CannotRoute("实际通道被挡")
    motion=S(state=lambda **kw:state,stable=lambda **kw:state,preview=preview,poll=lambda:None,
             log=S(note=lambda *a,**kw:None),wrist_only=True)
    f=workflow.JobFlow(motion,lambda *args:None,park=q)
    f.task=task;f.position=position;f.last_motion="lower";f.near_contact_world=np.array([24.,54.])
    f.fresh=lambda:S(image=None);f.cloud=lambda *args:None
    f.move=lambda name,route,*args:calls.append(name)
    monkeypatch.setattr(workflow,"box_detect",lambda *a,**kw:box)
    monkeypatch.setattr("geometry.fixed_env",lambda *a:{})
    monkeypatch.setattr("geometry._ik",lambda *a:q+4)
    monkeypatch.setattr(workflow,"grip",lambda *a:np.zeros(3))
    monkeypatch.setattr(workflow,"tool",lambda *a:np.eye(4))
    if blocked:
        with pytest.raises(CannotRoute,match="实际通道被挡"):
            f.escape(ValueError("提起预检失败"))
        assert set(calls)=={"preview"}
        assert f.position==position
    else:
        with pytest.raises(workflow.BatteryReturned):
            f.escape(ValueError("提起预检失败"))
        assert calls==["preview","preview","back_out","return_empty"]
        assert f.position=="park"


def test_r1_right_jaw_command_speed_is_three_times_previous_limit():
    mac=Path(__file__).resolve().parents[1]
    assert load_config(mac/"config/profile.yaml").get_arm("arm3").gripper.max_speed_rad_s==15.


def test_verified_empty_return_replans_once_before_abandoning_the_pick(monkeypatch):
    flow=workflow.JobFlow(S(poll=lambda:None,log=S(note=lambda *a,**kw:None)),lambda *a:None)
    calls=[]
    def grasp():
        calls.append("attempt")
        if len(calls)==1:
            flow.position="park"
            flow.empty_return_verified=True
            raise workflow.BatteryReturned("空爪回位")
        return "recovered"
    monkeypatch.setattr(flow,"_grasp_once",grasp)
    monkeypatch.setattr(flow,"prepare",lambda:calls.append("new plan"))
    assert flow.grasp()=="recovered"
    assert calls==["attempt","new plan","attempt"]


@pytest.mark.parametrize("tracking_stall",[False,True])
def test_lower_miss_rejects_that_orientation_and_withdraws_without_closing(monkeypatch,tracking_stall):
    from r1_control.cartesian_pacing import PickupRegionMiss,SettledMiss

    q=np.zeros(7)
    state=dict(joints=[dict(q_rad=0.,q_cmd_deg=0.)]*7,gripper=dict(opening=.8))
    m=S(wrist_only=True,stable=lambda **kwargs:state,poll=lambda:None)
    flow=workflow.JobFlow(m,lambda *a:None)
    flow.position="hover"
    flow.task=S(kind="battery",hover=q,opened=.8,env={},obj={},descend=segment(q,q),
                details={"yaw":16.515,"tilt":0.},box={"paper_ring":tracking_stall})
    flow.check_live_pick=lambda:None
    flow.check_hover=lambda:None
    flow.cloud=lambda *args:None
    monkeypatch.setattr(workflow,"verify_segment",lambda *a,**k:None)
    calls=[]
    def move(label,*a,**k):
        calls.append(label)
        if tracking_stall:
            raise SettledMiss("J6 跟随限速")
        raise PickupRegionMiss("下探停稳点未进入夹取区")
    def withdraw(reason):
        calls.append("withdraw")
        raise workflow.BatteryReturned(str(reason))
    flow.move=move
    flow.return_battery=withdraw
    with pytest.raises(workflow.BatteryReturned):
        flow._descend_from_hover(True)
    assert calls==["lower","withdraw"]
    assert flow.rejected_angles=={(16.52,0.)}
    assert not flow.close_started and not flow.contact
