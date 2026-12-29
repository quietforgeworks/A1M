from types import SimpleNamespace as S

import numpy as np
import pytest

from r1_control.auto_pick_native import legacy
from r1_control.protection import BATTERY_CLOSE_OPENING, BATTERY_HOLD_FORCE
legacy()
import hardware
import motion
import perception
import workflow
from placement_evidence import battery_still_at_source


@pytest.mark.parametrize("moving",[False,True])
@pytest.mark.parametrize("joint",range(7))
def test_feedback_ceiling_is_identical_for_seven_axes(monkeypatch,moving,joint):
    monkeypatch.setattr(hardware,"temperatures",lambda a:None)
    monkeypatch.setattr(hardware,"margins",lambda q:None)
    joints=[dict(name=f"J{i+1}",mode=1,error_code=0,voltage_v=48,
                 q_rad=0.,q_cmd_deg=0.,dq_rad_s=0.,tau_nm=0.) for i in range(7)]
    state=dict(connected=True,mode="cartesian",motion_active=moving,fault="",stale_channels=[],
               stream_blocked=False,gravity_comp=True,gravity_scale=1,base_yaw_deg=90,
               speed_scale=1.,joints=joints,driver_tracking_active=True,
               gripper=dict(detected=True,fault=None,error_code=0,opening=.5,tau_nm=0.),
               safety=dict(near_limits=False,near_singularity=False))
    for velocity in (.1,.248,1.5):
        joints[joint]["dq_rad_s"]=velocity
        assert hardware.healthy(state,modes=("cartesian",),moving=moving,native_cartesian=True) is state
    joints[joint]["dq_rad_s"]=-1.501
    with pytest.raises(hardware.FeedbackError,match=f"J{joint+1}.*1.500 rad/s"):
        hardware.healthy(state,modes=("cartesian",),moving=moving,native_cartesian=True)


def test_close_uses_new_force_only_at_the_final_clamp(monkeypatch):
    now=[0.]
    writes=[]
    monkeypatch.setattr(motion,"clock",lambda:now[0])
    def read(**kw):
        goal,force=writes[-1] if writes else (.48,.25)
        g=dict(opening=.154 if goal==BATTERY_CLOSE_OPENING else goal,
               goal_opening=goal,force_scale=round(force,2),active=True,mode=1,fault=None,
               tau_nm=-.30 if goal==BATTERY_CLOSE_OPENING else 0.,error_code=0,
               stamp_ns=round(now[0]*1e9),grasping=False,torque_limited=False)
        return dict(gripper=g,joints=[dict(q_rad=0,q_cmd_deg=0)]*7)
    m=S(kind="battery",stable=lambda *a,**kw:read(),gate=lambda *a:None,poll=lambda:None,state=read,
        ctrl=S(grip=lambda x,f:writes.append((x,f))),stop=S(wait=lambda dt:now.__setitem__(0,now[0]+dt)),
        log=S(note=lambda *a,**kw:None,snap=lambda *a:None))
    result=motion.Motion.jaw(m,BATTERY_CLOSE_OPENING,BATTERY_HOLD_FORCE,purpose="close")
    assert [f for _,f in writes]==[.25,.25,.25,.375]
    workflow.load_evidence("battery",result["gripper"],first=True)
    with pytest.raises(hardware.FeedbackError):
        workflow.load_evidence("battery",dict(result["gripper"],opening=.142),first=True)


def test_source_detection_only_blocks_when_original_battery_is_visible(monkeypatch):
    part={"rect":[330,300,7,15]}
    frame=np.zeros((480,640,3),np.uint8)
    mask=np.zeros(frame.shape[:2],np.uint8)
    monkeypatch.setattr(perception,"small",lambda frame:part)
    assert battery_still_at_source(frame,part,mask) is True
    mask[299,331]=1
    assert battery_still_at_source(frame,part,mask) is None
    mask[:]=0
    monkeypatch.setattr(perception,"small",lambda frame:None)
    assert battery_still_at_source(frame,part,mask) is False
