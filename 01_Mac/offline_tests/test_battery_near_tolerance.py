"""Teaching replay for near-cap sizing, independent from motion control."""
import json
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from r1_control.auto_pick_native import legacy

FIXTURES=Path(__file__).resolve().parents[2]/"示教"/"电池近距复核"


@pytest.mark.parametrize("diameter",[63.,68.,72.,82.])
def test_capture_wrist_gate_follows_measured_jaw_edges(diameter):
    legacy()
    from wrist import fits_aperture
    sample=dict(uv=(306.,56.),edges=(227.,390.),width=diameter,rows_px=(10.,126.))
    assert fits_aperture(sample)
    assert not fits_aperture(dict(sample,uv=(380.,56.)))
    assert not fits_aperture(dict(sample,uv=(306.,128.)))
    assert fits_aperture(dict(sample,uv=(306.,128.),rows_px=(18.,140.)))


def test_teaching_near_frames_now_authorize_continuing_to_grasp_checks():
    legacy()
    from wrist import cap_observation,grip,tool
    from workflow import JobFlow,verify_position
    frame_ids=(38,39,41)
    rec=[json.loads(line) for line in (FIXTURES/"状态与动作.jsonl").read_text().splitlines()]
    timeline={e["frame"]:e for e in (json.loads(line) for line in
              (FIXTURES/"帧时间.jsonl").read_text().splitlines())}
    hbs=[r for r in rec if r.get("feedback",{}).get("q")]
    observations=[]
    for num in frame_ids:
        frame=cv2.imread(str(FIXTURES/f"retry1_{num}.png"))
        assert frame is not None
        evidence=cap_observation(frame)
        assert 63.<evidence["dia"]<=72.
        assert evidence["stage"]=="aligned_open"
        hb=min(hbs,key=lambda row:abs(row["monotonic_ns"]-timeline[num]["wrist"]))
        measured=np.asarray(hb["feedback"]["q"])
        # Initial plan's recorded grip from wrist_descent in the local cycle.
        task=SimpleNamespace(kind="battery",grip=np.array([-77.1935677,-298.7621448,47.]),
                             pose=lambda q:(grip(q),tool(q)[:3,:3]))
        state={"joints":[{"q_rad":r} for r in np.radians(measured)]}
        verify_position(task,state)
        observations.append((state,None,None,evidence))

    log=SimpleNamespace(note=lambda *_args,**_kwargs:None)
    flow=JobFlow(SimpleNamespace(log=log,wrist_only=True),lambda *_:None)
    flow.stable_photos=lambda *_,**__:observations
    assert flow.near_review(allow_offset=False) is None
    assert flow.near_review(allow_offset=True) is None


def test_battery_hover_allows_recorded_8_96mm_and_3_28deg(tmp_path,monkeypatch):
    from r1_control import arrival, protection
    from r1_control.legacy_cart_motion import CartesianMotion
    legacy()
    from workflow import JobFlow
    old=tmp_path/"protection55.json"
    old.write_text('{"hover_mm": 6, "j2": 5}')
    monkeypatch.setattr(protection,"file",tmp_path/"protection541.json")
    revised=protection.read_values(protection.file)
    assert revised["hover_mm"]==10.
    assert revised["j2"]==5.
    monkeypatch.setitem(protection.limits,"hover_mm",revised["hover_mm"])
    motion=CartesianMotion.__new__(CartesianMotion)
    motion.kind="battery"
    hover=np.ones(7)
    task=SimpleNamespace(kind="battery",hover=hover,obj={"center":np.zeros(2)},offset=np.zeros(2))
    motion.task_geometry=task
    monkeypatch.setattr(arrival,"load",lambda:arrival.Tolerance(20,3))
    assert motion._view_tolerance(phase="approach").accepts(16.04,3.63)
    assert motion._view_tolerance(reference=hover).accepts(14.94,3.28)
    assert not motion._view_tolerance(reference=np.zeros(7),phase="lower").accepts(14.94,3.28)

    observed=np.array([-5.6042742,6.9952217])
    motion.log=SimpleNamespace(note=lambda *_args,**_kwargs:None)
    motion.wrist_only=True
    flow=JobFlow(motion,lambda *_:None)
    flow.task=task
    flow.stable_photos=lambda *_args,**_kwargs:[(None,None,None,{"world":observed})]*3
    routes=[]
    flow._wrist_route=lambda v:routes.append(v)
    flow.correct_hover=lambda *_: pytest.fail("This frame should descend on the checked route.")
    flow.check_hover()
    assert len(routes)==1
    assert np.linalg.norm(flow.hover_world)==pytest.approx(8.9633,abs=.001)


def test_battery_does_not_infer_empty_from_torque_classification(monkeypatch):
    legacy()
    import workflow
    from wrist import open_measurement
    flow=workflow.JobFlow(SimpleNamespace(),lambda *_:None)
    flow.task=SimpleNamespace(kind="battery")
    monkeypatch.setattr(workflow,"empty_evidence",lambda *_:pytest.fail("battery empty classification"))
    assert flow.empty_check(.68) is None
    flow.check_empty({"grasping":True,"torque_limited":True},.68)
    arm=SimpleNamespace()
    import wrist
    monkeypatch.setattr(wrist,"unproject",lambda _q,uv:(np.r_[uv,1.],100.))
    state=dict(joints=[{"q_rad":0.}]*7,gripper=dict(active=True,mode=1,fault=None,
                                                error_code=0,grasping=True,torque_limited=True))
    assert open_measurement(dict(stage="aligned_open",uv=[306.,72.]),state,.68)["stage"]=="aligned_open"

def test_reported_low_row_and_off_center_cap_is_inside_the_fingers():
    legacy()
    from wrist import cap_observation
    image=FIXTURES.parent/"电池张爪撤回截图.png"
    frame=cv2.imread(str(image))
    assert frame is not None
    result=cap_observation(frame)
    assert result["uv"][1]<59.
    assert result["dia"]>72.
    assert result["dx"]<0.
    assert result["stage"]=="aligned_open"
