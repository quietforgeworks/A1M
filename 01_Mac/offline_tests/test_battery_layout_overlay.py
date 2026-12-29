import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from r1_control.battery_layout_overlay import candidate_centers, draw_layout

ROOT=Path(__file__).resolve().parents[2]


def sampled(ref,battery,box,yaw):
    return dict(reference=ref,battery_xy=battery,box_xy=box,box_yaw_deg=yaw)


def test_placement_matches_one_fixed_counterpart_and_yaw():
    rows=[
        sampled("real",[-130,-330],[30,-290],5),
        sampled("real",[-150,-330],[30,-290],5),
        sampled("real",[-110,-300],[30,-290],20),
        sampled("wrong-anchor",[99,99],[30,-290],5),
    ]
    fixed={"center":[29,-291],"angle":4}
    assert candidate_centers(rows,fixed,placement="battery",allowed_refs={"real"})==[(-150,-330),(-130,-330)]
    assert candidate_centers(rows,dict(fixed,angle=19),placement="battery",allowed_refs={"real"})==[(-110,-300)]
    assert candidate_centers(rows,dict(fixed,angle=184),placement="battery",allowed_refs={"real"})==[(-150,-330),(-130,-330)]
    assert not candidate_centers(rows,dict(fixed,center=[50,-290]),placement="battery",allowed_refs={"real"})


def test_actual_map_draws_both_guides_and_hides_other_park():
    data=json.loads((ROOT/"电池摆放核验"/"摆放验证.json").read_text())
    ref=data["references"][0]
    row=next(s for s in data["samples"] if s["status"]=="verified" and s["reference"]==ref["id"]
             and s["battery_delta"]==[0,0] and s["box_delta"]==[0,0] and s["box_yaw_delta"]==0.)
    scene=SimpleNamespace(battery={"center":row["battery_xy"]},
                          box={"center":row["box_xy"],"angle":row["box_yaw_deg"]})
    render=np.zeros((480,640,3),np.uint8)
    label=draw_layout(render,scene,np.asarray(ref["park"]))
    assert "电池中心" in label and "桶中心" in label
    assert np.any(render[...,0]>210) and np.any(render[...,2]>210)
    hidden=np.zeros_like(render)
    assert "起姿" in draw_layout(hidden,scene,np.asarray(ref["park"])+15)
    assert not np.any(hidden)


def test_shared_kinematics_sources_match_r551():
    baseline=ROOT.parent/"R5.51"/"01_Mac"/"src"/"r1_control"
    source=ROOT/"01_Mac"/"src"/"r1_control"
    assert (source/"kinematics.py").read_bytes()==(baseline/"kinematics.py").read_bytes()
