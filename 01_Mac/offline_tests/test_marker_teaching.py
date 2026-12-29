import json
from pathlib import Path

import cv2 as cv
import numpy as np
import pytest

from r1_control.marker_live import live_profile
from r1_control.marker_vision import locate, wrist_circle_pixel


ROOT = Path(__file__).resolve().parents[2]
PROFILE = ROOT / "真机配置" / "录屏场景模板.json"


def settings():
    result = json.loads(PROFILE.read_text())
    return dict(result, _profile_dir=str(PROFILE.parent))


def frame(sec):
    image = cv.imread(str(ROOT / "示教" / f"{sec}.jpg"))
    return cv.resize(image[150:805, 37:910], (640, 480))


def test_raw_global_image_and_clean_recording_frames():
    raw = cv.imread(str(PROFILE.parent / "当前桌面.jpg"))
    for sample in (raw, frame("000.0"), frame("089.5")):
        detection = locate(sample, settings())
        centers = detection["left"]["centers_px"] + detection["right"]["centers_px"]
        np.testing.assert_allclose(centers, [[369, 304], [372, 349], [438, 309], [460, 346]], atol=4)
        assert detection["tip_px"][1] > detection["rear_px"][1]


def test_occlusion_and_unmeasured_profile_fail_closed(tmp_path):
    for sec in ("024.4", "048.8", "057.0", "065.1", "081.4"):
        with pytest.raises(ValueError):
            locate(frame(sec), settings())
    incomplete = settings()
    incomplete["grip_z_mm"] = None
    incomplete["marker_axis_z_mm"] = None
    path = tmp_path/"incomplete.json"
    path.write_text(json.dumps(incomplete))
    with pytest.raises(RuntimeError, match="尚缺"):
        live_profile(path)


def test_recorded_wrist_different_circle_sizes():
    image = cv.imread(str(ROOT / "示教" / "腕部圈040.7.png"))
    for manually_labeled in ([351, 226], [167, 151], [98, 312]):
        np.testing.assert_allclose(wrist_circle_pixel(image, manually_labeled), manually_labeled, atol=3)
    with pytest.raises(ValueError):
        wrist_circle_pixel(image, [310, 100])

def test_new_circles_are_detected_independently():
    from r1_control.marker_teaching import circle_candidates
    gray=np.full((480,640),235,np.uint8)
    polygon=np.array([[325,280],[468,283],[497,365],[330,366]])
    expected=[(347,335),(379,309),(425,336),(460,312)]
    for center,radius in zip(expected,[8,6,13,9]):
        cv.circle(gray,center,radius,70,1,cv.LINE_AA)
    found=circle_candidates(gray,polygon)
    np.testing.assert_allclose([point for point,_ in found],expected,atol=1.5)


def test_upright_trial_uses_110mm_and_four_distinct_targets():
    from r1_control.marker_task import plan
    profile=live_profile(PROFILE)
    profile.update(locate(cv.imread(str(PROFILE.parent/"当前桌面.jpg")),profile))
    steps=plan(dict(profile,dot_selection="all",fit_marker_axis=False,grip_z_mm=110))
    assert steps[1].grip_mm[2] == 110
    assert steps[3].grip_mm[2] == 210
    dotted=[phase for phase in steps if phase.evidence == "trial_dot_arrived"]
    assert len(dotted) == 4
    assert len({step.grip_mm[:2] for step in dotted}) == 4
    assert {step.grip_mm[2] for step in dotted} == {110}


def test_upright_detector_on_screenshot_and_teaching_frames():
    from r1_control.marker_vision import upright_top_pixel
    screenshot = cv.imread(str(ROOT/"示教"/"腕部笔顶_1635.png"))
    np.testing.assert_allclose(upright_top_pixel(screenshot,[334,110]),[302,73],atol=3)
    for number in (127,128,130):
        sample = cv.imread(str(ROOT/"示教"/"1635教学参考"/f"腕部帧_{number}.jpg"))
        np.testing.assert_allclose(upright_top_pixel(sample,[299,80]),[298,81],atol=3)


@pytest.mark.parametrize("count",[1,2,3,4,5,6])
def test_upright_cycle_uses_actual_circle_count(count):
    from r1_control.marker_task import plan
    scene=live_profile(PROFILE)
    scene.update(locate(cv.imread(str(PROFILE.parent/"当前桌面.jpg")),scene))
    scene["left"]["centers_px"] = [(350+i*12,304+(i%2)*20) for i in range(count)]
    scene["right"]["centers_px"] = []
    assert sum(step.evidence=="trial_dot_arrived" for step in plan(dict(scene,dot_selection="all"))) == count


@pytest.mark.parametrize("angle",range(-150,181,30))
def test_marker_axis_is_detected_independently_of_image_angle(angle):
    from r1_control.marker_vision import marker_from_global
    scene = settings()
    cap = np.asarray(scene["cap_reference_px"])
    radians = np.radians(angle)
    other = cap + np.rint(58*np.array([np.cos(radians),np.sin(radians)])).astype(int)
    image = np.full((480,640,3),223,np.uint8)
    cv.line(image,tuple(cap),tuple(other),(27,27,27),8,cv.LINE_AA)
    cv.line(image,(int(cap[0]+63),int(cap[1]-45)),(int(cap[0]+90),int(cap[1]-45)),
            (33,33,33),6,cv.LINE_AA)
    result=marker_from_global(image,scene)
    np.testing.assert_allclose(result["tip_px"],cap,atol=6)
    np.testing.assert_allclose(result["rear_px"],other,atol=6)
    assert len(result["marker_polygon_px"]) == 4


def test_nine_real_missed_detections_match_manually_labeled_rod():
    from r1_control.marker_vision import marker_from_global
    folder = ROOT/"示教"/"九张漏检回归"
    labels = json.loads((folder/"端点人工标注.json").read_text())
    profile = live_profile(PROFILE)
    assert len(labels)==9
    for number,expected in labels.items():
        image = cv.imread(str(folder/(number+".png")))
        result = marker_from_global(image,profile)
        errors = np.linalg.norm(np.array([result["tip_px"],result["rear_px"]])-expected,axis=1)
        assert max(errors) < 5, (number,errors)


def test_close_wrist_view_with_pen_top_joined_to_jaw():
    from r1_control.auto_pick_native import legacy
    legacy()
    from r1_control.marker_live import LiveMarker
    from r1_control.marker_vision import close_pen_top_pixel
    image=cv.imread(str(ROOT/"示教"/"腕部近距笔顶_1715.png"))
    pixel=close_pen_top_pixel(image,[268,143])
    np.testing.assert_allclose(pixel,[161,117],atol=5)
    # This remains an offline recognition fixture. The live pickup no longer
    # calls the pen-end classifier as a prerequisite for closing the jaw.


def test_small_circles_receive_high_and_low_observation_stages():
    from r1_control.marker_task import plan
    profile=live_profile(PROFILE)
    profile.update(locate(cv.imread(str(PROFILE.parent/"当前桌面.jpg")),profile))
    steps=plan(profile)
    for index,step in enumerate(steps):
        if step.evidence=="circle_overhead_confirmed":
            near,down=steps[index+1:index+3]
            assert near.evidence=="dual_camera_center_confirmed"
            assert near.grip_mm[2]==135
            assert down.evidence=="trial_dot_arrived" and down.grip_mm[2]==110
            assert near.grip_mm[:2]==down.grip_mm[:2]==step.grip_mm[:2]


def test_recognize_small_ring_at_near_plane():
    from r1_control.marker_vision import wrist_circle_pixel
    image=np.full((360,640,3),210,np.uint8)
    cv.circle(image,(303,147),3,(48,48,48),1,cv.LINE_AA)
    np.testing.assert_allclose(wrist_circle_pixel(image,[303,147],small=True),[303,147],atol=1)


def test_preview_never_reuses_global_marker_after_descent(monkeypatch):
    from types import SimpleNamespace
    from r1_control import marker_preview
    rendered=[]
    monkeypatch.setattr(marker_preview,"single_sheet",
                        lambda *_args,**_kwargs:dict(paper_polygon_px=[[1,1],[10,1],[10,10],[1,10]],circle_boxes_px=[]))
    def locate(*_):
        rendered.append("global marker")
        return dict(tip_px=[300,355],rear_px=[300,305])
    monkeypatch.setattr(marker_preview,"marker_from_global",locate)
    frame=SimpleNamespace(seq=1,image=np.zeros((480,640,3),np.uint8))
    cache=marker_preview.PreviewCache()
    from r1_control.marker_preview import compose
    assert "marker" in compose(frame,None,"","",settings(),cache=cache)["markerTargets"]
    assert "marker" in compose(frame,None,"","",settings(),cache=cache)["markerTargets"]
    assert rendered==["global marker"]
    assert "marker" not in compose(frame,None,"","",settings(),show_marker=False,cache=cache)["markerTargets"]


def test_largest_circle_only_and_failed_wrist_review_keeps_return_route():
    from r1_control.marker_task import MarkerCycle,plan
    profile=live_profile(PROFILE)
    profile.update(locate(cv.imread(str(PROFILE.parent/"当前桌面.jpg")),profile))
    phases=plan(profile)
    dot=[step for step in phases if step.evidence=="trial_dot_arrived"]
    assert len(dot)==1
    assert "右" in dot[0].name
    route=MarkerCycle(phases)
    while route.current.evidence!="dual_camera_center_confirmed":
        route.confirm(route.index,route.current.evidence)
    route.skip_unconfirmed_dot()
    assert "抬笔" in route.current.name
    route.confirm(route.index,route.current.evidence)
    assert route.current.stage=="return"
    empty=dict(profile,left=dict(profile["left"],centers_px=[]),
               right=dict(profile["right"],centers_px=[]),circle_boxes_px=[])
    assert [p.stage for p in plan(empty)].count("dots")==0
    assert any(p.evidence=="return_alignment_confirmed" for p in plan(empty))


@pytest.mark.parametrize("yaw",range(0,360,30))
@pytest.mark.parametrize("tilt",[0,15,35,55,75])
def test_supported_tilted_rod_retains_direction_and_clear_tip(yaw,tilt):
    from r1_control.camera_calibration import load
    from r1_control.marker_live import transverse_jaws
    from r1_control.marker_task import marker_grip_fraction, plan, supported_rod
    import math
    cal=load()
    a,b=math.radians(yaw),math.radians(tilt)
    origin=np.array([-.13,-.30,0.])
    shaft=.14*np.array([math.sin(b)*math.cos(a),math.sin(b)*math.sin(a),math.cos(b)])
    profile=dict(settings(),tip_px=cal.project_legacy_world_m(origin),
                 rear_px=cal.project_legacy_world_m(origin+shaft),dot_selection="all")
    profile["left"]=dict(paper_z_mm=.25,centers_px=[[436,313]])
    profile["right"]=dict(paper_z_mm=.25,centers_px=[])
    lower,top=supported_rod(profile,cal)
    np.testing.assert_allclose(lower,origin*1000,atol=1e-8)
    assert np.linalg.norm(top-lower)==pytest.approx(140.,abs=1e-7)
    if tilt>=15:
        assert np.linalg.norm(top[:2]-lower[:2]) > 5
    f=marker_grip_fraction(profile,lower,top)
    assert .27<=f<=.84
    np.testing.assert_allclose(transverse_jaws(np.eye(3),top-lower)[:,1] @ (top-lower),0.,atol=1e-8)
    steps=plan(profile)
    seat=next(i for i,s in enumerate(steps) if s.evidence=="seated_confirmed")
    approach=np.array(steps[seat-1].grip_mm)-np.array(steps[seat].grip_mm)
    assert np.linalg.norm(approach)==pytest.approx(22.)
    np.testing.assert_allclose(np.cross(approach,top-lower),[0,0,0],atol=1e-7)
    assert next(s for s in steps if s.evidence=="trial_dot_arrived").paper_mm[2]==pytest.approx(.25)


@pytest.mark.parametrize("gain",[.73,.88,1.,1.13])
@pytest.mark.parametrize("angle",[-12,-6,0,6,12])
def test_slanted_wrist_end_visible_next_to_jaw(angle,gain):
    from r1_control.marker_vision import close_pen_top_pixel
    raw=cv.imread(str(ROOT/"示教"/"斜笔夹指相连_1741.png"))
    reference=np.array([266.,75.])
    matrix=cv.getRotationMatrix2D(tuple(reference),angle,1.)
    matrix[:,2]+=[-7.,5.]
    warped=cv.warpAffine(raw,matrix,(640,360),borderMode=cv.BORDER_REFLECT_101)
    frame=np.clip(warped.astype(np.float32)*gain,0,255).astype(np.uint8)
    truth=matrix@np.r_[reference,1.]
    found=close_pen_top_pixel(frame,truth+[24,-14],min_radius=14)
    assert np.linalg.norm(found-truth)<10


@pytest.mark.parametrize("azimuth",range(0,360,45))
def test_visible_tip_refines_synthetic_ring_alignment(azimuth):
    from r1_control.marker_vision import visible_pen_tip_pixel
    angle=np.deg2rad(azimuth)
    truth=np.array([320.,180.])
    inward=np.array([np.cos(angle),np.sin(angle)])
    image=np.full((360,640,3),203,np.uint8)
    center=truth+66*inward
    cv.line(image,tuple(truth.astype(int)),tuple(center.astype(int)),(36,36,36),7,cv.LINE_AA)
    detected=visible_pen_tip_pixel(image,truth+4*inward,center)
    assert np.linalg.norm(detected-truth)<8


@pytest.mark.parametrize("number,axis",[("1",[[292,24],[297,43],[302,63],[306,82],[311,100]]),
                                      ("2",[[314,32],[315,60],[316,85],[317,110],[317,145]])])
def test_teaching_shaft_only_instead_of_cut_off_cap(number,axis):
    from r1_control.marker_vision import shaft_band_pixels
    frame=cv.imread(str(ROOT/"示教"/f"笔顶出画夹持示教{number}.png"))
    prior=np.asarray(axis,dtype=float)+[12.,0.]
    ids,points=shaft_band_pixels(frame,prior,[34.,31.,27.,23.,17.])
    assert len(ids)>=3 and (np.linalg.norm(points-prior[ids],axis=1)<32.).all()


def test_drawing_reference_accepts_partially_hidden_largest_circle_and_visible_tip():
    from r1_control.marker_vision import visible_pen_tip_pixel,wrist_circle_pixel
    frame=cv.imread(str(ROOT/"示教"/"腕部笔尖与最大圈_点纸.jpg"))
    np.testing.assert_allclose(visible_pen_tip_pixel(frame,[313,165],[310,115]),[313,166],atol=4)
    np.testing.assert_allclose(wrist_circle_pixel(frame,[318,182],small=True),[318,176],atol=7)


def test_teaching_heights_are_used_with_release_after_seating():
    from r1_control.marker_task import plan
    profile=live_profile(PROFILE)
    profile.update(locate(cv.imread(str(PROFILE.parent/"当前桌面.jpg")),profile))
    stages=plan(profile)
    assert stages[1].tcp_z_mm==141.06
    assert next(s for s in stages if s.evidence=="trial_dot_arrived").tcp_z_mm==118.63
    assert next(s for s in stages if s.evidence=="dual_camera_center_confirmed").tcp_z_mm==165.27
    subset=[s for s in stages if s.stage in ("return","verify")]
    assert [s.tcp_z_mm for s in subset if s.tcp_z_mm is not None]==[184.60,164.09,145.23]
    assert subset[-3].evidence=="seated_confirmed"
    assert subset[-2].evidence=="released_confirmed"


@pytest.mark.parametrize("theta",range(-75,76,15))
@pytest.mark.parametrize("width",[12,19,29,42])
def test_preview_shaft_band_with_missing_endpoint_and_flanking_jaws(theta,width):
    from r1_control.marker_vision import shaft_band_pixels
    a=np.deg2rad(theta)
    axis=np.array([np.sin(a),np.cos(a)])
    side=np.array([-axis[1],axis[0]])
    origin=np.array([320.,170.])
    frame=np.full((360,640,3),190,np.uint8)
    def line(start,end,w,value):
        cv.line(frame,tuple(np.rint(start).astype(int)),tuple(np.rint(end).astype(int)),
                (value,value,value),w,cv.LINE_AA)
    line(origin-215*axis,origin+65*axis,width,46)
    for sign in (-1,1):
        jaw=origin+sign*(width+27)*side
        line(jaw-80*axis,jaw+14*axis,20,20)
    points=origin+np.array([-35,-20,0,15,30,45])[:,None]*axis
    ids,observed=shaft_band_pixels(frame,points+7.*side,np.full(len(points),width))
    assert len(ids)>=4
    assert np.max(np.abs((observed-points[ids])@side))<3.5


@pytest.mark.parametrize("name",[
    "可直接夹持_宽容差示教.png","笔顶出画夹持示教1.png","笔顶出画夹持示教2.png"
])
def test_grasp_uses_pen_body_inside_real_jaws_even_when_top_absent(name):
    from r1_control.auto_pick_native import legacy
    legacy()
    from r1_control.marker_vision import shaft_in_jaw_opening
    band=shaft_in_jaw_opening(cv.imread(str(ROOT/"示教"/name)))
    assert len(band)>=10
    assert np.ptp(band[:,1])>=60


def test_replay_missed_pickup_opportunities_without_pen_top():
    from r1_control.auto_pick_native import legacy
    legacy()
    from r1_control.marker_vision import shaft_in_jaw_opening
    folder=ROOT/"示教"/"反复下探录像_1804"
    times=[json.loads(line) for line in (folder/"帧时间.jsonl").read_text().splitlines()]
    rows=[json.loads(line) for line in (folder/"状态与动作.jsonl").read_text().splitlines()]
    frame_times=[item for item in times if item["real"]]
    tcp=[item for item in rows if len(item.get("tcp",[]))>=3]
    video=cv.VideoCapture(str(folder/"腕部.mp4"))
    eligible=[]
    try:
        for entry in (item for item in rows if item.get("event")=="marker_before_close"):
            time_ns=entry["monotonic_ns"]
            frame=min(frame_times,key=lambda f:abs(f["wrist"]-time_ns))
            feedback=min(tcp,key=lambda item:abs(item["monotonic_ns"]-time_ns))
            video.set(cv.CAP_PROP_POS_FRAMES,frame["frame"])
            ok, image=video.read()
            assert ok
            assert abs(frame["wrist"]-time_ns)<60_000_000
            assert len(shaft_in_jaw_opening(image))>=7
            if abs(feedback["tcp"][2]-141.06)<=12.:
                eligible.append(entry["attempt"])
    finally:
        video.release()
    assert eligible==list(range(1,8))


@pytest.mark.parametrize("gain",[.75,.88,1.,1.13])
@pytest.mark.parametrize("angle",[-12,0,12])
def test_user_translucent_pen_end_stays_the_tip_reference(angle,gain):
    from r1_control.marker_vision import visible_pen_tip_pixel
    raw=cv.imread(str(ROOT/"示教"/"实拍透明笔端.png"))
    frame=cv.copyMakeBorder(raw,30,30,30,30,cv.BORDER_REFLECT_101)
    truth=np.array([56.,159.])
    shaft=np.array([55.,109.])
    affine=cv.getRotationMatrix2D(tuple(truth),angle,1.)
    shifted=cv.warpAffine(frame,affine,(frame.shape[1],frame.shape[0]),borderMode=cv.BORDER_REFLECT_101)
    shifted=np.clip(shifted.astype(np.float32)*gain,0.,255.).astype(np.uint8)
    tip=visible_pen_tip_pixel(shifted,truth,affine@np.r_[shaft,1.])
    assert np.linalg.norm(tip-truth)<6


def test_actual_touch_demo_has_separate_down_height_and_visible_tip():
    from r1_control.marker_task import plan
    from r1_control.marker_vision import visible_pen_tip_pixel,wrist_circle_pixel
    folder=ROOT/"示教"
    demo=json.loads((folder/"实际点下去_118.63mm.json").read_text())
    frame=cv.imread(str(folder/demo["wrist_image"]))
    np.testing.assert_allclose(visible_pen_tip_pixel(frame,[311,141],[309,96]),demo["visible_tip_px"],atol=3)
    np.testing.assert_allclose(wrist_circle_pixel(frame,[318,155],small=True),
                               demo["largest_circle_center_candidate_px"],atol=4)
    profile=live_profile(PROFILE)
    profile.update(locate(cv.imread(str(PROFILE.parent/"当前桌面.jpg")),profile))
    steps=plan(profile)
    near=next(step for step in steps if step.evidence=="dual_camera_center_confirmed")
    down=next(step for step in steps if step.evidence=="trial_dot_arrived")
    assert near.tcp_z_mm==165.27
    assert down.tcp_z_mm==demo["native_tcp_xyz_mm"][2]


def test_rejected_touch_keeps_the_upward_and_return_phases():
    from r1_control.marker_task import MarkerCycle, plan
    scene=live_profile(PROFILE)
    scene.update(locate(cv.imread(str(PROFILE.parent/"当前桌面.jpg")),scene))
    cycle=MarkerCycle(plan(scene))
    while cycle.current.evidence!="trial_dot_arrived":
        cycle.confirm(cycle.index,cycle.current.evidence)
    cycle.skip_dot_descent()
    assert "抬笔" in cycle.current.name
    cycle.confirm(cycle.index,cycle.current.evidence)
    assert cycle.current.stage=="return"
