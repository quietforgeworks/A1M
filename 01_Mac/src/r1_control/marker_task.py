"""Marker task geometry and evidence-driven rehearsal in the calibrated table frame."""
from dataclasses import asdict, dataclass, replace
from pathlib import Path
import json
import math

import numpy as np
from scipy.spatial.transform import Rotation

from .camera_calibration import load


@dataclass(frozen=True)
class Step:
    name: str
    stage: str
    evidence: str
    grip_mm: tuple[float, float, float]
    rotation: tuple
    tip_mm: tuple[float, float, float] | None = None
    paper_mm: tuple[float, float, float] | None = None
    tcp_z_mm: float | None = None
    height_axis: tuple[float,float,float] | None = None


def positive(value, label):
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise ValueError(f"{label} 必须为有限正数")
    return number


def plan(scene):
    """Generate Cartesian targets from one annotated full-resolution global frame."""
    if scene.get("presentation") == "upright":
        return upright_plan(scene)
    cal = load()

    def point(pixel, height):
        uv = np.asarray(pixel, dtype=float)
        if uv.shape != (2,) or not np.all((uv >= 0) & (uv < [640, 480])):
            raise ValueError("请输入原始全局 RGB 像素")
        return cal.pixel_to_legacy_plane_m(uv, z_m=float(height) / 1000) * 1000

    axis_z = float(scene["marker_axis_z_mm"])
    tip = point(scene["tip_px"], axis_z)
    rear = point(scene["rear_px"], axis_z)
    length = positive(np.linalg.norm(rear - tip), "可见笔长")
    pull_dir = (rear - tip) / length
    fraction = float(scene.get("grasp_fraction_from_tip", .45))
    if not 0 < fraction < 1:
        raise ValueError("抓点比例必须在 0 与 1 之间")
    home = tip + fraction * (rear - tip)
    pull = pull_dir * positive(scene["withdraw_mm"], "取出行程")
    lift = np.array([0, 0, positive(scene["approach_mm"], "取笔悬停高度")])
    paper_hover = positive(scene.get("paper_hover_mm", lift[2]), "纸面悬停高度")
    first_lift_z = axis_z + 100.
    carry_z = max(first_lift_z, positive(scene["transfer_grip_z_mm"], "转运夹爪中心高度"))

    if scene["pickup_grip_rpy_deg"] == "from_marker":
        # Approach from above, with the Dex1 closing axis transverse to the rod.
        jaw = np.cross([0., 0., 1.], pull_dir) * scene.get("jaw_flip", 1)
        finger = np.array([0., 0., -1.])
        pickup = Rotation.from_matrix(np.column_stack((finger, jaw, np.cross(finger, jaw))))
    else:
        pickup_rpy = np.asarray(scene["pickup_grip_rpy_deg"], dtype=float)
        if pickup_rpy.shape != (3,) or not np.isfinite(pickup_rpy).all():
            raise ValueError("抓取姿态必须包含三个有限 RPY 角")
        pickup = Rotation.from_euler("xyz", pickup_rpy, degrees=True)
    tip_local = pickup.inv().apply(tip - home)
    # Tilt a quarter turn about the horizontal axis perpendicular to the pen.
    tilt_axis = np.cross(-pull_dir, [0., 0., -1.])
    writing = Rotation.from_rotvec(tilt_axis * (np.pi / 2)) * pickup
    tip_writing = writing.apply(tip_local)
    left, right = scene["left"], scene["right"]
    if not left["centers_px"] or not right["centers_px"]:
        raise ValueError("左右 A4 都需要至少一个圈")
    dots = [(side, point(uv, sheet["paper_z_mm"]))
            for side, sheet in (("左", left), ("右", right)) for uv in sheet["centers_px"]]
    if len(dots) != 4 and (len(left["centers_px"]), len(right["centers_px"])) != (4, 4):
        raise ValueError("支持左右合计四圈，或左右各四圈")
    for i, (_, center) in enumerate(dots):
        if any(np.linalg.norm(center[:2] - p[:2]) < 1 for _, p in dots[:i]):
            raise ValueError("点纸目标重叠")
    paper_hover_z = max(center[2] - tip_writing[2] + paper_hover for _, center in dots)
    if carry_z < max(axis_z + lift[2], paper_hover_z, max(p[2] for _, p in dots) + length * max(fraction, 1 - fraction)):
        raise ValueError("转运高度不足以在抬高后翻转笔杆")

    def high(p):
        return np.r_[p[:2], carry_z]

    def step(stage, label, evidence, grip, rot=pickup, held=False):
        result_tip = grip + rot.apply(tip_local) if held else None
        return Step(label, stage, evidence, tuple(grip), tuple(map(tuple, rot.as_matrix())),
                    tuple(result_tip) if result_tip is not None else None)

    out = [
        step("wrist", "取笔观察位", "wrist_pose_confirmed", home + lift),
        step("retrieve", "下探至笔杆", "arrived", home),
        step("retrieve", "夹持笔杆", "grip_confirmed", home, held=True),
        step("retrieve", "沿笔轴取出", "separation_confirmed", home + pull, held=True),
        step("retrieve", "抬升已取出的笔 100 mm", "arrived", home + pull + [0, 0, 100], held=True),
        step("dots", "笔尖朝向纸面", "arrived", high(home + pull), writing, True),
    ]
    if carry_z > first_lift_z:
        out.insert(-1, step("dots", "移至翻转高度", "arrived", high(home + pull), held=True))
    counts = {"左": 0, "右": 0}
    for side, center in dots:
        counts[side] += 1
        grip = center - tip_writing
        label = f"{side}纸第{counts[side]}个目标"
        out.extend([
            step("dots", label + "上方", "dual_camera_center_confirmed", high(grip), writing, True),
            step("dots", label + "轻点", "dot_confirmed", grip, writing, True),
            step("dots", label + "抬笔", "arrived", high(grip), writing, True),
        ])
    out.extend([
        step("return", "回到原区域上方", "arrived", high(home + pull), writing, True),
        step("return", "恢复取笔姿态", "arrived", high(home + pull), held=True),
        step("return", "对准原区域入口", "return_alignment_confirmed", home + pull, held=True),
        step("return", "沿取出方向反向归位", "seated_confirmed", home, held=True),
        step("verify", "松爪复核归位", "released_confirmed", home),
        step("verify", "抬升空爪", "arrived", home + lift),
    ])
    return tuple(out)


def supported_rod(scene, cal):
    """Reconstruct the holder end and the visible top without setting tilt to zero."""
    lower = cal.pixel_to_legacy_plane_m(scene["tip_px"])*1000
    length = float(scene["marker_length_mm"])
    nominal = cal.pixel_to_legacy_plane_m(scene["rear_px"],z_m=length/1000)*1000
    if not scene.get("fit_marker_axis"):
        return lower,nominal
    projection=cal.global_p
    center=-np.linalg.solve(projection[:,:3],projection[:,3])*1000
    ray=np.linalg.solve(projection[:,:3],np.r_[scene["rear_px"],1.])
    ray/=np.linalg.norm(ray)
    relative=center-lower
    foot=-np.dot(ray,relative)
    remainder=length**2-np.linalg.norm(relative+foot*ray)**2
    if remainder<0:
        # The fitted rod may disagree with 140 mm due to coarse endpoints.
        # Keep a provisional endpoint on the ray for the wrist to refine.
        options=[center+max(0.,foot)*ray]
    else:
        span=np.sqrt(remainder)
        options=[center+d*ray for d in (foot-span,foot+span) if d>0]
    viable=[top for top in options if top[2]>0.]
    return lower,max(viable,key=lambda p:p[2]) if viable else nominal


def marker_grip_fraction(scene,lower,upper):
    if not scene.get("fit_marker_axis"):
        return float(scene["grip_z_mm"])/float(scene["marker_length_mm"])
    rise=upper[2]-lower[2]
    # 110 mm is the preferred grasp height; a tilted rod can offer less
    # vertical height. Keep both end fittings clear, and grasp the body.
    preferred=(scene["grip_z_mm"]-lower[2])/max(rise,1e-9)
    exposure=float(scene.get("grasp_tip_exposure_mm",0.))/float(scene["marker_length_mm"])
    return float(np.clip(preferred+exposure,.27,.84))


def upright_plan(scene):
    """Carry an upright marker; the trial uses a grip-height setpoint, without ink evidence."""
    cal = load()
    rotation = tuple(map(tuple, scene.get("upright_rotation", np.eye(3))))
    lower, upper = supported_rod(scene,cal)
    correction = np.asarray(scene.get("upright_correction_mm",[0.,0.]))
    fraction = marker_grip_fraction(scene,lower,upper)
    if scene.get("fit_marker_axis"):
        upper = upper+np.r_[correction,0.]
    home = lower + (upper-lower)*fraction
    if not scene.get("fit_marker_axis"):
        home = home+np.r_[correction,0.]
    grip_z = home[2]
    shaft = upper-lower
    unit=shaft/max(np.linalg.norm(shaft),1e-9)
    tip_offset=lower-home if scene.get("fit_marker_axis") else np.array([0.,0.,-grip_z])
    hover = home + [0.,0.,100.]
    dot_z = float(scene["dot_grip_z_mm"])
    lift_z = float(hover[2])

    def make(stage, name, evidence, grip, loaded=False):
        tip_model = tuple(grip+tip_offset) if loaded else None
        return Step(name, stage, evidence, tuple(grip), rotation, tip_model)

    steps = [
        make("wrist", "移到笔杆观察位", "wrist_pose_confirmed", hover),
        replace(make("retrieve", "下探至示教抓握高度", "arrived", home),
                tcp_z_mm=scene.get("pickup_reference_native_z_mm")),
        make("retrieve", "低力夹持笔杆", "grip_confirmed", home, True),
        make("retrieve", "竖直抬笔 100 mm", "separation_confirmed", hover, True),
    ]
    circles = [
        (side, label, index, uv)
        for side,label in (("left","左"),("right","右"))
        for index,uv in enumerate(scene[side]["centers_px"],1)
    ]
    if circles and scene.get("dot_selection") == "largest":
        boxes = scene["circle_boxes_px"]
        if len(boxes)!=len(circles):
            raise ValueError("纸圈与尺寸记录不一致")
        def area(index):
            u0,v0,u1,v1=boxes[index]
            side=circles[index][0]
            z=float(scene[side]["paper_z_mm"])/1000
            corners=np.array([cal.pixel_to_legacy_plane_m([u,v],z_m=z)[:2]
                              for u,v in ((u0,v0),(u1,v0),(u1,v1),(u0,v1))])
            return abs(np.sum(corners[:,0]*np.roll(corners[:,1],-1)
                              -corners[:,1]*np.roll(corners[:,0],-1)))*.5
        circles=[circles[max(range(len(circles)),key=area)]]
    for side,label,index,uv in circles:
        paper_z=float(scene[side]["paper_z_mm"])
        point=cal.pixel_to_legacy_plane_m(uv,z_m=paper_z/1000)*1000
        grip_xy=point[:2]-tip_offset[:2]
        above=np.r_[grip_xy,lift_z]
        down=np.r_[grip_xy,dot_z]
        near=np.r_[grip_xy,min(lift_z,dot_z+float(scene.get("wrist_paper_preview_mm",25.)))]
        name=f"{label}侧第{index}圈"
        steps.extend([
            make("dots",name+"上方","circle_overhead_confirmed",above,True),
            replace(make("dots",name+"低位腕部复核","dual_camera_center_confirmed",near,True),
                    paper_mm=tuple(point),tcp_z_mm=scene.get("dot_observation_native_z_mm")),
            replace(make("dots",f"{name}下放","trial_dot_arrived",down,True),paper_mm=tuple(point),tcp_z_mm=scene.get("dot_reference_native_z_mm")),
            make("dots",name+"抬笔","arrived",above,True),
        ])
    if not circles and scene.get("dot_selection")!="largest":
        raise ValueError("当前没有已识别的纸圈")
    # Transfer over the holder before descending to the demonstrated review
    # height; never transfer across the table at the lower return height.
    return_z=scene.get("return_native_z_mm",{})
    if return_z:
        steps.append(make("return","转运到原笔帽上方","arrived",hover,True))
    steps.append(replace(make("return","笔帽上方复核","return_alignment_confirmed",hover,True),
                         tcp_z_mm=return_z.get("review")))
    if scene.get("fit_marker_axis"):
        steps.append(replace(make("return","靠近笔帽入口","cap_entry_arrived",home+22.*unit,True),
                             tcp_z_mm=return_z.get("entry"),height_axis=tuple(unit)))
    steps.extend([
        replace(make("return", "沿笔帽方向放回", "seated_confirmed", home, True),
                tcp_z_mm=return_z.get("seated"),height_axis=tuple(unit)),
        make("verify", "松爪复核归位", "released_confirmed", home),
        make("verify", "空爪抬升", "arrived", hover),
    ])
    return tuple(steps)


class MarkerCycle:
    """Consume one fresh observation per completed phase and latch interruptions."""

    def __init__(self, steps):
        self.steps = steps
        self.index = 0
        self.last_observation = -1
        self.interrupted = False

    @property
    def current(self):
        return self.steps[self.index] if self.index < len(self.steps) else None

    def stop(self):
        self.interrupted = True

    def skip_unconfirmed_dot(self):
        if (self.interrupted or self.current is None
                or self.current.evidence!="dual_camera_center_confirmed"
                or self.steps[self.index+1].evidence!="trial_dot_arrived"):
            raise RuntimeError("只有当前低位复核失败的点可以跳过")
        self.index+=2  # Keep the subsequent upward move before transport.

    def skip_unreachable_circle(self):
        phases=tuple(step.evidence for step in self.steps[self.index:self.index+4])
        if self.interrupted or phases!=("circle_overhead_confirmed","dual_camera_center_confirmed",
                                        "trial_dot_arrived","arrived"):
            raise RuntimeError("只有尚未开始的纸圈动作可整组跳过")
        self.index+=4

    def skip_dot_descent(self):
        if self.interrupted or self.current is None or self.current.evidence!="trial_dot_arrived":
            raise RuntimeError("仅可跳过未下放的试点动作")
        self.index+=1  # Take the existing lift/return route next.

    def confirm(self, observation_id, evidence):
        if self.interrupted or self.current is None:
            raise RuntimeError("任务已结束或已中止")
        if type(observation_id) is not int or observation_id <= self.last_observation:
            raise ValueError("阶段需要新的观测")
        self.last_observation = observation_id
        if evidence != self.current.evidence:
            raise ValueError(f"阶段尚缺少 {self.current.evidence}")
        self.index += 1


def scene_from_file(path):
    path = Path(path)
    scene = json.loads(path.read_text())
    if "global_frame" in scene:
        import cv2 as cv
        from .marker_vision import locate
        frame = cv.imread(str(path.parent / scene["global_frame"]))
        if frame is None:
            raise ValueError("无法读入全局 RGB 图像")
        scene.update(locate(frame, scene))
    return scene


def rehearsal(path, report, cancelled):
    report("markerLocate", "全局粗定位", "从场景识别纸面、圆圈及笔杆", 0.)
    cycle = MarkerCycle(plan(scene_from_file(path)))
    while cycle.current is not None:
        if cancelled():
            cycle.stop()
            raise RuntimeError("记号笔预演已取消")
        step = cycle.current
        report("marker" + step.stage.capitalize(), step.name, f"模拟证据 · {step.evidence}",
               cycle.index / len(cycle.steps))
        cycle.confirm(cycle.index, step.evidence)
    return cycle.steps

def main():
    import argparse
    parser = argparse.ArgumentParser(description="生成记号笔任务的离线笛卡尔目标")
    parser.add_argument("scene", type=Path)
    args = parser.parse_args()
    steps = rehearsal(args.scene, lambda *_: None, lambda: False)
    print(json.dumps(dict(frame="legacy_table", motion_writes=0,
                          phases=[asdict(step) for step in steps]),
                     ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
