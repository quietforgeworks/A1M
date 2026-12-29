"""Read-only R5.16 observation metadata. No camera, motor or serial operations."""
from pathlib import Path
from functools import lru_cache
import json
from threading import Lock
import numpy as np
from .camera_calibration import BUNDLE_ID,DUAL_CALIBRATION_STATUS,PINNED,load,load_raw
from .config import load_config

root=Path(__file__).resolve().parents[2]
assets=root/"legacy_engine/assets"
lock=Lock()

@lru_cache(maxsize=1)
def calibration():
    raw=load_raw(root=assets)
    load_raw()
    scene,wrist=(raw[name] for name in ("global.json","wrist.json"))
    cfg=load_config(root/"config/profile.yaml").get_arm("arm3")
    joint=np.loadtxt(root/"third_party/r1-7a_sdk/config/joint_calib_right.txt")
    if joint.shape!=(7,4) or not np.array_equal(joint[:,0],np.arange(7)) or not np.isfinite(joint).all():
        raise ValueError("arm3 joint calibration format")
    c=load(root=assets)
    f,cx,cy=scene["params"][5:8]
    projection=c.global_p.tolist()
    data=dict(
        bundle_id=BUNDLE_ID,
        integrity="OK",
        calibration_status=DUAL_CALIBRATION_STATUS,
        sha256=dict(PINNED),
        auto_pick_uses_bundle=True,
        hardware_observation=dict(
            task="电池抓放",
            completed_stages=["抓取","搬运","投放","回位"],
            deposit_visual_result="通过",
            log_ids=["20261221_092308_003549","20261221_092519_189754"],
        ),
        scene=dict(calibration_status="calibrated",resolution_px=[640,480],
                   intrinsics_K=[[f,0.,cx],[0.,f,cy],[0.,0.,1.]],
                   projection_P=projection,world_frame="legacy_table",world_unit="m"),
        wrist=dict(calibration_status="calibrated",resolution_px=[640,360],
                   intrinsics_K=wrist["K"],distortion_D=wrist["D"],
                   legacy_tool_from_camera_mm=wrist["A"],fit_frames=wrist["frames"]),
        global_resolution=scene["format"],
        wrist_resolution="640x360",
        wrist_fit_frames=wrist["frames"],
        global_projection_P_legacy_world_m=projection,
        exact_inputs={"global.json":scene,"wrist.json":{
            key:wrist[key] for key in ("K","D","A","frames","ruler_mm","max_loo")
        }},
        coordinates=dict(pixel_origin="top_left",pixel_axes=["right","down"],
                         tcp_frame="native_base",tcp_command_xyz_unit="mm",
                         tcp_feedback_xyz_unit="m",tcp_rpy_unit="deg"),
        global_params_order=["yaw_deg","beta_deg","roll_deg","u","v","f","cx","cy","distance_m","J1..J7 offsets_deg"],
        legacy_offsets_deg=c.legacy_observation_joint_offsets_deg.tolist(),
        arm=dict(name=cfg.name,base_yaw_deg=cfg.base_yaw_deg,
                 tcp_offset_xyz_m=list(cfg.tcp_offset_xyz_m),tcp_offset_rpy_rad=list(cfg.tcp_offset_rpy_rad),
                 joint_formula="urdf_rad = direction * scale * motor_rad + offset_rad; state q_rad already calibrated",
                 joint_columns=["index0","direction","scale","offset_rad"],joint_calibration=joint.tolist(),
                 gripper_open_rad=cfg.gripper.open_rad,gripper_closed_rad=cfg.gripper.closed_rad),
        task_geometry_mm=dict(battery_cap_z=50.5,battery_width=14.5,bin_rim_z=76.,legacy_wrist_tool_distance=143.3,battery_grip_distance=130.6))
    return data

def observation_context(state):
    if not state.get("joints") or state.get("stale_channels"):return {}
    data=calibration()
    with lock:
        from .auto_pick_native import legacy
        import sys
        if "wrist" not in sys.modules:legacy()
        from wrist import tool,grip
        q=np.degrees([j["q_rad"] for j in state["joints"]])
        if q.shape!=(7,) or not np.isfinite(q).all():raise ValueError("invalid joint feedback")
        transform=tool(q)
        return {"current_geometry":{
            "legacy_world_from_tool_mm":transform.tolist(),
            "legacy_world_from_wrist_mm":(transform@np.asarray(data["wrist"]["legacy_tool_from_camera_mm"])).tolist(),
            "legacy_grip_xyz_mm":grip(q).tolist(),"source":"state.joints.q_rad",
        }}


def native_base_from_legacy_table(base_yaw_deg):
    """World coordinate convention of the two arm models, in metres."""
    from .camera_calibration import _rot

    pose = np.eye(4)
    pose[:3, :3] = _rot("z", np.radians(base_yaw_deg))
    pose[:3, 3] = (0., 0., -.026)
    return pose


@lru_cache(maxsize=1)
def direct_wrist_mount():
    import pinocchio as pin

    model = pin.buildModelFromUrdf(str(assets / "r1_right.urdf"))
    links = json.loads((assets / "model3d.json").read_text())["links"]
    mount = next(link for link in links if link["name"] == "Dex1_base")
    return model, model.getFrameId("Link7"), pin.rpy.rpyToMatrix(*mount["euler"]), np.asarray(mount["pos"])


def direct_wrist_frames(state):
    """Evaluate only calibrated camera frames from the measured joint state."""
    import pinocchio as pin

    if not state.get("connected") or state.get("fault") or state.get("stale_channels"):
        return {}
    raw = np.asarray([joint["q_rad"] for joint in state.get("joints", [])], dtype=float)
    if raw.shape != (7,) or not np.isfinite(raw).all():
        return {}
    cal = load()
    model, link, mount_rotation, mount_offset = direct_wrist_mount()
    joint_angles = raw + np.radians(cal.legacy_observation_joint_offsets_deg)
    kinematics = model.createData()
    pin.forwardKinematics(model, kinematics, joint_angles)
    flange = pin.updateFramePlacement(model, kinematics, link)
    tool = np.eye(4)
    tool[:3, :3] = flange.rotation @ mount_rotation
    tool[:3, 3] = (flange.translation + flange.rotation @ mount_offset) * 1000
    tool[:3, 3] += 143.3 * tool[:3, 0] + [0., 0., 26.]
    wrist = tool @ cal.legacy_tool_from_wrist_mm
    base = native_base_from_legacy_table(state["base_yaw_deg"])
    base[:3, 3] *= 1000
    return {"legacy_table_from_wrist_mm": wrist.tolist(),
            "native_base_from_wrist_mm": (base @ wrist).tolist(),
            "pose_sampled_monotonic_ns": state.get("sampled_monotonic_ns")}
