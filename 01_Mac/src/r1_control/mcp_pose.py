"""Read-only pose proposals. No controller handle or motion commands."""
from types import SimpleNamespace
import base64
import cv2 as cv
import numpy as np
from .mcp_calibration import calibration,root,lock
from .config import load_config
from .kinematics import ArmKinematics

def native_pose(kin,q_deg):
    f=kin.fk(np.radians(q_deg))
    return dict(zip(("x_mm","y_mm","z_mm","roll_deg","pitch_deg","yaw_deg"),
                    np.r_[f.position*1000,np.degrees(f.rpy)].tolist()))

def resolve(state,images,source):
    calibration()
    if source not in ("scene","wrist"):raise ValueError("source 仅支持 scene / wrist")
    if not state.get('connected') or state.get('fault') or state.get('stale_channels'):
        raise ValueError("当前无有效实测状态")
    q=np.degrees([j["q_rad"] for j in state['joints']])
    if q.shape!=(7,) or not np.isfinite(q).all():raise ValueError("关节读数无效")
    def frame(k,h):
        x=cv.imdecode(np.frombuffer(base64.b64decode(images[k],validate=True),np.uint8),cv.IMREAD_COLOR)
        if x is None or x.shape!=(h,640,3):raise ValueError(k+" 分辨率或图像无效")
        return x
    image=frame(source,480 if source=="scene" else 360)
    with lock:
        from .auto_pick_native import legacy
        import sys
        if "wrist" not in sys.modules:legacy()
        from perception import inspect_color,candidate
        from geometry import plan_battery,PAIR_DELTA
        from wrist import cap,unproject
        kin=ArmKinematics.from_config(load_config(root/"config/profile.yaml").get_arm("arm3"))
        if source=="scene":
            scene=inspect_color(image,slow=True)
            obj,box=candidate(scene,"battery")
            job=plan_battery(scene,obj,box,q)
            pixel=obj["cap"]
            point=obj["center"]
            target=job.hover
            step="hover"
        else:
            from geometry import _battery_nodes
            from wrist import tool
            det=cap(image,near=False)
            if not (19<det["dia"]<46 and abs(det["dx"])<14 and 40<det["uv"][1]<177):
                raise ValueError("腕部未确认悬停视角的电池端帽")
            pixel=det["uv"]
            point=unproject(q,pixel)[0][:2]
            obj=dict(center=point-PAIR_DELTA)
            nodes,_=_battery_nodes(obj,None,q,tool(q)[:3,:3],point)
            target=nodes[-1]
            step="contact_pose_estimate"
        return dict(source=source,stage=step,cap_pixel=np.asarray(pixel).tolist(),
                    legacy_plane_xy_mm=np.asarray(point).tolist(),
                    native_tcp_candidate=native_pose(kin,target),motion_writes=0)

from functools import lru_cache
@lru_cache(maxsize=1)
def _pixel_model():
    from .auto_pick_native import legacy
    legacy()
    from .camera_calibration import load
    return load(root=assets_path()),ArmKinematics.from_config(load_config(root/"config/profile.yaml").get_arm("arm3"))

def assets_path():
    return root/"legacy_engine/assets"

def resolve_pixel(state,source,u,v,plane_z_mm=50.5,goal="auto"):
    """Selected native image pixel -> known-height plane; no image or trajectory input."""
    if source not in ("scene","wrist") or goal not in ("auto","point","hover","contact"):
        raise ValueError("source=scene/wrist，goal=auto/point/hover/contact")
    h=480 if source=="scene" else 360
    if not np.isfinite([u,v,plane_z_mm]).all() or not (0<=u<640 and 0<=v<h):
        raise ValueError("请使用原始图像像素坐标")
    if not state.get("connected") or state.get("fault") or state.get("stale_channels"):
        raise ValueError("缺少新鲜的机械臂状态")
    q=np.degrees([j["q_rad"] for j in state["joints"]])
    if q.shape!=(7,) or not np.isfinite(q).all():raise ValueError("关节数据无效")
    with lock:
        cal,kin=_pixel_model()
        from wrist import unproject,tool,grip
        from geometry import PAIR_DELTA,SEED,PICKUP_R,_ik,_target_from_cap
        from scipy.spatial.transform import Rotation
        if source=="scene":
            point=cal.pixel_to_legacy_plane_m([u,v],z_m=plane_z_mm*.001)*1000
        else:point=unproject(q,[u,v],z=plane_z_mm)[0]
        result=dict(source=source,pixel=[u,v],legacy_plane_xyz_mm=point.tolist(),
                    motion_writes=0,image_detection=False,path_planning=False)
        if goal=="auto":
            goal=("hover" if source=="scene" else "contact") if plane_z_mm==50.5 else "point"
        result["stage"]=goal
        if goal=="point":return result
        if plane_z_mm!=50.5:raise ValueError("非电池端帽高度请使用 point")
        measured=point[:2]+PAIR_DELTA if source=="scene" else point[:2]
        if source=="scene":
            yaw=float(np.clip(np.degrees(np.arctan2(point[0]+54.,-point[1])),-28,28))
            R=Rotation.from_euler("z",yaw,degrees=True).as_matrix()@PICKUP_R
            seed=SEED
        else:R=tool(q)[:3,:3];seed=q
        try:
            initial=_ik(np.r_[measured+[-2.5,-9.5],47.],R,seed)
            target=_target_from_cap(measured,initial,R)
            if goal=="hover":
                axis=R[:2,0]/np.linalg.norm(R[:2,0])
                target=_ik(np.r_[grip(target)[:2]-5.9*axis,106.],R,target)
            result["native_tcp_candidate"]=native_pose(kin,target)
        except (ValueError,RuntimeError,np.linalg.LinAlgError) as e:
            result.update(native_tcp_candidate=None,ik_status=str(e))
        return result
