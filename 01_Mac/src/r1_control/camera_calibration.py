"""Pinned camera geometry and independent ChArUco fits from existing colour buffers."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from datetime import datetime,timezone
from hashlib import sha256
from json import loads
from pathlib import Path
import json
import os
import tempfile
import threading
import time

import numpy as np

BUNDLE_ID="R1-DUAL-1.0.3-B38-157MM"
DUAL_CALIBRATION_STATUS="全局相机和腕部相机均已标定。"
PINNED = {
    "global.json": "56810caba63fb441a3d1eb47dc2470c9941e28fd8e0c05a6be0200457b0f0765",
    "wrist.json": "568caf28c5c9b1cf1699978db51aa46802da04174806cffe120613fb71071cc8",
}


def directory(root=None):
    return Path(root) if root is not None else Path(__file__).resolve().parents[2]/"相机标定"/"原始参数"


def _array(raw,shape):
    a=np.array(raw,dtype=float)
    if a.shape!=shape or not np.isfinite(a).all():
        raise ValueError("标定维度不符或含非有限参数")
    a.setflags(write=False)
    return a


def load_raw(root=None):
    result={}
    for name, expected in PINNED.items():
        path=directory(root)/name
        b=path.read_bytes()
        if sha256(b).hexdigest()!=expected:
            raise ValueError(f"{name} 与随包固定版本不符；不会自动替换或回退")
        result[name]=loads(b)
    return result


def _rot(axis,t):
    c,s=np.cos(t),np.sin(t)
    if axis=="x":return np.array([[1,0,0],[0,c,-s],[0,s,c]])
    return np.array([[c,-s,0],[s,c,0],[0,0,1]])


@dataclass(frozen=True)
class Calibration:
    global_p: np.ndarray
    legacy_observation_joint_offsets_deg: np.ndarray
    wrist_K: np.ndarray
    wrist_D: np.ndarray
    legacy_tool_from_wrist_mm: np.ndarray

    def project_legacy_world_m(self,xyz_m):
        """Project in the original table frame, not the native controller base."""
        xyz=_array(xyz_m,(3,))
        uvw=self.global_p@np.r_[xyz,1.]
        if uvw[2]<=0: raise ValueError("目标在相机后方")
        return uvw[:2]/uvw[2]

    def pixel_to_legacy_plane_m(self,uv,*,z_m=0.):
        """Inverse homography to a caller-specified plane in the legacy frame."""
        x=_array(uv,(2,))
        if not np.isfinite(z_m): raise ValueError("平面高度无效")
        p=self.global_p
        h=np.column_stack((p[:,:2],p[:,3]+p[:,2]*z_m))
        y=np.linalg.solve(h,np.r_[x,1.])
        xyz=np.array([y[0]/y[2],y[1]/y[2],z_m])
        if not np.isfinite(xyz).all() or (p@np.r_[xyz,1.])[2]<=0:
            raise ValueError("平面交点无效")
        return xyz

    def wrist_to_legacy_world_mm(self,legacy_world_from_tool_mm):
        """Tool mount only: requires legacy transfer.fk convention, not native TCP."""
        t=_array(legacy_world_from_tool_mm,(4,4))
        if (not np.allclose(t[3],[0,0,0,1]) or not np.allclose(t[:3,:3].T@t[:3,:3],np.eye(3),atol=1e-6)
                or not np.isclose(np.linalg.det(t[:3,:3]),1,atol=1e-6)):
            raise ValueError("要求旧版工具的刚体变换")
        return t@self.legacy_tool_from_wrist_mm


def load(root=None):
    raw=load_raw(root)
    g,w=(raw[k] for k in ("global.json","wrist.json"))
    p=_array(g["params"],(16,))
    yaw,beta,roll,u,v,f,cx,cy,dist=p[:9]
    k=np.array([[f,0,cx],[0,f,cy],[0,0,1.]])
    r=_rot("z",np.deg2rad(roll))@_rot("x",np.deg2rad(90+beta))@_rot("z",np.deg2rad(yaw))
    t=np.array([(u-cx)/f,(v-cy)/f,1.])*dist
    return Calibration(_array(k@np.column_stack((r,t)),(3,4)),p[9:],
                       _array(w["K"],(3,3)),_array(w["D"],(5,)),_array(w["A"],(4,4)))


def diagnostics(*, full=False, root=None):
    c=load(root)
    raw=load_raw(root)
    wrist=raw["wrist.json"]
    result={
        "bundle_id": BUNDLE_ID,
        "integrity":"OK",
        "sha256": dict(PINNED),
        "global_resolution":raw["global.json"]["format"],
        "wrist_fit_frames":wrist["frames"],
        "calibration_status":DUAL_CALIBRATION_STATUS,
        "cameras_calibrated":{"scene":True,"wrist":True},
        "auto_pick_uses_bundle":False,
    }
    if full:
        wrist_input={key:value for key,value in wrist.items() if key!="motion_ready"}
        result.update(exact_inputs={**raw,"wrist.json":wrist_input},
                      global_projection_P_legacy_world_m=c.global_p.tolist())
    return result

# Local ChArUco intrinsics are deliberately independent of the pinned
# factory bundle above. Existing load()/diagnostics() keep their meaning.


def _camera_status(name,record=None):
    from .camera_fit import REQUIRED
    data=record or {}
    width,height=data.get("size",(0,0))
    return dict(state="idle",accepted=data.get("accepted",0),required=REQUIRED,
                coverage=data.get("coverage",0.),cells=data.get("cells",[False]*9),
                polygon=[],corners=0,hint="等待标定",width=width,height=height,stampNS=0,
                rmsPx=data.get("rmsPx"),holdoutPx=data.get("holdoutPx"),
                holdoutP95Px=data.get("holdoutP95Px"),holdoutViews=data.get("holdoutViews",0),
                trainingViews=data.get("trainingViews",0),calibrated=bool(record),
                source="local" if record else "bundle",sourceLabel="本机标定" if record else "随包参数",
                handEye=data.get("handEye"),camera=name)


def _atomic_json(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=None
    try:
        with tempfile.NamedTemporaryFile(mode="w",dir=path.parent,prefix="."+path.name,
                suffix=".tmp",encoding="utf-8",delete=False) as stream:
            tmp=Path(stream.name)
            json.dump(data,stream,ensure_ascii=False,allow_nan=False,separators=(",",":"))
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp,path)
    finally:
        if tmp is not None:tmp.unlink(missing_ok=True)


def _check_bundle(data):
    from .camera_fit import validate_profile,SPEC,SIZES
    json.dumps(data,allow_nan=False)
    if not isinstance(data,dict) or data.get("schema")!=1 or data.get("board")!=SPEC:
        raise ValueError("本机标定版本或标定板不同")
    for key in ("active","previous"):
        profiles=data.get(key)
        if profiles is None and key=="previous":continue
        if not isinstance(profiles,dict) or not set(profiles).issubset({"scene","wrist"}):
            raise ValueError("标定记录不完整")
        for name,record in profiles.items():
            validate_profile(record,name)
            if not np.isfinite([record[k] for k in ("rmsPx","holdoutPx","holdoutP95Px")]).all():
                raise ValueError("标定结果缺少独立检验")
            if record.get("trainingViews",0)<12 or record.get("holdoutViews",0)<3:
                raise ValueError("标定缺少独立视角")
            if "trainingNS" in record or "holdoutNS" in record:
                train,held=set(record["trainingNS"]),set(record["holdoutNS"])
                if (train&held or len(train)!=record["trainingViews"]
                        or len(held)!=record["holdoutViews"]):
                    raise ValueError("标定训练与留出曝光不独立")
    for key in ("tablePose","previousTable"):
        table=data.get(key)
        if table is None:continue
        P=np.asarray(table["boardToCameraMM"],float)
        inverse=np.asarray(table["cameraToBoardMM"],float)
        if (table.get("space") not in ("scene_native","scene_pipeline")
                or tuple(table["size"])!=SIZES[table["space"]]
                or not (P.shape==inverse.shape==(4,4))
                or not np.allclose(P@inverse,np.eye(4),atol=1.e-6)
                or not np.allclose(P[3],[0.,0.,0.,1.])
                or not np.allclose(P[:3,:3].T@P[:3,:3],np.eye(3),atol=1.e-6)
                or np.linalg.det(P[:3,:3])<=0. or P[2,3]<=0.
                or not 0<=table["holdoutPx"]<=1.3 or not 0<=table["holdoutP95Px"]<=2.3):
            raise ValueError("固定标板位姿记录无效")
    return data


def _frame_inputs(desktop,shot,name):
    """Read the original tracker frame. Never downsample a calibrated image twice."""
    from .camera_fit import SIZES
    frame=getattr(shot,name,None)
    if frame is None:return None
    mount=0
    if name=="wrist":
        registration=getattr(desktop.usb,"mount",None)
        if getattr(registration,"active",False):
            p=getattr(registration,"profile",0)
            if p in (1,2):mount=p
        space="wrist_pipeline"
        image=frame.image
    else:
        image=getattr(frame,"native_color",None)
        space="scene_native" if image is not None else "scene_pipeline"
        if image is None:image=frame.image
    w,h=SIZES[space]
    if (not isinstance(image,np.ndarray) or image.shape!=(h,w,3) or image.dtype!=np.uint8):
        raise ValueError(("腕部" if name=="wrist" else "全局")+"相机原图尺寸或色彩格式不符")
    return frame,image,space,mount


def _handeye(views,record,fixed):
    """Compare old and fitted hand-eye transforms without applying either one."""
    missing=dict(available=False,applied=False)
    if not fixed:return dict(missing,reason="手持板只标定内参，未调整手眼外参")
    valid=[v for v in views if v.q is not None]
    if len(valid)<6:return dict(missing,reason="缺少同步实测关节姿态")
    from .camera_fit import board_pose,handeye_diagnostic
    import wrist
    import model
    from transfer import OBS
    # Use an isolated FK workspace. Never reuse a control loop's mutable data.
    workspace=model.model.createData()
    tools=[];boards=[];train=[]
    for view in valid:
        if view.ns not in record["trainingNS"] and view.ns not in record["holdoutNS"]:continue
        pose,_=board_pose(view,np.asarray(record["K"]),np.asarray(record["D"]))
        q=np.deg2rad(view.q)+OBS
        model.pin.forwardKinematics(model.model,workspace,q)
        link=model.pin.updateFramePlacement(model.model,workspace,model.L7)
        tool=np.eye(4)
        tool[:3,:3]=link.rotation@model.RFG
        tool[:3,3]=link.translation*1000.+link.rotation@model.T0+[0.,0.,26.]+143.3*tool[:3,0]
        tools.append(tool)
        boards.append(pose)
        train.append(view.ns in record["trainingNS"])
    return handeye_diagnostic(tools,boards,train,wrist.A)


def _fixed_view(detector,recovery,image,ns,q,K,D,*,first=False):
    """Measure the current wrist board. No corner comes from an old pose."""
    from dataclasses import replace
    import cv2 as cv
    from .camera_fit import board_pose
    best=None
    reason="未检出标板，请保持纸张固定，检查反光和遮挡"
    for index,reader in enumerate((detector,recovery)):
        try:raw,_=reader.detect(image,ns,q=q)
        except cv.error:continue
        if raw is None:continue
        # The second detector can propose intersections adjacent to one
        # code. Require independently decoded markers plus the same
        # unmodified native-pixel saddle tests, coverage and pose checks.
        if index and raw.markers<7:continue
        rays=cv.undistortPoints(raw.xy.reshape(-1,1,2),K,D).reshape(-1,2)
        valid=np.isfinite(rays).all(axis=1)&(np.linalg.norm(rays,axis=1)<=.94)
        view=replace(raw,ids=raw.ids[valid],xy=raw.xy[valid])
        if best is not None and len(view.ids)<len(best.ids):continue
        best=view
        x,y=view.ids%8,view.ids//8
        regions=len(np.unique((x>=4).astype(int)+2*(y>=2)))
        needed=18 if first else 12
        if len(x)<needed:
            reason=f"可用角点 {len(x)}/{needed}，其余被遮挡或靠近成像边界"
            continue
        if ((first and (regions<3 or np.ptp(x)<5 or np.ptp(y)<3))
                or np.ptp(x)<3 or np.ptp(y)<2):
            reason="角点集中在一侧，等待分布更完整的画面"
            continue
        if index and min(np.bincount((x+y)%2,minlength=2))<5:
            reason="两组交点分布不均，等待更清晰的画面"
            continue
        try:matrix,error=board_pose(view,K,D)
        except (ValueError,cv.error):
            reason="当前板面姿态不确定，等待下一次曝光"
            continue
        if not np.isfinite(error) or error>=(2. if index else 4.):
            reason="标板边缘与角点不一致，请保持纸张平整并避开反光"
            continue
        return view,matrix,error,("opposite_checks" if index else "paired_markers"),""
    return best,None,None,None,reason


class CameraCalibration:
    """Single-worker acquisition on the host's live colour-frame stream.

    run() is blocking and belongs on the desktop's background worker.
    stop(), snapshot() and active() do not wait for an optical computation.
    """
    frame_interval_ns=100_000_000
    missing_timeout=6.

    def __init__(self,directory=None):
        from .camera_fit import SPEC
        self.directory=Path(directory) if directory is not None else Path.home()/"Library/Application Support/R1-7A/CameraCalibration"
        self.path=self.directory/"current.json"
        self._guard=threading.RLock()
        self._work=threading.Lock()
        self._stop=threading.Event()
        self._records={}
        self._bundle=dict(schema=1,board=SPEC,active={},previous=None,savedAt="")
        note=""
        if self.path.exists():
            try:self._bundle=_check_bundle(json.loads(self.path.read_text(encoding="utf-8")))
            except (OSError,ValueError,KeyError,TypeError,AttributeError,IndexError):
                note="本机参数无法读取，继续使用随包参数"
        self._status=self._idle("idle",note)

    def _idle(self,state,message):
        status=dict(state=state,running=False,mode="both",tour=False,progress=0.,message=message,
                    canRestore=self._bundle.get("previous") is not None,
                    savedAt=self._bundle.get("savedAt",""),
                    **{name:_camera_status(name,self._bundle["active"].get(name)) for name in ("scene","wrist")})
        table=self._bundle.get("tablePose")
        if table is not None:
            status["scene"].update(tablePose=deepcopy(table),sourceLabel="固定板位姿已保存",
                                   hint="固定板位置已记录，沿用现有全局内参")
        return status

    def active(self):
        with self._guard:return deepcopy(self._bundle["active"])

    def table_pose(self):
        with self._guard:return deepcopy(self._bundle.get("tablePose"))

    def observations(self,name="wrist"):
        with self._guard:return deepcopy(self._records.get(name,[]))

    def snapshot(self):
        with self._guard:return deepcopy(self._status)

    def stop(self):
        with self._guard:
            self._stop.set()
            if self._status["running"]:self._status["message"]="正在停止，保留原参数"
            return self.snapshot()

    def _publish(self,state,emit):
        with self._guard:self._status=deepcopy(state)
        if emit is not None:
            try:emit(cameraStatus=deepcopy(state))
            except (BrokenPipeError,OSError):pass

    def _save_current(self, bundle):
        _atomic_json(self.path,bundle)

    def restore(self):
        if not self._work.acquire(False):raise RuntimeError("正在标定，停止采集后才能回退")
        try:
            with self._guard:
                old=self._bundle.get("previous")
                if old is None:raise ValueError("没有可回退的标定")
                prior=dict(self._bundle,active=old,previous=None,
                           tablePose=self._bundle.get("previousTable"),previousTable=None,
                           savedAt=self._bundle.get("previousAt",""),previousAt="")
                self._save_current(_check_bundle(prior))
                self._bundle=prior
                self._status=self._idle("restored","已恢复上次参数" if old else "已恢复随包参数")
                return self.snapshot()
        finally:self._work.release()

    def run(self,desktop,emit=None,mode="both",*,fixed=False,tour=None):
        if mode not in ("scene","wrist","both"):raise ValueError("相机选择无效")
        if not self._work.acquire(False):raise RuntimeError("相机标定正在进行")
        try:
            with self._guard:
                self._stop.clear()
                self._records={}
                status=self._idle("collecting","请缓慢移动标定板，依次覆盖四周并改变倾角")
                status.update(mode=mode,running=True,tour=bool(tour is not None))
                if fixed or tour is not None:
                    status.update(fixed=True,tourStep=0,tourTotal=0,tourNote="",
                                  message="请将标定板平放固定，保持不动")
                channels=("scene","wrist") if mode=="both" else (mode,)
                for name in channels:
                    row=_camera_status(name)
                    row.update({k:status[name][k] for k in ("source","sourceLabel","calibrated")})
                    row.update(state="collecting",hint="等待本次采集的新画面")
                    status[name]=row
            try:
                if tour is not None or (fixed and mode=="scene"):
                    self._fixed(desktop,emit,status,channels,tour)
                else:
                    self._collect(desktop,emit,status,channels,fixed=fixed)
            except InterruptedError:
                status.update(state="cancelled",running=False,message="采集已停止，原参数未变")
            except (ValueError,RuntimeError,TypeError,ArithmeticError,AttributeError,OSError,KeyError,
                    IndexError,np.linalg.LinAlgError) as exc:
                if self._stop.is_set() or getattr(getattr(desktop,"cancel",None),"is_set",lambda:False)():
                    status.update(state="cancelled",running=False,message="采集已停止，原参数未变")
                else:status.update(state="failed",running=False,message=str(exc))
            except Exception as exc:
                status.update(state="failed",running=False,message=str(exc))
                for name in channels:status[name].update(state="failed",polygon=[])
                self._publish(status,emit)
                raise
            for name in channels:
                if status[name]["state"]!="failed":status[name]["state"]=status["state"]
                status[name]["polygon"]=[]
            self._publish(status,emit)
            return self.snapshot()
        finally:self._work.release()

    def _collect(self,desktop,emit,status,channels,*,fixed):
        import cv2 as cv
        from .camera_fit import Detector,ViewSet,coverage,fit_views,REQUIRED
        start=time.monotonic_ns()
        detectors={name:Detector() for name in channels}
        sets={name:ViewSet() for name in channels}
        models={}
        keys={}
        last={name:start for name in channels}
        received={name:start for name in channels}
        previous=0
        owner=getattr(desktop,"cam",None)

        def check():
            if self._stop.is_set() or any(getattr(getattr(desktop,key,None),"is_set",lambda:False)()
                                          for key in ("stop","cancel")):
                raise InterruptedError
            if owner is not None and getattr(desktop,"cam",owner) is not owner:
                raise ValueError("相机连接已变更，未写入")
        self._publish(status,emit)
        while len(models)<len(channels):
            check()
            shot=desktop.usb.latest
            cam=getattr(shot,"cam",None)
            now=time.monotonic_ns()
            if owner is not None and cam is not None and cam is not owner:
                raise ValueError("相机连接已变更，请重新采集")
            if owner is None and cam is not None:owner=cam
            changed=False
            for name in channels:
                check()
                if name in models:continue
                row=status[name]
                if (now-received[name])*1.e-9>self.missing_timeout:
                    raise ValueError(("全局" if name=="scene" else "腕部")+"相机没有新的彩色画面，未覆盖原参数")
                frame=getattr(shot,name,None)
                stamp=int(getattr(frame,"ns",0))
                if (frame is None or stamp<=last[name] or not 0<=now-stamp<360_000_000
                        or not 0<=getattr(frame,"age",0.)<.36):
                    if now-received[name]>400_000_000 and row["polygon"]:
                        row.update(polygon=[],corners=0,hint="等待新画面")
                        changed=True
                    continue
                received[name]=now
                if last[name]!=start and stamp-last[name]<self.frame_interval_ns:continue
                last[name]=stamp
                frame,image,space,mount=_frame_inputs(desktop,shot,name)
                key=(space,mount,getattr(frame,"generation",0))
                if name in keys and keys[name]!=key:
                    if key[0]!=keys[name][0] or key[2]!=keys[name][2]:
                        raise ValueError("采集期间画幅或视频源改变，未写入")
                    sets[name]=ViewSet()
                keys[name]=key
                q=None
                if fixed and name=="wrist" and getattr(frame,"wrist_pts",False):
                    trace=getattr(desktop,"display_effort",None)
                    q0=trace.pose_at(stamp) if trace is not None else None
                    if np.shape(q0)==(7,) and np.isfinite(q0).all():q=tuple(map(float,q0))
                try:v,hint=detectors[name].detect(image,stamp,q=q)
                except cv.error:v,hint=None,"暂未取得可用角点，请调整纸板位置"
                seq=sets[name]
                row.update(width=int(image.shape[1]),height=int(image.shape[0]),stampNS=stamp,
                           polygon=[],corners=0,space=space,mount=mount)
                accepted=False
                if v is not None:
                    row.update(polygon=np.clip(v.polygon,0.,1.).ravel().tolist(),corners=len(v.ids))
                    accepted,hint=seq.offer(v)
                cells,need=coverage(seq.views)
                row.update(accepted=len(seq.views),coverage=float(cells.mean()),cells=cells.tolist(),
                           hint=hint if v is None else need or hint)
                changed=True
                if not accepted or not seq.ready():continue
                check()
                row.update(state="fitting",hint="独立留出验证中")
                status.update(state="fitting",message=("全局" if name=="scene" else "腕部")+"相机正在拟合与验证")
                self._publish(status,emit)
                check()
                try:model=fit_views(seq.views,space,mount)
                except cv.error as exc:raise ValueError("拟合条件不足，原参数未变") from exc
                check()
                if name=="wrist":model["handEye"]=_handeye(seq.views,model,fixed)
                models[name]=model
                for k in ("rmsPx","holdoutPx","holdoutP95Px","trainingViews","holdoutViews","handEye"):
                    if k in model:row[k]=model[k]
                row.update(state="ready",polygon=[],hint="已通过留出验证")
                if len(models)<len(channels):
                    status.update(state="collecting",message="请继续为另一台相机移动标定板")
            status["progress"]=sum(1. if name in models else .96*min(1.,len(sets[name].views)/REQUIRED)
                                   for name in channels)/len(channels)
            if changed and now-previous>=85_000_000:
                self._publish(status,emit)
                previous=now
            if len(models)<len(channels):self._stop.wait(.012)
        check()
        with self._guard:
            self._records={name:[v.record() for v in seq.views] for name,seq in sets.items()}
        self._commit(models,status,check)

    def _commit(self,models,status,check,*,table=None):
        from .camera_fit import SPEC
        old=self.active()
        stamp=datetime.now(timezone.utc).isoformat(timespec="microseconds")
        for record in models.values():record["savedAt"]=stamp
        if table is not None:table["savedAt"]=stamp
        elif "scene" not in models:table=self._bundle.get("tablePose")
        bundle=dict(schema=1,board=SPEC,active={**old,**models},previous=old,
                    tablePose=table,previousTable=self._bundle.get("tablePose"),
                    savedAt=stamp,previousAt=self._bundle.get("savedAt",""))
        _check_bundle(bundle)
        archive=self.directory/"history"/(stamp.replace(":","-")+".json")
        _atomic_json(archive,dict(bundle,observations=self._records))
        with self._guard:
            check()
            self._save_current(bundle)
            self._bundle=bundle
        for name in models:
            status[name].update(calibrated=True,source="local",sourceLabel="本机标定",hint="已保存")
        status.update(state="saved",running=False,progress=1.,canRestore=True,savedAt=stamp,
                      message="内参和畸变已保存，手眼外参保持原值")

    def _prior(self,name,space,mount):
        from .camera_fit import SIZES
        w,h=SIZES[space]
        stored=self.active().get(name)
        if stored and stored["space"]==space and stored["mount"]==mount:
            return np.asarray(stored["K"]),np.asarray(stored["D"]),"local"
        data=load_raw()
        if name=="wrist":
            raw=data["wrist.json"]
            K=np.asarray(raw["K"],float)
            K[:2]*=w/640.
            return K,np.asarray(raw["D"],float),"bundle"
        f,x,y=data["global.json"]["params"][5:8]
        K=np.array([[f,0.,x],[0.,f,y],[0.,0.,1.]])
        K[:2]*=w/640.
        K[:2,2]+=.5*(w/640.-1.)
        return K,np.zeros(5),"bundle"

    def _fixed(self,desktop,emit,status,channels,tour):
        """Optical callback only. The host owns and sequences any motion."""
        import cv2 as cv
        from .camera_fit import Detector,ViewSet,coverage,fit_views,board_pose,table_pose,REQUIRED
        start=time.monotonic_ns()
        owner=getattr(desktop,"cam",None)
        last={k:start for k in channels}
        signatures={}
        detectors={k:Detector() for k in channels}
        recovery=Detector()
        recovery.detector=recovery.small
        sequence=ViewSet()
        table=None
        models={}

        def check():
            if self._stop.is_set() or any(getattr(getattr(desktop,k,None),"is_set",lambda:False)()
                                          for k in ("stop","cancel")):
                raise InterruptedError
            if owner is not None and getattr(desktop,"cam",None) is not owner:
                raise ValueError("相机连接已变更，未写入")

        def progress(step,total,note):
            check()
            status.update(tourStep=int(step),tourTotal=int(total),tourNote=str(note),message=str(note))
            self._publish(status,emit)
            check()

        def acquire(name,after,timeout,*,pose_at=None,first=False):
            stop=time.monotonic_ns()+int(timeout*1.e9)
            row=status[name]
            reason="等待新曝光"
            while time.monotonic_ns()<stop:
                check()
                shot=desktop.usb.latest
                if owner is not None and getattr(shot,"cam",None) is not owner:
                    self._stop.wait(.015)
                    continue
                frame=getattr(shot,name,None)
                ns=int(getattr(frame,"ns",0))
                if (ns<=max(after,last[name]) or not 0<=time.monotonic_ns()-ns<360_000_000
                        or not 0<=getattr(frame,"age",0.)<.36):
                    self._stop.wait(.012)
                    continue
                frame,image,space,mount=_frame_inputs(desktop,shot,name)
                key=(id(getattr(shot,"cam",None)),space,mount,getattr(frame,"generation",0))
                if name in signatures and signatures[name]!=key:
                    raise ValueError("相机、安装姿态或画幅在巡拍中发生变化，请重新标定")
                q=None
                if pose_at is not None:
                    actual=pose_at(ns)
                    if np.shape(actual)!=(7,) or not np.isfinite(actual).all():
                        reason="等待与曝光时间同步的实测关节"
                        self._stop.wait(.01)
                        continue
                    q=tuple(map(float,actual))
                last[name]=ns
                row.update(stampNS=ns,width=image.shape[1],height=image.shape[0],polygon=[],corners=0,
                           space=space,mount=mount)
                K,D,source=self._prior(name,space,mount)
                if name=="wrist":
                    view,matrix,error,method,hint=_fixed_view(
                        detectors[name],recovery,image,ns,q,K,D,first=first)
                else:
                    try:view,hint=detectors[name].detect(image,ns,q=q)
                    except cv.error:view,hint=None,"暂时无法提取角点"
                    method="scene_markers"
                check()
                if view is not None:
                    row.update(corners=len(view.ids),polygon=np.clip(view.polygon,0.,1.).ravel().tolist())
                    if name=="wrist" and matrix is None:
                        reason=hint
                    elif name=="scene" and len(view.ids)<20:
                        reason="全局相机需看清至少 20 个角点"
                    else:
                        try:
                            if name=="scene":matrix,error=board_pose(view,K,D)
                        except (ValueError,cv.error):
                            reason="请减少反光，保证板面清晰"
                        else:
                            signatures[name]=key
                            return view,dict(view.record(),size=list(view.size),space=space,
                                   mount=mount,K=K.tolist(),D=D.tolist(),source=source,method=method,
                                   initialBoardToCameraMM=matrix.tolist(),initialRmsPx=error)
                else:reason=hint if name=="wrist" else "全局画面暂未看清标板，请保持纸张固定"
                row["hint"]=reason
                self._publish(status,emit)
                self._stop.wait(.03)
            return None,dict(accepted=False,reason=reason)

        def take(after_ns,pose_at,timeout=2.,*,first=False):
            check()
            if not callable(pose_at):raise ValueError("腕部巡拍需要曝光同步关节读数")
            view,record=acquire("wrist",max(start,int(after_ns)),float(timeout),
                                pose_at=pose_at,first=first or not sequence.views)
            if view is None:return record
            accepted,_=sequence.offer(view)
            cells,_=coverage(sequence.views)
            row=status["wrist"]
            hint=("首帧定位完成，请保持标板不动" if accepted and len(sequence.views)==1 else
                  f"已采集 {len(sequence.views)} 个独立视角，请保持标板不动" if accepted else
                  "已重新定位，当前视角与已有样本相近")
            row.update(accepted=len(sequence.views),coverage=float(cells.mean()),cells=cells.tolist(),
                       hint=hint)
            record.update(accepted=accepted,reason="" if accepted else hint,
                          ready=sequence.ready(),hint=hint,coverage=float(cells.mean()),
                          sampleCount=len(sequence.views))
            if accepted:
                with self._guard:self._records.setdefault("wrist",[]).append(deepcopy(record))
            status["progress"]=.96*min(1.,len(sequence.views)/REQUIRED)
            self._publish(status,emit)
            check()
            return record

        take.progress=progress
        self._publish(status,emit)
        if "scene" in channels:
            scene=status["scene"]
            scene.update(required=6,hint="将标定板平放在桌面并保持固定")
            views=[]
            try:
                until=time.monotonic_ns()+3_500_000_000
                while len(views)<6:
                    left=max(0.,(until-time.monotonic_ns())*1.e-9)
                    view,r=acquire("scene",start if not views else views[-1].ns+70_000_000,left)
                    if view is None:raise ValueError("全局固定板未确认，"+r["reason"])
                    views.append(view)
                    with self._guard:self._records.setdefault("scene",[]).append(r)
                    cells,_=coverage(views)
                    scene.update(accepted=len(views),coverage=float(cells.mean()),cells=cells.tolist())
                    self._publish(status,emit)
                table=table_pose(views,np.asarray(r["K"]),np.asarray(r["D"]),r["space"])
                scene.update({k:table[k] for k in ("rmsPx","holdoutPx","holdoutP95Px","trainingViews","holdoutViews")})
                scene.update(state="ready",hint="已核对固定板位置，沿用现有内参",polygon=[],tablePose=table)
            except (ValueError,cv.error) as exc:
                scene.update(state="failed",hint=str(exc),polygon=[])
                if "wrist" not in channels:raise ValueError(str(exc)) from exc
            self._publish(status,emit)
        if "wrist" in channels:
            check()
            tour(take)
            check()
            if not sequence.ready():
                raise ValueError(coverage(sequence.views)[1] or "不同腕部姿态不足，保留原参数")
            status.update(state="fitting",message="正在验证独立视角和手眼一致性")
            row=status["wrist"]
            row.update(state="fitting",hint="正在拟合腕部相机")
            self._publish(status,emit)
            check()
            _,space,mount,_=signatures["wrist"]
            try:
                result=fit_views(sequence.views,space,mount)
                result["validRadius"]=min(.94,result["validRadius"])
                result["handEye"]=_handeye(sequence.views,result,True)
            except cv.error as exc:
                raise ValueError("腕部光学拟合异常，保留原参数") from exc
            models["wrist"]=result
            row.update({k:result[k] for k in ("rmsPx","holdoutPx","holdoutP95Px","trainingViews","holdoutViews","handEye")})
        check()
        self._commit(models,status,check,table=table)
        if table is not None:
            status["scene"].update(sourceLabel="固定板位姿已更新",hint="沿用现有全局内参")
            status["message"]="固定板位姿已保存，手眼外参未更改"
        elif "scene" in channels:
            status["message"]="腕部内参已保存，全局固定板未确认，原全局参数保持不变"


