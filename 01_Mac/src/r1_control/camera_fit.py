"""ChArUco intrinsics from colour frames. No controller, device or file access."""
from __future__ import annotations

from dataclasses import dataclass
import math

import cv2 as cv
import numpy as np


REQUIRED = 18
SPEC = dict(columns=9, rows=6, squareMM=28., markerMM=21.,
            dictionary="DICT_4X4_50", legacy=False)
SIZES = {"wrist_pipeline": (1920, 1080), "scene_native": (1280, 960),
         "scene_pipeline": (640, 480)}
CORNERS = np.array([[0., 0.], [252., 0.], [252., 168.], [0., 168.]], np.float32)
OBJECT = np.array([[28.*x, 28.*y, 0.] for y in range(1, 6)
                   for x in range(1, 9)], dtype=np.float32)


def board():
    ar = cv.aruco
    return ar.CharucoBoard((9, 6), 28., 21., ar.getPredefinedDictionary(ar.DICT_4X4_50))


@dataclass(frozen=True)
class View:
    ns: int
    size: tuple
    ids: np.ndarray
    xy: np.ndarray
    polygon: np.ndarray
    feature: np.ndarray
    q: tuple | None = None
    markers: int = 0

    def record(self):
        return dict(stampNS=self.ns, ids=self.ids.tolist(), corners=self.xy.round(4).tolist(),
                    polygon=self.polygon.tolist(), feature=self.feature.tolist(), qDeg=self.q,
                    markers=self.markers,objectMM=OBJECT[self.ids].tolist())


def _project(H, xy):
    return cv.perspectiveTransform(np.asarray(xy, np.float64).reshape(1,-1,2), H)[0]


def initial_K(size):
    w,h=size
    f=w*(.39 if w/h>1.6 else .80)
    return np.array([[f,0.,w*.5],[0.,f,h*.5],[0.,0.,1.]])


def _shape(H, size):
    quad = _project(H, CORNERS)
    if not np.isfinite(quad).all() or not cv.isContourConvex(quad.astype("f")):
        return None
    q=quad/size
    if np.any(q<-.55) or np.any(q>1.55):
        return None
    area=cv.contourArea(q.astype("f"),oriented=True)
    if not .022<area<1.35:return None
    x,y,_=np.linalg.solve(initial_K(size),H).T
    normal=np.cross(x,y)
    normal/=max(np.linalg.norm(normal),1.e-12)
    if normal[2]<.22:return None
    mid=_project(H,[[126.,84.]])[0]/size
    angle=math.atan2(x[1],x[0])
    return q, np.r_[mid,.5*math.log(area),normal[:2],angle]


def _contrast(gray,xy,obj,H):
    # The black and white squares meet in opposing quadrants. A highlight
    # through the corner erases this signature even when IDs remain legible.
    # The marker starts 3.5 mm inside each white cell. Sampling farther
    # inward would mistake the marker's black border for a glare defect.
    offsets=np.array([[-2.,-2.],[2.,-2.],[2.,2.],[-2.,2.]])
    pixels=_project(H,obj[:,None,:]+offsets).reshape(-1,4,2)
    pixels+= (xy-_project(H,obj))[:,None,:]
    sample=cv.remap(gray,pixels.astype("f"),None,cv.INTER_LINEAR,
                    borderMode=cv.BORDER_REPLICATE).astype(float)
    a,b=sample[:,::2],sample[:,1::2]
    return np.maximum(a.min(1)-b.max(1),b.min(1)-a.max(1))>24.


class Detector:
    """Identify IDs on a bounded image, then localise in the native pixels."""
    def __init__(self):
        ar=cv.aruco
        params=ar.CharucoParameters()
        params.minMarkers=2
        self.detector=ar.CharucoDetector(board(),params)
        small=ar.CharucoParameters()
        small.minMarkers=1
        self.small=ar.CharucoDetector(board(),small)

    def detect(self,image,ns,*,q=None):
        if (not isinstance(image,np.ndarray) or image.ndim!=3 or image.shape[2]!=3
                or image.dtype!=np.uint8 or not ns>0):
            return None,"等待原始彩色画面"
        h,w=image.shape[:2]
        if (w,h) not in SIZES.values():return None,"相机分辨率不匹配"
        gray=cv.cvtColor(image,cv.COLOR_BGR2GRAY)
        if w>1440:
            work=cv.resize(gray,(1440,810),interpolation=cv.INTER_AREA)
        else:work=gray
        xy,ids,markers,labels=self.detector.detectBoard(work)
        # At VGA resolution a tabletop marker can be only ten pixels wide.
        # A single decoded neighbour may propose a checker intersection.
        # Refine and check both checker polarities on the original pixels.
        if w==640 and (xy is None or len(xy)<20):
            sharp=cv.addWeighted(gray,1.65,cv.GaussianBlur(gray,(5,5),.9),-.65,0.)
            extra=self.small.detectBoard(sharp)
            if (extra[0] is not None and extra[3] is not None and len(extra[3])>=7
                    and len(extra[0])>max(18,0 if xy is None else len(xy))):
                xy,ids,markers,labels=extra
        if xy is None or labels is None or len(labels)<5 or len(xy)<12:
            return None,"请把标定板正面朝向镜头，移近并避开反光"
        ids=ids.reshape(-1).astype(np.int32)
        xy=xy.reshape(-1,2).astype(np.float32)
        if (len(set(ids))!=len(ids) or ids.min()<0 or ids.max()>=len(OBJECT)
                or not np.isfinite(xy).all()):
            return None,"请只展示一块同版标定板"
        if work is not gray:xy=(xy+.5)*np.float32(w/work.shape[1])-.5
        good=np.all((xy>8)&(xy<np.array([w,h])-9),axis=1)
        xy,ids=xy[good],ids[good]
        if len(xy)<12:return None,"请将更多方格移入画面"
        obj=OBJECT[ids,:2]
        H,_=cv.findHomography(obj,xy,cv.RANSAC,max(3.,w*.003))
        if H is None:return None,"请减小倾斜或反光"
        guess=_shape(H,(w,h))
        if guess is None:return None,"请让标定板占据画面的约三分之一到三分之二"
        pitch=np.linalg.norm(_project(H,[[126.,84.]])-_project(H,[[154.,84.]]))
        if pitch<13.:return None,"请把标定板移近"
        radius=int(np.clip(round(.12*pitch),2,5))
        sub=xy.copy()
        cv.cornerSubPix(gray,sub,(radius,radius),(-1,-1),
                        (cv.TERM_CRITERIA_EPS+cv.TERM_CRITERIA_COUNT,20,.015))
        good=(_contrast(gray,sub,obj,H) & (np.linalg.norm(sub-xy,axis=1)<radius)
              & (np.linalg.norm(_project(H,obj)-sub,axis=1)<max(6.,.28*pitch)))
        ids,sub,obj=ids[good],sub[good],obj[good]
        if (len(ids)<12 or np.ptp(obj[:,0])<84. or np.ptp(obj[:,1])<56.
                or cv.contourArea(cv.convexHull(obj))<6800.):
            return None,"角点过少，请展平纸张、避开反光和遮挡"
        H,_=cv.findHomography(obj,sub,0)
        estimate=_shape(H,(w,h)) if H is not None else None
        if estimate is None:return None,"请让标定板完整入镜"
        quad,feature=estimate
        return View(int(ns),(w,h),ids,sub,quad,feature,q,len(labels)),""


def coverage(views):
    cells=np.zeros(9,bool)
    if not views:return cells,"请将标定板正面放入画面"
    xy=np.vstack([v.xy/v.size for v in views])
    ij=np.clip((3*xy).astype(int),0,2)
    cells=np.bincount(3*ij[:,1]+ij[:,0],minlength=9)>=3
    feats=np.array([v.feature for v in views])
    lo,hi=xy.min(0),xy.max(0)
    miss=[(lo[0]-.22,"左侧"),(.78-hi[0],"右侧"),(lo[1]-.24,"上方"),(.76-hi[1],"下方")]
    if len(views)<3:return cells,"保持纸板平整，缓慢移动并改变倾角"
    if max(miss)[0]>0.:
        return cells,"请把标定板移到画面"+max(miss)[1]
    if cells.sum()<7:
        places=("左上","上方","右上","左侧","中部","右侧","左下","下方","右下")
        return cells,"请让方格覆盖画面"+places[next(i for i,x in enumerate(cells) if not x)]
    spans=np.ptp(feats,axis=0)
    if spans[0]<.23 or spans[1]<.20:
        return cells,"请把标定板左右和上下平移"
    if spans[2]<.24:return cells,"请改变标定板与镜头的距离"
    if spans[3]<.24:return cells,"向左、向右转动纸板约 15°"
    if spans[4]<.24:return cells,"向上、向下倾斜纸板约 15°"
    return cells,""


class ViewSet:
    def __init__(self):
        self.views=[]
        self.last=0

    def offer(self,v):
        if v.ns<=self.last:return False,"等待下一帧"
        self.last=v.ns
        if self.views:
            if v.size!=self.views[0].size:raise ValueError("输入分辨率已改变，未写入")
            if v.ns-self.views[-1].ns<180_000_000:return False,"缓慢移动标定板"
            a=np.array([z.feature for z in self.views])
            delta=a-v.feature
            delta[:,5]=(delta[:,5]+np.pi)%(2*np.pi)-np.pi
            distance=np.sum((delta/[.075,.085,.145,.15,.15,.24])**2,axis=1)
            if distance.min()<1.:
                return False,coverage(self.views)[1] or "此视角已采集，请改变位置或倾角"
        if len(self.views)>=54:
            # Once full, replace the most redundant pose by the new angle.
            far=np.linalg.norm((a[:,None,:5]-a[None,:,:5])/[.10,.10,.18,.20,.20],axis=2)
            np.fill_diagonal(far,np.inf)
            del self.views[int(np.argmin(far.min(axis=1)))]
        self.views.append(v)
        return True,coverage(self.views)[1] or "已采集，请换一个角度"

    def ready(self):
        return len(self.views)>=REQUIRED and not coverage(self.views)[1]


def _calibrate(views):
    obj=[OBJECT[v.ids].copy() for v in views]
    xy=[v.xy.astype("f") for v in views]
    size=views[0].size
    flags=cv.CALIB_USE_INTRINSIC_GUESS|cv.CALIB_FIX_K3|cv.CALIB_USE_LU
    result=cv.calibrateCameraExtended(obj,xy,size,initial_K(size),np.zeros(5),flags=flags,
        criteria=(cv.TERM_CRITERIA_EPS|cv.TERM_CRITERIA_COUNT,55,1.e-9))
    rms,K,D,r,t,std,_,per=result
    errors=[]
    for x,y,a,b in zip(obj,xy,r,t):
        p=cv.projectPoints(x,a,b,K,D)[0].reshape(-1,2)
        errors.append(np.linalg.norm(y-p,axis=1))
    return rms,K,D.ravel(),std.ravel(),per.ravel(),errors,r,t


def _validate(v,K,D):
    # Pose is solved on one interleaved set. Only the other set is scored,
    # then swap sets. No point is graded using its own PnP residual.
    errors=[]
    checker=(v.ids//8 + v.ids%8)%2
    for parity in [0,1]:
        keep=checker==parity
        if min(int(keep.sum()),int((~keep).sum()))<5:
            raise ValueError("留出视角角点不足，请补拍清晰画面")
        obj,xy=OBJECT[v.ids],v.xy
        ok,r,t=cv.solvePnP(obj[keep],xy[keep],K,D,flags=cv.SOLVEPNP_ITERATIVE)
        if not ok or t[2,0]<=0:raise ValueError("留出姿态求解失败")
        p=cv.projectPoints(obj[~keep],r,t,K,D)[0].reshape(-1,2)
        errors.extend(np.linalg.norm(p-xy[~keep],axis=1))
    return np.asarray(errors)


def validate_profile(p,name):
    space=p["space"]
    if (space not in SIZES or not space.startswith(name+"_")
            or tuple(p["size"])!=SIZES[space] or p["mount"] not in (0,1,2)
            or (name=="scene" and p["mount"]!=0)):
        raise ValueError("相机坐标口径不符")
    K=np.asarray(p["K"],float)
    D=np.asarray(p["D"],float)
    w,h=SIZES[space]
    if (K.shape!=(3,3) or D.shape!=(5,) or not np.isfinite(K).all() or not np.isfinite(D).all()
            or not np.allclose(K[2],[0.,0.,1.]) or abs(K[0,1])+abs(K[1,0])>1.e-6
            or not .23*w<K[0,0]<2.6*w or not .23*w<K[1,1]<2.6*w
            or not .82<K[0,0]/K[1,1]<1.22 or not .2*w<K[0,2]<.8*w or not .2*h<K[1,2]<.8*h
            or np.max(abs(D[2:4]))>.10 or np.max(abs(D))>3.):
        raise ValueError("内参或畸变异常，未覆盖原参数")
    limit=float(p["validRadius"])
    if not .10<limit<4.:raise ValueError("有效成像范围不可信")
    r=np.linspace(0.,limit,100)
    scale=1.+3*D[0]*r**2+5*D[1]*r**4+7*D[4]*r**6
    if np.min(scale)<.12:raise ValueError("边缘畸变拟合折返，请补充四周视角")


def fit_views(views,space,mount=0):
    if len(views)<REQUIRED:raise ValueError("请继续采集不同姿态")
    if (len({v.ns for v in views})!=len(views) or any(
            v.size!=SIZES[space] for v in views)):
        raise ValueError("重复曝光或分辨率不一致")
    hold=[v for i,v in enumerate(views) if i%5==3]
    training=[v for i,v in enumerate(views) if i%5!=3]
    if coverage(views)[1]:raise ValueError(coverage(views)[1])
    train=training
    scale=max(1.,views[0].size[0]/1280.)
    for _ in range(3):
        rms,K,D,std,per,errors,r,t=_calibrate(train)
        mid=np.median(per)
        high=max(.55*scale,mid+4.*1.4826*np.median(abs(per-mid)))
        cleaned=[]
        for v,err,score in zip(train,errors,per):
            if score>high:continue
            m=np.median(err)
            valid=err<=max(.75*scale,m+4.*1.4826*np.median(abs(err-m)))
            if valid.sum()>=12:
                cleaned.append(View(v.ns,v.size,v.ids[valid],v.xy[valid],v.polygon,v.feature,v.q))
        if len(cleaned)<max(12,.70*len(training)):raise ValueError("清晰训练姿态不足，请减少反光或运动模糊")
        if sum(len(v.ids) for v in train)==sum(len(v.ids) for v in cleaned):break
        train=cleaned
    rms,K,D,std,per,errors,r,t=_calibrate(train)
    if not np.isfinite(std[:4]).all() or not np.isfinite(rms):
        raise ValueError("内参求解不稳定")
    if np.max(std[:2]/K.diagonal()[:2])>.08 or np.max(std[2:4]/views[0].size)>.055:
        raise ValueError("焦距或主点约束不足，请增加倾斜和边缘视角")
    rays=[]
    normals=[]
    for v,rv,tv in zip(train,r,t):
        rotation=cv.Rodrigues(rv)[0]
        pts=OBJECT[v.ids]@rotation.T+tv.reshape(3)
        if pts[:,2].min()<=0:raise ValueError("姿态解无效")
        rays.extend(np.linalg.norm(pts[:,:2],axis=1)/pts[:,2])
        normals.append(rotation[:2,2])
    if np.linalg.svd(np.asarray(normals)-np.mean(normals,axis=0),compute_uv=False)[-1]<.22:
        raise ValueError("请围绕不同轴倾斜标定板")
    limit=float(np.percentile(rays,99))
    model=dict(K=K.tolist(),D=D.tolist(),space=space,size=list(views[0].size),
               mount=int(mount),validRadius=limit)
    validate_profile(model,space.split("_")[0])
    scores=[_validate(v,K,D) for v in hold]
    err=np.concatenate(scores)
    hold_rms=float(np.sqrt(np.mean(err**2)))
    hp95=float(np.percentile(err,95))
    if (not np.isfinite(err).all() or rms>.85*scale or hold_rms>1.*scale or hp95>1.8*scale
            or max(float(np.sqrt(np.mean(x**2))) for x in scores)>1.5*scale):
        raise ValueError("独立留出误差过大，请增加不同姿态并保持纸板平整")
    cells,_=coverage(views)
    model.update(rmsPx=float(rms),holdoutPx=hold_rms,holdoutP95Px=hp95,
                 holdoutViews=len(hold),trainingViews=len(train),accepted=len(views),
                 cells=cells.tolist(),coverage=float(cells.mean()),stdPx=std[:4].tolist(),
                 rejectedViews=len(training)-len(train),
                 rejectedCorners=sum(len(v.ids) for v in training)-sum(len(v.ids) for v in train),
                 trainingNS=[v.ns for v in train],holdoutNS=[v.ns for v in hold])
    return model



def board_pose(view,K,D):
    """Metric board-to-camera transform, based on measured corners only."""
    obj=OBJECT[view.ids].copy()
    ok,r,t=cv.solvePnP(obj,view.xy,K,D,flags=cv.SOLVEPNP_ITERATIVE)
    if not ok:raise ValueError("标定板位姿不确定")
    P=np.eye(4)
    P[:3,:3]=cv.Rodrigues(r)[0]
    P[:3,3]=t.ravel()
    z=(obj@P[:3,:3].T+P[:3,3])[:,2]
    if not np.isfinite(P).all() or z.min()<=0 or P[2,2]<.15:
        raise ValueError("标定板位姿或朝向不可靠")
    err=np.linalg.norm(cv.projectPoints(obj,r,t,K,D)[0].reshape(-1,2)-view.xy,axis=1)
    return P,float(np.sqrt(np.mean(err**2)))


def table_pose(views,K,D,space):
    """Static scene, one plane. No changes to intrinsics or the robot base."""
    if len(views)<6 or len({v.ns for v in views})!=len(views):
        raise ValueError("需要至少六次不同曝光")
    if any(len(v.ids)<20 or v.size!=SIZES[space] for v in views):
        raise ValueError("请让全局相机看清至少 20 个角点")
    poses=np.array([board_pose(v,K,D)[0] for v in views])
    centers=(poses@np.array([126.,84.,0.,1.]))[:,:3]
    dis=np.linalg.norm(centers-np.median(centers,axis=0),axis=1)
    axes=poses[:,:3,2]
    normal=np.median(axes,axis=0)
    normal/=max(np.linalg.norm(normal),1.e-12)
    angular=np.rad2deg(np.arccos(np.clip(axes@normal,-1.,1.)))
    if dis.max()>5. or angular.max()>1.8:
        raise ValueError("桌面标定板位置不稳定，请将整张纸固定并展平")
    # Only the first four exposures determine the pose; evaluate the
    # remaining distinct exposures at this frozen transform.
    fused=View(views[0].ns,views[0].size,
            np.concatenate([v.ids for v in views[:4]]),np.concatenate([v.xy for v in views[:4]]),
            views[0].polygon,views[0].feature)
    P,rms=board_pose(fused,K,D)
    err=np.concatenate([np.linalg.norm(cv.projectPoints(OBJECT[v.ids],cv.Rodrigues(P[:3,:3])[0],
                        P[:3,3],K,D)[0].reshape(-1,2)-v.xy,axis=1) for v in views[4:]])
    test=float(np.sqrt(np.mean(err**2)))
    p95=float(np.percentile(err,95))
    if not np.isfinite([rms,test,p95]).all() or rms>1.1 or test>1.3 or p95>2.3:
        raise ValueError("固定板重投影偏差过大，未更新全局位姿")
    return dict(space=space,size=list(views[0].size),K=K.tolist(),D=D.tolist(),
            boardToCameraMM=P.tolist(),cameraToBoardMM=np.linalg.inv(P).tolist(),
            centerCameraMM=(P@np.array([126.,84.,0.,1.]))[:3].tolist(),
            rmsPx=rms,holdoutPx=test,holdoutP95Px=p95,
            holdoutViews=len(views)-4,trainingViews=4,
            positionP95MM=float(np.percentile(dis,95)),
            normalP95Deg=float(np.percentile(angular,95)),accepted=len(views),
            frame="board origin at upper left, X right Y down, mm",applied=False)


def _rotation_deg(R):
    return np.rad2deg(np.arccos(np.clip((np.trace(R,axis1=-2,axis2=-1)-1.)*.5,-1.,1.)))


def _solve_handeye(tools,boards):
    r,t=cv.calibrateHandEye(list(tools[:,:3,:3]),list(tools[:,:3,3]),
                             list(boards[:,:3,:3]),list(boards[:,:3,3]),
                             method=cv.CALIB_HAND_EYE_PARK)
    if (not np.isfinite(r).all() or not np.isfinite(t).all() or
            abs(np.linalg.det(r)-1.)>1.e-5 or np.linalg.norm(t)>500.):
        raise ValueError("手眼姿态约束不足")
    A=np.eye(4)
    A[:3,:3]=r
    A[:3,3]=t.ravel()
    return A


def _stationary_residual(tools,boards,A,train):
    values=tools@A@boards
    ref=values[train]
    u,_,v=np.linalg.svd(ref[:,:3,:3].mean(0))
    R=u@np.diag([1.,1.,np.linalg.det(u@v)])@v
    center=(values@np.array([126.,84.,0.,1.]))[:,:3]
    error=np.linalg.norm(center-np.median(center[train],axis=0),axis=1)
    angle=_rotation_deg(values[:,:3,:3]@R.T)
    return dict(trainingMedianMM=float(np.median(error[train])),
                centerP95MM=float(np.percentile(error[~train],95)),
                rotationP95Deg=float(np.percentile(angle[~train],95)))


def handeye_diagnostic(tools,boards,train,old):
    """Hold whole poses out. Never save a candidate as a control transform."""
    tools,boards,train=np.asarray(tools),np.asarray(boards),np.asarray(train,bool)
    out=dict(available=False,applied=False,views=len(tools),trainingViews=int(train.sum()),
             holdoutViews=int((~train).sum()))
    if train.sum()<8 or (~train).sum()<3:
        return dict(out,reason="手眼诊断缺少同步训练与留出姿态")
    prior=_stationary_residual(tools,boards,old,train)
    out.update(prior=prior)
    t,b=tools[train],boards[train]
    # A single wrist-rotation axis cannot constrain all hand-eye DOF.
    rel=np.array([cv.Rodrigues(R@t[0,:3,:3].T)[0].ravel() for R in t[:,:3,:3]])
    ds=np.linalg.svd(rel-rel.mean(axis=0),compute_uv=False)
    if ds[1]<.12 or np.linalg.norm(rel,axis=1).max()<.16:
        return dict(out,reason="手眼诊断需要围绕两个独立轴的姿态变化")
    try:
        A=_solve_handeye(t,b)
        score=_stationary_residual(tools,boards,A,train)
        trials=[]
        for j in range(len(t)):
            keep=np.arange(len(t))!=j
            trials.append(_solve_handeye(t[keep],b[keep]))
        trials=np.array(trials)
        pos=float(np.percentile(np.linalg.norm(trials[:,:3,3]-A[:3,3],axis=1),95))
        angle=float(np.percentile(_rotation_deg(trials[:,:3,:3]@A[:3,:3].T),95))
    except (cv.error,ValueError,np.linalg.LinAlgError):
        return dict(out,reason="手眼候选退化，保留原外参")
    stable=(pos<=3. and angle<=1.5 and score["centerP95MM"]<=4. and score["rotationP95Deg"]<=2.)
    return dict(out,available=True,stable=stable,candidateToolFromWristMM=A.tolist(),
                candidate=score,leaveOneOutP95MM=pos,leaveOneOutP95Deg=angle,
                reason=("固定板手眼候选通过诊断，未写入运行外参" if stable else
                        "手眼候选留出残差或不确定度较大，保留原外参"))


