"""No cameras or control I/O. Rasterised board, independent synthetic optics, fake timestamps."""
from dataclasses import replace
import json
from pathlib import Path
from types import SimpleNamespace as NS

import cv2 as cv
import numpy as np
import pytest

from r1_control import camera_calibration as service
from r1_control import camera_fit as fit


def lens(space):
    w,h=fit.SIZES[space]
    f=w*(.38 if "wrist" in space else .80)
    return np.array([[f,0.,.49*w],[0.,1.01*f,.512*h],[0.,0.,1.]]),np.array([-.06,.013,.001,-.001,0.])


def view(i,space="scene_pipeline",noise=.065):
    w,h=size=fit.SIZES[space]
    K,D=lens(space)
    rng=np.random.default_rng(i+140)
    u,v=(.29,.50,.71)[i%3],(.32,.52,.70)[(i//3)%3]
    if i%9==0:u,v=.50,.50
    f=K[0,0]
    depth=252.*f/(w*rng.uniform(.30,.47))
    angle=rng.uniform(-.38,.38,3)
    R=cv.Rodrigues(angle)[0]
    center=np.linalg.solve(K,[u*w,v*h,1.])*depth
    t=center-R@np.array([126.,84.,0.])
    xy=cv.projectPoints(fit.OBJECT,angle,t,K,D)[0].reshape(-1,2)
    xy+=rng.normal(0.,noise,xy.shape)
    ids=np.flatnonzero(np.all((xy>5)&(xy<np.array(size)-5),axis=1)).astype(np.int32)
    H=cv.findHomography(fit.OBJECT[ids,:2],xy[ids])[0]
    polygon,feature=fit._shape(H,size)
    return fit.View((i+1)*300_000_000,size,ids,xy[ids],polygon,feature,markers=27)


def visual(size,glare=False,clipped=False):
    w,h=size
    frame=np.full((h,w),156,np.uint8)
    bw=round(w*.55);bh=round(bw*2/3)
    im=fit.board().generateImage((bw,bh))
    x,y=(w-bw)//2,(h-bh)//2
    frame[y:y+bh,x:x+bw]=im
    if glare:cv.ellipse(frame,(w//2,h//2),(w//24,h//9),21,0,360,255,-1)
    if clipped:frame[:y+bh//3,:x+bw//3]=140
    return cv.cvtColor(frame,cv.COLOR_GRAY2BGR)


@pytest.mark.parametrize("space",list(fit.SIZES))
@pytest.mark.parametrize("issue",["normal","glare","clipped"])
def test_dictionary_layout_and_partial_occlusion(space,issue):
    im=visual(fit.SIZES[space],issue=="glare",issue=="clipped")
    r,msg=fit.Detector().detect(im,100)
    assert r is not None,msg
    assert len(r.ids)>18 and r.markers>12
    assert r.polygon.shape==(4,2) and np.all(r.polygon>=0) and np.all(r.polygon<=1)
    if issue=="normal":assert len(r.ids)==40 and r.markers==27
    assert np.max(r.xy[:,0])>im.shape[1]*.7


def test_flat_or_unrelated_board_and_blank_do_not_count():
    im=np.full((480,640,3),128,np.uint8)
    obj=fit.Detector()
    assert obj.detect(im,1)[0] is None
    assert obj.detect(im[20:360],2)[0] is None
    wrong=cv.aruco.CharucoBoard((9,6),28.,21.,cv.aruco.getPredefinedDictionary(cv.aruco.DICT_5X5_100))
    im[90:390,95:545]=wrong.generateImage((450,300))[...,None]
    assert obj.detect(im,3)[0] is None


def test_no_repeated_pose_or_repeated_exposure_or_mixed_resolution():
    samples=fit.ViewSet()
    v=view(0)
    assert samples.offer(v)[0]
    assert not samples.offer(v)[0]
    assert not samples.offer(replace(v,ns=v.ns+300_000_000))[0]
    assert not samples.offer(replace(view(2),ns=v.ns))[0]
    with pytest.raises(ValueError):samples.offer(view(4,"scene_native"))
    assert len(samples.views)==1 and not samples.ready()


@pytest.mark.parametrize("space",list(fit.SIZES))
def test_full_pose_holdout_and_outlier_removal(space):
    obs=[view(i,space) for i in range(23)]
    bad=obs[2].xy.copy()
    bad[:7]+=[38.,-24.]
    obs[2]=replace(obs[2],xy=bad)
    result=fit.fit_views(obs,space)
    assert result["holdoutViews"]==4 and result["rejectedCorners"]>=7
    assert not set(result["trainingNS"])&set(result["holdoutNS"])
    assert result["holdoutPx"]<.28
    K,D=lens(space)
    np.testing.assert_allclose(np.array(result["K"]).diagonal(),K.diagonal(),rtol=.015)


def test_holdout_corruption_is_not_silently_retrained():
    views=[view(i) for i in range(23)]
    bad=views[3].xy.copy()
    bad[::2]+=4.
    views[3]=replace(views[3],xy=bad)
    with pytest.raises(ValueError,match="留出"):fit.fit_views(views,"scene_pipeline")


def test_static_board_does_not_supply_diverse_intrinsics_and_cannot_move():
    first=view(0)
    frames=[replace(first,ns=(j+1)*300_000_000) for j in range(18)]
    with pytest.raises(ValueError):fit.fit_views(frames,"scene_pipeline")
    K,D=lens("scene_pipeline")
    result=fit.table_pose(frames[:6],K,D,"scene_pipeline")
    np.testing.assert_allclose(np.array(result["boardToCameraMM"])@np.array(result["cameraToBoardMM"]),np.eye(4),atol=1.e-7)
    assert result["holdoutPx"]<.20 and not result["applied"]
    frames[5]=view(5)
    with pytest.raises(ValueError):fit.table_pose(frames[:6],K,D,"scene_pipeline")


def test_handeye_independent_poses_and_single_axis_degeneracy():
    arm=[];boards=[]
    def rigid(rv,pos):
        m=np.eye(4)
        m[:3,:3]=cv.Rodrigues(np.asarray(rv,float))[0]
        m[:3,3]=pos
        return m
    A=rigid([.35,-.12,.28],[30.,10.,50.])
    board=rigid([.4,.3,.1],[50.,-70.,510.])
    rng=np.random.default_rng(2201)
    for i in range(20):
        M=rigid(rng.uniform(-.45,.45,3),rng.uniform(-80.,80.,3))
        arm.append(M);boards.append(np.linalg.inv(M@A)@board)
    train=np.arange(20)%5!=3
    summary=fit.handeye_diagnostic(arm,boards,train,np.eye(4))
    assert summary["available"] and summary["stable"] and not summary["applied"]
    np.testing.assert_allclose(summary["candidateToolFromWristMM"],A,atol=1.e-6)
    assert summary["candidate"]["centerP95MM"]<1.e-5
    assert not fit.handeye_diagnostic([arm[0]]*20,boards,train,A)["available"]


class Sequence:
    """Only a latest image property; the calibration must not invoke an arm."""
    def __init__(self,space="scene_pipeline",wrong=False,static=False):
        self.n=0
        self.clock=1_000_000_000
        self.space=space
        self.cam=object()
        self.usb=self
        self.mount=NS(active=False)
        self.static=static
        self.wrong=wrong
        self.series=[]

    @property
    def latest(self):
        self.n+=1
        self.clock+=250_000_000
        item=NS(scene=None,wrist=None,cam=self.cam)
        for name,space in [(self.space.split("_")[0],self.space)]:
            w,h=fit.SIZES[space]
            img=np.zeros((h-(1 if self.wrong else 0),w,3),np.uint8)
            img[0,0,0]=0 if self.static else self.n-1
            setattr(item,name,NS(image=img,ns=self.clock,age=.01,generation=1,wrist_pts=True))
        return item

    def bind(self,monkeypatch):
        monkeypatch.setattr(service,"time",NS(monotonic_ns=lambda:self.clock))
        def detect(detector,image,ns,*,q=None):
            return replace(view(int(image[0,0,0]),self.space),ns=ns,q=q),""
        monkeypatch.setattr(fit.Detector,"detect",detect)


def test_manual_save_restart_recover_and_cancel_do_not_replace_old(tmp_path,monkeypatch):
    camera=Sequence()
    camera.bind(monkeypatch)
    run=service.CameraCalibration(tmp_path)
    events=[]
    state=run.run(camera,lambda **k:events.append(k["cameraStatus"]),"scene")
    assert state["state"]=="saved" and events[-1]==state
    assert events[0]["running"] and events[0]["scene"]["accepted"]==0
    assert len(run.observations("scene"))>=18
    original=run.path.read_bytes()
    active=run.active()
    copy=service.CameraCalibration(tmp_path)
    assert copy.active()==active
    invalid=Sequence(wrong=True)
    invalid.bind(monkeypatch)
    assert run.run(invalid,mode="scene")["state"]=="failed"
    assert run.path.read_bytes()==original
    stopped=Sequence(static=True)
    stopped.bind(monkeypatch)
    def stop(cameraStatus):
        if stopped.n>=2 and cameraStatus["running"]:run.stop()
    state=run.run(stopped,stop,"scene")
    assert state["state"]=="cancelled"
    assert run.path.read_bytes()==original and run.active()==active
    assert run.restore()["state"]=="restored" and not run.active()
    assert service.CameraCalibration(tmp_path).active()=={}


def test_fixed_scene_only_updates_table_not_intrinsics(tmp_path,monkeypatch):
    desk=Sequence(static=True)
    desk.bind(monkeypatch)
    result=service.CameraCalibration(tmp_path)
    monkeypatch.setattr(result,"_prior",lambda *a:(*lens("scene_pipeline"),"bundle"))
    status=result.run(desk,mode="scene",fixed=True)
    assert status["state"]=="saved" and not result.active()
    assert result.table_pose()["holdoutViews"]>=2
    assert not result.table_pose()["applied"]
    result.restore()
    assert result.table_pose() is None


def test_tour_callback_one_measurement_per_settled_pose(tmp_path,monkeypatch):
    desk=Sequence("wrist_pipeline")
    desk.bind(monkeypatch)
    job=service.CameraCalibration(tmp_path)
    monkeypatch.setattr(job,"_prior",lambda *a:(*lens("wrist_pipeline"),"bundle"))
    out=[]
    def sample(take):
        for i in range(33):
            take.progress(i,33,"拍摄中")
            row=take(desk.clock,lambda ns:[0.]*7)
            if row["accepted"]:
                assert row["stampNS"]==desk.clock and len(row["qDeg"])==7
                out.append(row)
                if row["ready"]:break
    result=job.run(desk,mode="wrist",tour=sample)
    assert result["state"]=="saved",result
    assert len(out)==len(job.observations())>=18
    assert not result["wrist"]["handEye"]["available"]
    assert job.active()["wrist"]["validRadius"]<=.94
    assert not job.active()["wrist"]["handEye"]["applied"]

