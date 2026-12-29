"""No device, driver or workbench. Regression tests for image-only evidence."""
from types import SimpleNamespace as NS
from dataclasses import replace
import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from r1_control.usbc.geometry_usb import Target,profile,project,register_edges,edge_target
from r1_control.usbc.alignment import Fit,axes
from r1_control.usbc.plane import planar_pose
from r1_control.usbc.tracking import Snapshot,Tracker
from r1_control.usbc.vision import Face,classify_face,detect,global_face
from r1_control.usbc.synthetic import render

Q=np.array([18.,109.,10.,87.,-81.,-5.,-69.])
SHAPE=(1080,1920,3)

def full_faces(qs,xyz):
    result=[]
    for q,order in zip(qs,[[2,3,0,1],[1,0,3,2],[0,1,2,3]]):
        uv=project(q,xyz,SHAPE)
        result.append(Face(uv[order],uv[-1],True,.22))
    return result

@pytest.mark.parametrize('yaw',[0.,35.,85.,140.,170.,230.,300.,350.])
def test_moving_wrist_uses_own_pose_per_exposure(yaw):
    cfg=profile();fit=Fit(cfg)
    ctr=np.array([-68.,-307.,74.])
    R=Rotation.from_euler("zyx",[yaw,-5.,7.],degrees=True).as_matrix()
    world=fit.obj@R.T+ctr
    for q in (Q+[0.,0.,0.,4.,0.,0.,-4.],Q):
        qs=[q+np.array([.23,-.08,.01,.03,0.,.04,-.02])*i for i in [2,1,0]]
        faces=full_faces(qs,world)
        seed=Target.observe(q,faces[-1],SHAPE,cfg)
        target=fit.solve(q,faces,seed,poses=qs,shape=SHAPE)
        np.testing.assert_allclose(target.xyz,ctr,atol=.002)
        np.testing.assert_allclose(axes(target)[:,2],R[:,2],atol=.0001)
    assert len(fit.views)==2 and fit.rms<.01

def test_bad_pairing_cannot_fit():
    cfg=profile();fit=Fit(cfg)
    with pytest.raises(ValueError):
        fit.solve(Q,[None],None,poses=[])
    with pytest.raises(ValueError):
        fit.solve(Q,[None],None,poses=[Q+.1])

def test_reject_lagged_pair_and_preserve_latest():
    uv=np.array([[850.,599.],[1010.,598.]])
    face=Face(None,None,False,.51,edge=uv)
    stale=replace(face,edge=uv+np.array([4.,0.]))
    reg=register_edges([Q,Q,Q],[stale,stale,face],SHAPE,74.)
    assert len(reg)==1 and reg[-1] is face
    reg=register_edges([Q,Q,Q],[stale,face,face],SHAPE,74.)
    assert len(reg)==2 and reg[-1] is face
    assert edge_target(Q,[face,replace(face,edge=None)],SHAPE,profile()) is None

@pytest.mark.parametrize('u',[110,222,1650,1800])
def test_peripheral_cue_is_not_metric_or_seating_evidence(u):
    center=np.array([u,550.])
    corners=center+np.array([[-40,-66],[40,-66],[-40,66],[40,66]])
    f=classify_face(Face(corners,center,True,.22),SHAPE)
    assert f.recenter_only and f.radius>.94 and f.measured_marks==4
    assert f.confidence>=.4
    assert Target.observe(None,f,SHAPE,profile()) is None
    assert planar_pose(None,None,None,f,profile()) is None
    assert edge_target(None,[replace(f,edge=corners[:2])],SHAPE,profile()) is None
    assert register_edges([Q,Q],[f,f],SHAPE,74.)==[]

def test_fresh_pair_preserves_its_own_role():
    pt=np.array([935.,500.]); edge=np.array([[850.,599.],[1010.,598.]])
    f=classify_face(Face(np.vstack([edge,edge-[0,210]]),pt,False,.51,edge=edge,inferred=True),SHAPE)
    assert f.measured_marks==2 and not f.recenter_only
    assert planar_pose(None,None,None,f,profile()) is None
    assert classify_face(replace(f,center=np.array([np.nan,400.])),SHAPE) is None

@pytest.mark.parametrize("oc",["full","empty"])
def test_no_port_when_absent_or_fully_covered(oc):
    for shape,center,scale in [((480,640),(311,340),.55),((1080,1920),(1520,560),5.)]:
        frame,_=render(shape,center,scale,45.,25.,1.,oc,317,oc=='empty')
        if shape[1]==640:assert global_face(frame) is None
        else:assert detect(frame) is None

def test_tracker_restarts_on_wrist_epoch():
    tr=Tracker()
    x=NS(ns=20,image=np.zeros(SHAPE,np.uint8),age=.01,generation=2)
    cam=NS(pair_now=lambda:None,wrist_now=lambda:x)
    tr.latest=Snapshot(cam,None,NS(ns=10,generation=1,age=.01),None,None,None)
    tr.prediction=object()
    tr.wrist_track.add(np.array([0.,0.]),10)
    shot=tr.step(cam)
    assert shot.wrist is x and shot.face is None and not tr.wrist_track.window
    assert tr.prediction is None

def test_unusable_capture_time_is_not_fresh():
    assert not Snapshot(None,None,NS(age=-.010),None,None,None).live()


def test_occupied_global_cannot_use_empty_port_or_old_template(monkeypatch):
    from r1_control.usbc import tracking as T
    tr=T.Tracker()
    current=NS(ns=1_000_000_000,age=.01,image=np.full((480,640,3),200,np.uint8),seq=1)
    cam=NS(pair_now=lambda:current,wrist_now=lambda:None)
    empty=np.array([221.,332.]);plugged=np.array([334.,350.])
    monkeypatch.setattr(T,'global_face',lambda im:empty)
    monkeypatch.setattr(T,'locate_plugged_global',lambda im:plugged)
    for i in range(3):
        current=NS(**{**vars(current),'ns':current.ns+33_000_000,'seq':i+2})
        shot=tr.step(cam)
    np.testing.assert_allclose(shot.point,empty)
    tr.occupied=True
    assert tr.latest is None
    assert tr.step(cam).point is None
    assert tr.step(cam) is None
    current=NS(**{**vars(current),'ns':current.ns+33_000_000,'seq':7})
    assert tr.step(cam).point is None
    current=NS(**{**vars(current),'ns':current.ns+33_000_000,'seq':8})
    shot=tr.step(cam)
    np.testing.assert_allclose(shot.point,plugged)
    assert shot.occupied and '带线' in tr.preview(shot)['sceneNote']
    monkeypatch.setattr(T,'locate_plugged_global',lambda im:None)
    current=NS(**{**vars(current),'ns':current.ns+33_000_000,'seq':9})
    assert tr.step(cam).point is None
    tr.occupied=False
    assert tr.latest is None
    assert tr.step(cam).point is None


def test_mid_frame_task_change_drops_measurement(monkeypatch):
    from r1_control.usbc import tracking as T
    tr=T.Tracker()
    tr.occupied=True
    def change(im):
        tr.occupied=False
        return np.array([330.,340.])
    monkeypatch.setattr(T,'locate_plugged_global',change)
    cam=NS(pair_now=lambda:NS(ns=101,age=0,image=np.zeros((480,640,3),np.uint8)),wrist_now=lambda:None)
    assert tr.step(cam) is None and tr.latest is None


def test_occupied_model_integrity_and_rejection(monkeypatch,tmp_path):
    from r1_control.usbc import occupied_global as OG
    params=OG._load()
    assert len(params)==6
    for image in [None,np.empty((100,640,3),np.uint8),np.zeros((480,640,3),np.uint8),
                  np.ones((480,640,3),np.float32),np.full((480,640,3),198,np.uint8)]:
        assert OG.locate_plugged_global(image) is None
    wrong=tmp_path/'wrong.npz'
    wrong.write_bytes(OG._MODEL.read_bytes()[:-1])
    monkeypatch.setattr(OG,'_MODEL',wrong)
    OG._load.cache_clear()
    with pytest.raises(ValueError):OG._load()
    OG._load.cache_clear()


def test_occupied_detector_rejects_ambiguous_or_isolated_votes():
    from r1_control.usbc.occupied_global import _select
    q=np.array([[269.,331.],[271.,332.],[390.,300.]])
    assert _select(q,np.array([.999,.998,.999])) is None
    assert _select(q,np.array([.999,.6,.02])) is None
    assert _select(q,np.array([.999,np.nan,.02])) is None
    assert _select(q,np.array([.999,.998,.02])) is not None


def test_occupied_detector_with_synthetic_upright(monkeypatch):
    from pathlib import Path
    from r1_control.usbc.occupied_global import locate_plugged_global
    helper=Path(__file__).resolve().parents[2]/'验证'/'视觉'
    if not (helper/'plugged_data.py').is_file():
        pytest.skip('带线投影生成器随验证目录交付')
    monkeypatch.syspath_prepend(str(helper))
    from plugged_data import frame
    im,center,_,_,_=frame(0,'dev')
    original=im.copy()
    detected=locate_plugged_global(im)
    np.testing.assert_array_equal(im,original)
    assert detected is not None and np.linalg.norm(detected-center)<2.
    for i in (6,9,10,11):
        im,*_=frame(i,'dev')
        assert locate_plugged_global(im) is None
