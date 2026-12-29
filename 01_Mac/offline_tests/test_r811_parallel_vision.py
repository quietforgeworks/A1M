"""Two read-only image branches; temporal tracks have one writer."""
from threading import Event,Thread,current_thread
from types import SimpleNamespace as NS

import numpy as np
import pytest
from r1_control.usbc import tracking as T
from r1_control.usbc.synthetic import render

def capture(t=1,generation=1,image=None):
    return NS(ns=1_000_000_000+40_000_000*t,generation=generation,seq=t,age=.012,
              image=np.zeros((480,640,3),np.uint8) if image is None else image)

class Camera:
    def __init__(self):
        self.s=capture()
        self.w=capture(image=np.zeros((1080,1920,3),np.uint8))
    def pair_now(self):return self.s
    def wrist_now(self):return self.w

@pytest.fixture
def tracker():
    x=T.Tracker()
    try:yield x
    finally:x.close()

def test_branches_overlap_no_copy_or_duplicate_work(monkeypatch,tracker):
    ready,second=Event(),Event()
    calls=[];cam=Camera();owner=current_thread()
    def global_read(im,occupied):
        calls.append('a')
        assert im is cam.s.image and current_thread() is not owner
        ready.set()
        assert second.wait(3.)
        return []
    def local_read(im,prediction,occupied,locked):
        calls.append('b')
        assert im is cam.w.image and current_thread() is owner
        assert ready.wait(3.)
        second.set()
        return None,None,None
    monkeypatch.setattr(T,'_scene_candidates',global_read)
    monkeypatch.setattr(T,'_wrist_evidence',local_read)
    assert tracker.step(cam) is tracker.latest
    assert tracker.step(cam) is None
    assert sorted(calls)==['a','b']

def test_single_camera_and_repeated_frames_reuse_cached_evidence(monkeypatch,tracker):
    cam=Camera();cam.w=None;calls=[];owner=current_thread()
    def read(im,occupied):
        assert current_thread() is owner
        calls.append('a')
        return []
    def wrist(*args):
        calls.append('b')
        return None,object(),None
    monkeypatch.setattr(T,'_scene_candidates',read)
    monkeypatch.setattr(T,'_wrist_evidence',wrist)
    assert tracker.step(cam).wrist is None
    cam.w=capture(1)
    shot=tracker.step(cam)
    assert shot.held is not None
    cam.s=capture(2)
    assert tracker.step(cam).held is shot.held
    cam.s=capture(1)
    assert tracker.step(cam) is None
    assert calls==['a','b','a']

@pytest.mark.parametrize('handoff',['occupied','pull_locked'])
def test_worker_handoff_never_publishes_previous_mode(monkeypatch,tracker,handoff):
    cam=Camera()
    if handoff=='pull_locked':tracker.occupied=True
    def change(im,occupied):
        setattr(tracker,handoff,True)
        return [T.Observation(np.array([238.,325.]),.99)]
    monkeypatch.setattr(T,'_scene_candidates',change)
    monkeypatch.setattr(T,'_wrist_evidence',lambda *a:(None,None,None))
    assert tracker.step(cam) is None
    assert tracker.latest is None and tracker.global_motion.stamp is None
    assert tracker.step(cam).occupied
    assert tracker.latest.point is None

def test_overlapping_poll_never_queues_a_stale_pair(monkeypatch,tracker):
    cam=Camera();inside,proceed=Event(),Event()
    calls=[]
    def scene(im,occupied):
        calls.append(im)
        inside.set()
        assert proceed.wait(3.)
        return []
    monkeypatch.setattr(T,'_scene_candidates',scene)
    monkeypatch.setattr(T,'_wrist_evidence',lambda *a:(None,None,None))
    result=[]
    first=cam.s
    t=Thread(target=lambda:result.append(tracker.step(cam)))
    t.start()
    try:
        assert inside.wait(3.)
        for i in range(2,15):
            cam.s=capture(i)
            assert tracker.step(cam) is None
        assert tracker.latest is None and len(calls)==1
    finally:
        proceed.set()
        t.join(3.)
    assert result[0].scene is first
    assert tracker.step(cam).scene is cam.s and len(calls)==2

@pytest.mark.parametrize('error',['wrist','scene'])
def test_failed_branch_has_no_half_advancement(monkeypatch,tracker,error):
    cam=Camera();complete=Event()
    def scene(*a):
        complete.set()
        if error=='scene':raise RuntimeError('scene')
        return [T.Observation(np.array([238.,325.]),.99)]
    def wrist(*a):
        if error=='wrist':raise RuntimeError('wrist')
        return NS(center=np.array([900.,500.])),None,None
    monkeypatch.setattr(T,'_scene_candidates',scene)
    monkeypatch.setattr(T,'_wrist_evidence',wrist)
    with pytest.raises(RuntimeError,match=error):tracker.step(cam)
    assert complete.is_set() and tracker.latest is None
    assert not tracker.wrist_track.window and tracker.global_motion.stamp is None
    monkeypatch.setattr(T,'_scene_candidates',lambda *a:[])
    monkeypatch.setattr(T,'_wrist_evidence',lambda *a:(None,None,None))
    assert tracker.step(cam).scene is cam.s

def test_native_serial_parallel_and_camera_generation(tracker):
    serial=T.Tracker(parallel=False);cam=Camera()
    im,_=render((480,640),(348,311),.55,-21.,0.,1.,'clear',42)
    im.flags.writeable=cam.w.image.flags.writeable=False
    for gen in [1,2]:
        for t in range(1,5):
            cam.s=capture(t,gen,im)
            cam.w=capture(t,gen,cam.w.image)
            a=tracker.step(cam);b=serial.step(cam)
            assert a.wrist is b.wrist and a.scene is b.scene and a.face is b.face is None
            if t<3:
                assert a.point is b.point is a.forecast is b.forecast is None
            else:
                np.testing.assert_array_equal(a.point,b.point)
                np.testing.assert_array_equal(a.forecast.xy,b.forecast.xy)
                assert a.forecast.history==b.forecast.history
    tracker.close();tracker.close()
    cam.s=capture(5,2,im)
    np.testing.assert_array_equal(tracker.step(cam).point,serial.step(cam).point)

def test_reuse_only_same_exposure_and_same_mark_set(monkeypatch):
    from r1_control.usbc import edge,vision
    image=np.zeros((1080,1920,3),np.uint8)
    image.flags.writeable=False
    dots=np.array([[850.,430.],[980.,430.],[850.,590.],[980.,590.],[1400.,800.]])
    seen=[];grays=[]
    def marks(gray):
        if gray.shape!=image.shape[:2]:
            assert np.shares_memory(gray,grays[-1])
            return np.empty((0,2))
        grays.append(gray)
        return dots
    def slit(im,previous=None,*,gray=None):
        assert gray is grays[-1]
        return None
    def check(im,candidates,Face):
        seen.append(len(candidates))
        return None
    monkeypatch.setattr(edge,'marks',marks)
    monkeypatch.setattr(edge,'face_from_marks',check)
    monkeypatch.setattr(edge,'tracked_edge',lambda *args:None)
    monkeypatch.setattr(edge,'visible_edge',lambda *args:None)
    monkeypatch.setattr(vision,'_slit',slit)
    obs=object()
    assert vision.detect(image,held=obs) is None
    assert seen==[5]
    previous=NS(center=np.array([920.,510.]),axis=np.array([0.,102.]),corners=dots[:4]+100.)
    assert vision.detect(image,previous,obs) is None
    assert seen==[5,4,5] and len(grays)==2 and grays[0] is not grays[1]

def test_three_mark_solution_does_not_override_higher_quality_quad(monkeypatch):
    from r1_control.usbc import vision
    image=np.zeros((1080,1920,3),np.uint8)
    center=np.array([925.,502.])
    dots=center+np.array([[-100.,-59.],[-100.,59.],[100.,-59.],[100.,59.]])
    slots=[(center,np.array([1.,0.]),51.)]
    monkeypatch.setattr(vision,'features',lambda im,gray=None:(gray,dots[:n],slots))
    monkeypatch.setattr(vision,'aperture',lambda *args:np.zeros((4,2)))
    n=3
    inferred=vision._slit(image)
    assert inferred.inferred and inferred.quality==.33
    n=4
    actual=vision._slit(image)
    assert not actual.inferred and actual.quality<.33
    np.testing.assert_array_equal(actual.corners,dots)
