"""Offline camera UI integration. No Desktop constructor, device or motion sink."""
import base64
import json
import sys
import threading
import time
from contextlib import nullcontext
from types import SimpleNamespace as NS
from unittest.mock import Mock

import cv2 as cv
import numpy as np
import pytest

from r1_control import desktop_bridge as bridge, camera_actions as actions
from r1_control import camera_tour as survey_module
from r1_control.camera_calibration import CameraCalibration
from r1_control.camera_fit import SIZES, board
from r1_control.usbc.tracking import Tracker


def frame(ns,shape,level,*,native=None):
    return NS(ns=ns,image=np.full((*shape,3),level,np.uint8),seq=1,age=.01,
              generation=1,native_color=native)


def shot(cam,ns):
    native=np.full((960,1280,3),73,np.uint8)
    a=frame(ns-5_000_000,(480,640),9,native=native)
    b=frame(ns,(1080,1920),151)
    return NS(cam=cam,scene=a,wrist=b,occupied=False)


def profile(space,delta=0.):
    w,h=SIZES[space]
    f=.55*w+delta
    return dict(space=space,size=[w,h],mount=0,
                K=[[f,0.,w/2],[0.,f,h/2],[0.,0.,1.]],D=[0.]*5,
                validRadius=.55,rmsPx=.31,holdoutPx=.34,holdoutP95Px=.62,
                trainingViews=14,holdoutViews=4,accepted=18,cells=[True]*9,coverage=1.)


@pytest.fixture
def fixture(monkeypatch,tmp_path):
    # Install a strict in-memory host. Never instantiate a camera, control
    # lease, arm controller, desktop process or service using the user's paths.
    host=object.__new__(bridge.Desktop)
    host.arm=host.op=None
    host.cam=NS()
    host.usb=Tracker(parallel=False)
    host.usb.model_epoch=host.model_epoch=0
    host.camera_calibration=CameraCalibration(directory=tmp_path/'cameras')
    host.lines=NS(live=None)
    host.cancel,host.stop=threading.Event(),threading.Event()
    host.gate,host.switch=threading.Lock(),threading.Lock()
    host.kind=host.hold_review=host.next_action=host.active_action=''
    host.sim=host.ai=host.pending_ai=host.block=False
    host.calibration_ok=True
    host.preview_pair=(host.cam,None)
    host.revision=0
    host.packets=[]
    host.complete=threading.Event()
    host.collecting=threading.Event()
    host.fake_tour=Mock(name='strictly_virtual_survey',return_value=object())
    monkeypatch.setitem(sys.modules,'r1_control.camera_tour',NS(Survey=host.fake_tour))
    def emit(**packet):
        host.packets.append(json.loads(json.dumps(packet,allow_nan=False)))
        if packet.get('cameraStatus',{}).get('running'):host.collecting.set()
        if packet.get('done'):host.complete.set()
    monkeypatch.setattr(bridge,'emit',emit)
    host.camera_calibration.missing_timeout=2.
    yield host
    if host.gate.locked() and host.active_action=='cameraCalibrate':
        host.submit({'action':'cameraStop'})
        assert host.complete.wait(4)
    host.usb.close()


def submit(host,action='cameraCalibrate',**fields):
    host.complete.clear()
    host.collecting.clear()
    host.submit(dict(action=action,**fields))
    assert host.complete.wait(6),host.packets[-2:]
    final=host.packets[-1]
    assert final['done'] and final['completedAction']==action
    assert not host.gate.locked() and not host.active_action
    assert not host.usb.calibrating
    return [p['cameraStatus'] for p in host.packets if 'cameraStatus' in p][-1]


def arm_stub(host):
    host.kind='manual'
    host.arm=Mock(spec_set=['is_connected','_stop_unconfirmed','state_dict'])
    host.arm._stop_unconfirmed=False
    host.arm.is_connected=True
    host.arm.state_dict.return_value={'fault':''}
    host.op=Mock(spec_set=['usable','hold','move','grip'])


def test_raw_frame_paths_preserve_unmodified_full_sensors(fixture,monkeypatch):
    h=fixture
    s=shot(h.cam,4_000_000_000)
    info=actions.preview(s)
    assert info['scene'] is s.scene.native_color
    assert info['wrist'] is s.wrist.image
    assert info['sceneNS']==s.scene.ns and info['wristNS']==s.wrist.ns
    assert 'wristDetail' not in info and 'wristROI' not in info
    s.scene.native_color=None
    assert actions.preview(s)['scene'] is s.scene.image
    alone=actions.preview(NS(wrist=s.wrist,scene=None))
    assert 'scene' not in alone and 'sceneNS' not in alone
    assert actions.preview(NS())['frames'] is True
    h.usb.install_camera_profiles({},calibrating=True)
    h.cam.pair_now=lambda:s.scene
    h.cam.wrist_now=lambda:s.wrist
    checked=h.usb.step(h.cam)
    assert checked.wrist is s.wrist and checked.scene is s.scene
    assert checked.face is None and checked.point is None and checked.held is None
    h.usb.install_camera_profiles({})
    assert not h.usb.calibrating and h.usb.latest is None


def test_real_preview_worker_switches_paths_even_for_same_stamps(fixture,monkeypatch):
    h=fixture
    sample=shot(h.cam,2_000_000_000)
    h.preview_pair=(h.cam,sample)
    h.last_processing_ms=2.123
    h.shadow=NS(enabled=True,paint=Mock(),toggle=Mock())
    monkeypatch.setattr(bridge,'schedule',lambda _:None)
    toggles=iter([True,True,False,True])
    def advance(_):
        try:h.usb.calibrating=next(toggles)
        except StopIteration:h.stop.set();return False
        return True
    h.preview_event=NS(wait=advance,clear=lambda:None)
    h.usb.preview=Mock(return_value={'frames':True,'wristNote':'工作台','sceneNote':'工作台'})
    h.render_frames()
    assert len(h.packets)==3
    h.usb.preview.assert_called_once_with(sample,include_model=False,full_wrist=True)
    h.shadow.paint.assert_called_once()
    h.shadow.toggle.assert_not_called()
    assert 'wristNS' not in h.packets[1]
    for index in (0,2):
        packet=h.packets[index]
        assert packet['sceneNS']==sample.scene.ns and packet['wristNS']==sample.wrist.ns
        assert 'wristDetail' not in packet
        for key,expected in [('wrist',sample.wrist.image),('scene',sample.scene.native_color)]:
            decoded=cv.imdecode(np.frombuffer(base64.b64decode(packet[key]),np.uint8),cv.IMREAD_COLOR)
            assert decoded.shape==expected.shape
            assert np.max(cv.absdiff(decoded,expected))<=1


@pytest.mark.parametrize('fault',('no_camera','mock_host','guide','ai','mode','not_boolean'))
def test_rejected_camera_entry_never_changes_tracking(fixture,fault):
    h=fixture
    data={'mode':'both','tour':False}
    if fault=='no_camera':h.cam=None
    if fault=='mock_host':h.sim=True
    if fault=='guide':h.kind='guide'
    if fault=='ai':h.ai=True
    if fault=='mode':data['mode']='invalid'
    if fault=='not_boolean':data['tour']='false'
    out=submit(h,**data)
    assert out['state']=='failed' and not out['running'] and out['message']
    assert not h.camera_calibration.path.exists() and h.model_epoch==0
    h.fake_tour.assert_not_called()


@pytest.mark.parametrize('condition',('disabled','guide','fault','review','unverified','held','occupied','scene','offline'))
def test_motor_tour_requires_enabled_empty_manual_host(fixture,condition):
    h=fixture
    arm_stub(h)
    if condition=='disabled':h.kind=''
    if condition=='guide':h.kind='guide'
    if condition=='fault':h.block=True
    if condition=='review':h.hold_review='核查'
    if condition=='unverified':h.calibration_ok=False
    if condition=='held':h.next_action='usbInsert'
    if condition=='occupied':h.usb.occupied=True
    if condition=='offline':h.arm.is_connected=False
    out=submit(h,mode='scene' if condition=='scene' else 'wrist',tour=True)
    assert out['state']=='failed' and not out['running']
    h.fake_tour.assert_not_called()
    assert not h.op.mock_calls and h.model_epoch==0


@pytest.mark.parametrize('mode',['both','wrist'])
def test_explicit_tour_hands_off_once_and_restores_tracker(fixture,monkeypatch,mode):
    h=fixture
    arm_stub(h)
    visits=[]
    def survey(host,emit,status,channels,tour):
        assert host is h and tour is h.fake_tour.return_value
        assert h.usb.calibrating and h.preview_pair is None
        assert status['running'] and status['fixed']
        visits.append(channels)
        status.update(tourStep=1,tourTotal=7,tourNote='虚拟测试拍摄位')
        emit(cameraStatus=status)
        raise InterruptedError
    monkeypatch.setattr(h.camera_calibration,'_fixed',survey)
    out=submit(h,mode=mode,tour=True)
    h.fake_tour.assert_called_once_with(h)
    assert visits==[('scene','wrist') if mode=='both' else ('wrist',)]
    assert out['state']=='cancelled' and not out['running']
    assert out['tourStep']==1 and out['tourTotal']==7
    assert h.model_epoch==2 and not h.usb.calibrating
    assert not h.op.mock_calls and not h.camera_calibration.path.exists()


@pytest.mark.parametrize('key',['cameraStop','stop'])
def test_handheld_acquisition_excludes_motion_restore_and_stops(fixture,key):
    h=fixture
    arm_stub(h)
    h.submit(dict(action='cameraCalibrate',mode='both',tour=False))
    assert h.collecting.wait(3)
    assert h.active_action=='cameraCalibrate' and h.gate.locked() and h.usb.calibrating
    assert h.preview_pair is None and h.model_epoch==1
    for competing in ('cameraRestore','cameraCalibrate','move','lineVerify','usbInsert','ai'):
        h.submit(dict(action=competing,takeover=True))
        assert not h.cancel.is_set() and h.active_action=='cameraCalibrate'
    with pytest.raises(RuntimeError):h.camera_calibration.restore()
    h.submit(dict(action=key))
    assert h.complete.wait(4) and h.cancel.is_set()
    assert h.camera_calibration.snapshot()['state']=='cancelled'
    assert not h.gate.locked() and not h.usb.calibrating and h.model_epoch==2
    assert not h.op.mock_calls and not h.arm.mock_calls and not h.pending_ai
    h.fake_tour.assert_not_called()
    h.cancel.clear()
    h.submit(dict(action='cameraStop'))
    assert not h.cancel.is_set() and not h.camera_calibration.path.exists()


def test_real_detector_sends_normalized_board_observation_then_stops(fixture):
    h=fixture
    patch=board().generateImage((756,504),marginSize=0)
    image=np.full((1080,1920,3),235,np.uint8)
    image[270:774,510:1266]=cv.cvtColor(patch,cv.COLOR_GRAY2BGR)
    h.submit(dict(action='cameraCalibrate',mode='wrist',tour=False))
    assert h.collecting.wait(3)
    ns=time.monotonic_ns()
    h.usb.latest=NS(cam=h.cam,scene=None,wrist=NS(ns=ns,image=image,age=.001,generation=1))
    end=time.monotonic()+2
    while time.monotonic()<end and h.camera_calibration.snapshot()['wrist']['corners']==0:
        if h.complete.wait(.01):break
    status=h.camera_calibration.snapshot()
    h.submit(dict(action='cameraStop'))
    assert h.complete.wait(4)
    w=status['wrist']
    assert w['corners']>=18 and w['stampNS']==ns and len(w['polygon'])==8,w
    assert 0<=min(w['polygon'])<=max(w['polygon'])<=1
    assert w['width']==1920 and w['height']==1080 and w['accepted']==1
    assert h.camera_calibration.snapshot()['wrist']['polygon']==[]
    assert not h.camera_calibration.path.exists()
    h.fake_tour.assert_not_called()


def test_handheld_preview_commit_failure_reload_and_restore(fixture,monkeypatch):
    h=fixture
    service=h.camera_calibration
    assert service.snapshot()['wrist']['source']=='bundle'
    assert submit(h,'cameraRestore')['state']=='failed'
    assert not service.path.exists()
    capture=[]
    def capture_sample(host,emit,status,channels,*,fixed):
        assert host is h and not fixed and h.usb.calibrating
        capture.append(channels)
        status['state']='fitting'
        emit(cameraStatus=status)
        record=profile('scene_native',len(capture)*2.)
        service._commit({'scene':record},status,lambda:None)
    monkeypatch.setattr(service,'_collect',capture_sample)
    for _ in range(2):
        saved=submit(h,mode='scene',tour=False)
        assert saved['state']=='saved' and saved['canRestore'] and not saved['running']
        assert saved['scene']['source']=='local' and saved['progress']==1.
        assert h.usb.camera_map.profiles==service.active()
        assert 'scene' in h.usb.camera_map.maps
    assert capture==[('scene',),('scene',)] and len(list((service.directory/'history').glob('*.json')))==2
    assert CameraCalibration(service.directory).active()==service.active()
    original=service.path.read_bytes()
    expected=service.active()
    def fail(*a,**kw):raise ValueError('测试光学验证失败')
    monkeypatch.setattr(service,'_collect',fail)
    failure=submit(h,mode='both',tour=False)
    assert failure['state']=='failed' and '测试光学' in failure['message']
    assert service.path.read_bytes()==original and h.usb.camera_map.profiles==expected
    h.cam=None
    restored=submit(h,'cameraRestore')
    assert restored['state']=='restored' and not restored['canRestore']
    assert service.active()['scene']['K'][0][0]==profile('scene_native',2.)['K'][0][0]
    assert h.usb.camera_map.profiles==service.active()
    assert CameraCalibration(service.directory).active()==service.active()
    assert not h.op and not h.arm
    h.fake_tour.assert_not_called()


@pytest.mark.parametrize('condition',['disabled','grasping','torque_limited','stale'])
def test_survey_real_preflight_with_rejected_fake_feedback(fixture,monkeypatch,condition):
    # Use the actual preflight but keep every motion interface inaccessible.
    h=fixture
    arm_stub(h)
    monkeypatch.setitem(sys.modules,'r1_control.camera_tour',survey_module)
    monkeypatch.setattr(survey_module.Survey,'record',lambda self:nullcontext())
    move=Mock(side_effect=AssertionError('unexpected tour movement'))
    monkeypatch.setattr(survey_module.Survey,'move',move)
    pose=dict(mode='cartesian',stream_cap=.28,
              joints=[dict(mode=1,error_code=0,temp_c=25,thermal_limit_c=65) for _ in range(7)],
              gripper=dict(mode=1,detected=True,active=True,opening=.45,dq_rad_s=0.))
    if condition=='disabled':pose['mode']='idle'
    elif condition=='stale':pose['stale_channels']=[3]
    else:pose['gripper'][condition]=True
    h.op=NS(usable=Mock(),feedback=Mock(return_value=(pose,range(8))))
    out=submit(h,mode='wrist',tour=True)
    assert out['state']=='failed' and not out['running']
    assert '空载' in out['message'] or '有效反馈' in out['message'],out
    assert h.op.feedback.called
    move.assert_not_called()
    assert not h.camera_calibration.path.exists()


def test_real_survey_cancellation_before_first_frame(fixture,monkeypatch):
    h=fixture
    arm_stub(h)
    monkeypatch.setitem(sys.modules,'r1_control.camera_tour',survey_module)
    monkeypatch.setattr(survey_module.Survey,'record',lambda self:nullcontext())
    arrived=threading.Event()
    def feedback(self):
        arrived.set()
        return np.zeros(7),np.zeros(7),.4,True,.2
    monkeypatch.setattr(survey_module.Survey,'state',feedback)
    move=Mock(side_effect=AssertionError('unexpected tour movement'))
    monkeypatch.setattr(survey_module.Survey,'move',move)
    h.submit(dict(action='cameraCalibrate',mode='wrist',tour=True))
    assert arrived.wait(4)
    signal=h.camera_calibration.snapshot()
    assert signal['fixed'] and signal['tourStep']==0 and signal['tourTotal']>0 and signal['tourNote']
    h.submit(dict(action='cameraStop'))
    assert h.complete.wait(4) and not h.gate.locked()
    assert h.camera_calibration.snapshot()['state']=='cancelled'
    assert not h.camera_calibration.path.exists() and not h.usb.calibrating
    move.assert_not_called()


def test_wrong_native_resolution_cannot_be_substituted_or_saved(fixture):
    h=fixture
    h.submit(dict(action='cameraCalibrate',mode='scene',tour=False))
    assert h.collecting.wait(4)
    image=np.zeros((540,960,3),np.uint8)
    h.usb.latest=NS(cam=h.cam,scene=frame(time.monotonic_ns(),(480,640),127,native=image))
    assert h.complete.wait(4) and not h.gate.locked()
    out=h.camera_calibration.snapshot()
    assert out['state']=='failed' and '尺寸' in out['message']
    assert not h.camera_calibration.path.exists() and not h.usb.calibrating


def test_preview_discards_queued_raw_when_calibration_ends(fixture,monkeypatch):
    h=fixture
    h.usb.calibrating=True
    h.preview_pair=(h.cam,shot(h.cam,77_000_000))
    h.last_processing_ms=3.
    h.shadow=NS(enabled=False,paint=Mock())
    h.preview_event=threading.Event()
    h.preview_event.set()
    def while_encoding(_):
        h.usb.calibrating=False
        h.stop.set()
        return b'sample'
    monkeypatch.setattr(bridge,'schedule',lambda _:None)
    monkeypatch.setattr(bridge,'jpg',while_encoding)
    h.render_frames()
    assert not h.packets
    h.shadow.paint.assert_not_called()

