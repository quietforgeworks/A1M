import io
import select
import struct
from threading import Event, Thread
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from hardware import Cameras, CameraFault, Frame, Pair, SceneNotifications, StopRequest, stamp
from r1_control.legacy_local_transport import CameraBridge
from r1_control.usb_web_camera import UsbWebCamera, read_camera_packet


def camera():
    return Cameras(SimpleNamespace(http=object()))


def test_fresh_dual_frame_wait_ignores_prior_and_stale_eye():
    cam=camera()
    now=stamp()
    image=np.zeros((1,1,3),dtype=np.uint8)
    cam.pair=Pair(1,2,now,image,None,{})
    cam.wrist=Frame(1,now,image)
    assert cam.wait_frames(0,timeout=0)==(None,None)
    cam.pair=Pair(0,2,now,image,None,{})
    assert cam.wait_frames(0,after=now+1,timeout=0)==(None,None)
    assert cam.wait_frames(0,wrist_prior=1,timeout=0)==(None,None)
    assert cam.wait_frames(0,pair_prior=2,timeout=0)==(None,None)
    assert cam.wait_frames(0,timeout=0)==(cam.pair,cam.wrist)


def test_wait_uses_condition_publication_for_a_new_frame():
    cam=camera()
    started=Event()
    done=Event()
    result=[]
    def read():
        started.set()
        result.append(cam.wait_frames(0,scene=False,timeout=1.))
        done.set()
    thread=Thread(target=read,daemon=True)
    thread.start()
    assert started.wait(.3)
    new=Frame(4,stamp(),np.zeros((1,1,3),dtype=np.uint8))
    with cam.changed:
        cam.wrist=new
        cam.changed.notify_all()
    assert done.wait(.3)
    assert result==[(None,new)]


def test_wait_wakes_on_camera_session_close_and_respects_stop():
    cam=camera()
    stop=Event()
    stop.set()
    with pytest.raises(StopRequest):
        cam.wait_frames(0,stop=stop)
    cam.close()
    with pytest.raises(CameraFault):
        cam.wait_frames(0,timeout=0)


@pytest.mark.skipif(not hasattr(select,"kqueue"),reason="requires macOS directory notifications")
def test_scene_directory_notification_observes_atomic_metadata_commit(tmp_path):
    eye=tmp_path/"eye"
    eye.mkdir()
    pending=eye/"new.json"
    pending.write_text("{}")
    changes=SceneNotifications()
    try:
        if not changes.arm(eye):
            pytest.skip("directory events unavailable in this test sandbox")
        pending.replace(eye/"now.json")
        assert changes.wait(.30,Event())
        assert not changes.wait(0.,Event())
    finally:
        changes.close()


def test_only_native_wrist_transport_skips_extra_sampling_delay():
    native=UsbWebCamera("arm3","wrist","unused","fake","none")
    assert CameraBridge(None,native).wrist_waits_for_next_frame
    assert not CameraBridge(None,object()).wrist_waits_for_next_frame



def test_usb_packet_timestamp_does_not_change_legacy_jpeg_format():
    jpeg=b"\xff\xd8\xffimage\xff\xd9"
    sampled=398_123_456_789
    legacy=struct.pack(">II",len(jpeg),1)+jpeg
    timed=struct.pack(">IIQ",len(jpeg),0x8000_0002,sampled)+jpeg
    stream=io.BytesIO(legacy+timed)
    assert read_camera_packet(stream)==(jpeg,None)
    assert read_camera_packet(stream)==(jpeg,sampled)
    assert read_camera_packet(stream) is None
    with pytest.raises(ValueError,match="时间戳不完整"):
        read_camera_packet(io.BytesIO(timed[:14]))


@pytest.mark.parametrize("timed",[True,False])
def test_wrist_timestamp_uses_host_callback_or_legacy_request(timed):
    _,encoded=cv2.imencode(".jpg",np.zeros((360,640,3),dtype=np.uint8))
    jpeg=encoded.tobytes()
    callback_ns=stamp()-1_000_000
    source=SimpleNamespace()
    cam=Cameras(SimpleNamespace(http=source))
    began=stamp()
    def fake_receive():
        cam.shutdown.set()
        return jpeg,callback_ns if timed else None
    source.request_wrist_frame=fake_receive
    cam._wrist()
    assert cam.wrist.image.shape==(360,640,3)
    if timed:
        assert cam.wrist.ns==callback_ns
    else:
        assert began<=cam.wrist.ns
    assert cam.wrist.ns<=cam.wrist.received_ns



def test_wait_update_detects_either_stream_and_ignores_same_sequences():
    cam=camera()
    image=np.zeros((1,1,3),dtype=np.uint8)
    cam.pair=Pair(0,3,stamp(),image,None,{})
    cam.wrist=Frame(8,stamp(),image)
    assert not cam.wait_update(0,pair_prior=3,wrist_prior=8,timeout=0)
    assert cam.wait_update(0,pair_prior=2,wrist_prior=8,timeout=0)
    assert cam.wait_update(0,pair_prior=3,wrist_prior=7,timeout=0)
    cam.wrist=None
    assert cam.wait_update(0,pair_prior=3,wrist_prior=8,timeout=0)
