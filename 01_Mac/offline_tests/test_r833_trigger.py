"""No devices. Check the exact frame consumed by the withdrawal decision."""
from pathlib import Path
from types import SimpleNamespace as NS
from queue import Queue
from threading import Event, current_thread
from zipfile import ZipFile
import json,time
import cv2 as cv
import numpy as np
import pytest
from r1_control.desktop_bridge import _job_recording
from r1_control.teaching_recording import TeachingRecording
from r1_control.usbc.insertion_guard import _retreat_frame,LostRetreatView


def wrist(stamp,seq=15):
    image=np.zeros((1080,1920,3),np.uint8)
    image[352:556,816:1016]=np.random.default_rng(seq).integers(0,256,size=(204,200,3),dtype=np.uint8)
    return NS(ns=stamp,seq=seq,generation=3,image=image)


def log(tape,shot,**fields):
    _job_recording(tape,'usbInsert','offline','withdraw_view_lost',fields,shot)


def read(path,name='触发腕帧.jsonl'):
    return list(map(json.loads,(path/name).read_text().splitlines()))


def test_trigger_is_decision_frame_not_last_video_or_newer_wrist(tmp_path):
    tape=TeachingRecording(tmp_path,None,autostart=False)
    a,b,c=(wrist(2_000_000_000+i*50_000_000,seq=i) for i in range(3))
    def submit(event,shot,**fields):
        assert event=='withdraw_view_lost' and shot.wrist is b
        json.dumps(fields)
        _job_recording(tape,'usbInsert','offline',event,fields,shot)
    scene=NS(ns=a.ns,image=np.zeros((480,640,3),np.uint8))
    tape.capture(scene,a)
    tape.capture(None,b)
    tape.capture(NS(ns=c.ns,image=scene.image),c)
    job=NS(log_view=submit,tr=NS(latest=NS(wrist=c)))
    with pytest.raises(LostRetreatView):
        _retreat_frame(job,NS(wrist=b,seat=None,face=None,live=lambda:True),b.ns+34_000_000)
    assert tape.triggers.qsize()==1 and not list(tmp_path.iterdir())
    tape.stop()
    tape._collect(tmp_path)
    items=read(tmp_path)
    assert len(items)==1
    row=items[0]
    assert row['data']['stamp']==b.ns and row['data']['reason']=='no_face_pair'
    meta=row['trigger_wrist']
    assert meta['requested_ns']==meta['observed_ns']==b.ns and meta['status']=='saved'
    saved=cv.imread(str(tmp_path/meta['file']))
    assert np.array_equal(b.image,saved)
    timeline=read(tmp_path,'帧时间.jsonl')
    assert b.ns not in {entry.get('wrist') for entry in timeline}
    assert any(not entry['real'] for entry in timeline)
    events=read(tmp_path,'状态与动作.jsonl')
    assert row in events and events[-1]['trigger_saved']==1 and events[-1]['trigger_missing']==0


def test_missing_mismatched_and_stopped_do_not_supply_another_frame(tmp_path):
    tape=TeachingRecording(tmp_path,None,autostart=False)
    b=wrist(10)
    log(tape,None,stamp=None)
    log(tape,NS(wrist=b),stamp=9)
    log(tape,NS(wrist=b),stamp=10,sequence=16)
    log(tape,NS(wrist=b),stamp=10,generation=4)
    log(tape,NS(wrist=b),stamp=None)
    log(tape,NS(wrist=NS(ns=10,image=b.image[::2,::2])),stamp=10)
    _job_recording(tape,'usbInsert','offline','alignment',dict(stamp=10),NS(wrist=b))
    tape.stop()
    log(tape,NS(wrist=b),stamp=10)
    log(None,NS(wrist=b),stamp=10)
    tape._collect(tmp_path)
    assert not list(tmp_path.glob('*.png'))
    idx=read(tmp_path)
    assert [r['trigger_wrist']['reason'] for r in idx]==[
        'no_wrist','stamp_mismatch','sequence_mismatch','generation_mismatch','invalid_stamp','invalid_image']
    assert all(r['trigger_wrist']['status']=='missing' and 'file' not in r['trigger_wrist'] for r in idx)
    assert read(tmp_path,'状态与动作.jsonl')[-1]['trigger_missing']==6


def test_image_queue_saturation_explicit_and_does_not_copy(monkeypatch,tmp_path):
    tape=TeachingRecording(tmp_path,None,autostart=False)
    tape.triggers=Queue(maxsize=1)
    b=wrist(10)
    log(tape,NS(wrist=b),stamp=10)
    assert tape.triggers.queue[0][1] is b.image
    log(tape,NS(wrist=b),stamp=10)
    assert tape.triggers.qsize()==1
    monkeypatch.setattr(cv,'imencode',lambda *a:(False,None))
    tape.stop()
    tape._collect(tmp_path)
    idx=read(tmp_path)
    assert {r['trigger_wrist']['reason'] for r in idx}=={'trigger_queue_full','image_write_failed'}
    assert all(r['trigger_wrist']['status']=='missing' for r in idx)
    assert not list(tmp_path.glob('*.png'))


def test_png_is_encoded_by_recorder_without_any_video_pair(tmp_path,monkeypatch):
    result=[]
    started,release=Event(),Event()
    real=cv.imencode
    def pause(*args):
        assert current_thread() is tape.worker
        started.set()
        assert release.wait(5)
        return real(*args)
    monkeypatch.setattr(cv,'imencode',pause)
    tape=TeachingRecording(tmp_path,lambda *a:result.append(a),autostart=False)
    b=wrist(time.monotonic_ns())
    tape.start()
    try:
        log(tape,NS(wrist=b),stamp=b.ns)
        assert started.wait(3)
        tape.stop()
        assert not result
    finally:
        release.set()
        tape.stop()
        tape.worker.join(10)
    assert len(result)==1 and result[0][0]=='done'
    path=Path(result[0][1])
    with ZipFile(path) as z:
        assert not any(name.endswith('.mp4') for name in z.namelist())
        row=json.loads(z.read(path.stem+'/触发腕帧.jsonl'))
        png=z.read(path.stem+'/'+row['trigger_wrist']['file'])
        assert np.array_equal(cv.imdecode(np.frombuffer(png,np.uint8),cv.IMREAD_COLOR),b.image)
