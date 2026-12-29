"""Offline only. All inputs are arrays and synthetic capture timestamps."""
from types import SimpleNamespace as NS
from queue import Queue
import json
import numpy as np
from r1_control.usbc.tracking import Tracker,Snapshot
from r1_control.teaching_recording import TeachingRecording


def frames(ns):
    return (NS(image=np.full((480,640,3),31,np.uint8),ns=ns,seq=ns,age=.02),
            NS(image=np.full((1080,1920,3),81,np.uint8),ns=ns,age=.01))


def test_full_preview_reuses_pixels_and_keeps_roi():
    a,b=frames(2_000_000_000)
    tr=Tracker(parallel=False)
    shot=Snapshot(None,a,b,None,None,None)
    full=tr.preview(shot,include_model=False,full_wrist=True)
    small=tr.preview(shot,include_model=False)
    assert full['wrist'].shape==(1080,1920,3)
    assert not np.shares_memory(full['wrist'],b.image)
    assert full['wristROI']==small['wristROI']
    assert 'wristDetail' not in full and 'wristDetailBounds' not in full
    assert small['wrist'].shape==(540,960,3) and 'wristDetail' in small


def test_recorder_unique_ns_and_explicit_gap(tmp_path):
    r=TeachingRecording(tmp_path,None,autostart=False)
    start=4_000_000_000
    for delta in (0,0,33_000_000,32_000_000,100_000_000):
        r.capture(*frames(start+delta))
    assert r.frames.qsize()==3
    r.stop()
    r._collect(tmp_path)
    rows=[json.loads(t) for t in (tmp_path/'帧时间.jsonl').read_text().splitlines()]
    assert [t.get('wrist') for t in rows]==[start,start+33_000_000,None,start+100_000_000]
    end=json.loads((tmp_path/'状态与动作.jsonl').read_text().splitlines()[-1])
    assert end['real_frames']==3 and end['repeated_frames']==1


def test_full_queue_no_copies_or_false_timestamp():
    r=TeachingRecording('.',None,autostart=False)
    r.frames=Queue(maxsize=1)
    r.capture(*frames(1))
    r.capture(NS(ns=2),NS(ns=2))
    assert r.last_wrist_ns==1 and r.dropped==1
    r.frames.get_nowait()
    r.capture(*frames(2))
    assert r.last_wrist_ns==2


def test_preview_coalesces_only_duplicate_pairs(monkeypatch):
    from r1_control import desktop_bridge as bridge
    cam=object()
    saved=[]
    tr=Tracker(parallel=False)
    stop=NS(is_set=lambda:False,wait=lambda seconds:False)
    steps=iter([(1,1),(1,1),(2,1),(2,2),None])
    def next_pair(seconds):
        row=next(steps)
        if row is None:raise StopIteration
        i,j=row
        a,b=frames(1_000_000_000)
        a.ns+=i
        b.ns+=j
        a.seq=i
        context.preview_pair=(cam,Snapshot(cam,a,b,None,None,None))
        return True
    context=NS(cam=cam,stop=stop,usb=tr,last_processing_ms=1,
               preview_event=NS(wait=next_pair,clear=lambda:None),
               shadow=NS(enabled=False,paint=lambda *args:None))
    monkeypatch.setattr(bridge,'schedule',lambda *args:None)
    monkeypatch.setattr(bridge,'emit',lambda **data:saved.append(data['sequence']))
    monkeypatch.setattr(bridge,'jpg',lambda data:b'photo')
    import pytest
    with pytest.raises(StopIteration):bridge.Desktop.render_frames(context)
    assert saved==[1,2,2]
