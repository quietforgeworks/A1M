from types import SimpleNamespace as NS

import numpy as np
import pytest

from r1_control.usbc import approach_servo as servo
from r1_control.usbc import edge, seating, vision
from r1_control.usbc.geometry_usb import Target
from r1_control.usbc.insertion_guard import rolling_start_at_commit


def test_hidden_tip_preserves_measured_terminal_pair_without_open_entry(monkeypatch):
    image=np.zeros((1080,1920,3),np.uint8)
    pair=vision.Face(np.array([[845.,559.],[1020.,559.],[845.,328.],[1020.,328.]]),
                     np.array([932.5,443.5]),False,.51,edge=np.array([[845.,559.],[1020.,559.]]))
    marks=seating.Contact(123,932.,463.,175.,-.048,.555,.08,True,False,sleeve_quality=.66)
    monkeypatch.setattr(edge,'marks',lambda _:pair.edge)
    monkeypatch.setattr(edge,'visible_edge',lambda *a,**kw:pair)
    monkeypatch.setattr(seating,'contact',lambda *a,**kw:marks)
    found=vision.detect(image)
    assert found.terminal_only and not found.slot and found.measured_marks==2
    assert not marks.seated
    camera=object()
    shot=NS(cam=camera,wrist=NS(ns=123),face=found,seat=marks,live=lambda:True)
    job=NS(grip_ready=lambda:True,tr=NS(latest=shot),d=NS(cam=camera),seats=NS(samples=[marks]))
    assert not rolling_start_at_commit(job,130)


def test_free_approach_uses_encoder_receipt_to_probe_once(monkeypatch):
    origin=np.array([20.30,10.20,77.])
    face=Target(np.array([[0.,0.,74.],[0.,20.,74.],[40.,0.,74.],
                          [40.,20.,74.],[20.,10.,74.]]),False)
    ns=1_000_000_000
    monkeypatch.setattr(servo.time,'monotonic_ns',lambda:ns)
    monkeypatch.setattr(servo.time,'monotonic',lambda:ns*1e-9)
    monkeypatch.setattr(servo,'proof',lambda job,now:True)
    monkeypatch.setattr(servo,'_stationary',lambda state:True)
    monkeypatch.setattr(servo,'StrokeMonitor',lambda *a:NS(stationary_bias=lambda:None))
    monkeypatch.setattr(servo,'Hover',lambda *a,**kw:NS())
    sent=[]
    records=[]
    command=[origin.copy()]
    def move(point,r,rate):
        sent.append(point.copy())
        command[0]=point.copy()
    job=NS(cfg={'_servo_entry':True},single_stroke=True,effort=object(),
           pose=lambda:(None,origin,np.eye(3)),motion_frames=[],
           arm=NS(commanded_tip=lambda:command[0].copy(),read=lambda:{},watch=lambda:None,
                  go=move),
           status=lambda *a:None,log=lambda event,**fields:records.append((event,fields)))
    for i in range(3):
        ns=1_000_000_000+i*100_000_000
        job.seats=NS(samples=[NS(stamp=ns-30_000_000)])
        assert servo.before_entry(job,origin,np.eye(3),face,3.)
    assert len(sent)==2
    relative=sent[0]-origin
    added=sent[1]-sent[0]
    np.testing.assert_allclose(np.cross(relative,added),0.,atol=1.e-10)
    assert added@relative>0.
    assert added[2]==pytest.approx(0.)
    assert np.linalg.norm(added)<=.14+1.e-9
    assert sum(name=='hover_probe' for name,_ in records)==1


def test_does_not_overshoot_a_reference_the_controller_held():
    from r1_control.usbc.insertion_guard import trim_request
    tip=np.zeros(3);target=np.array([.4,0.,0.]);direction=np.array([1.,0.,0.])
    prior=(tip,target,900_000_000,1_000_000_000,direction,.0,False)
    assert trim_request(prior,tip,target,direction,.4,1_020_000_000,1_010_000_000,
                        sent=False)==(None,False)
