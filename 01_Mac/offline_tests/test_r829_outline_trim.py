from types import SimpleNamespace as NS

import numpy as np
import pytest

from r1_control.usbc import face_datum, insertion_guard, shell_model
from r1_control.usbc.geometry_usb import Target
from r1_control.usbc.seating import Contact


def test_three_contours_keep_the_registered_long_axis_center(monkeypatch):
    datum=face_datum.FaceDatum()
    target=Target(np.array([[0.,0.,74.],[0.,20.,74.],[40.,0.,74.],
                            [40.,20.,74.],[20.,10.,74.]]),False)
    datum.port_span_mm=8.34
    # The optical plane is rectified by an exposure-matched projection.
    # Use two image magnifications and a shifted lower boundary.
    for i,scale in enumerate((5.,6.,8.,7.,6.)):
        delta=0. if i<3 else .8
        def intersect(q,pixels,shape,z,*,normal):
            x,y=np.asarray(pixels).T/scale
            return np.column_stack((20.+x,10.+y,np.full_like(x,74.)))
        monkeypatch.setattr(face_datum,'intersections',intersect)
        center=np.array([0.,0.])
        # The image short-axis is up, the image long-axis is right.
        across=np.array([0.,1.])
        inward=np.array([1.,0.])
        bottom=np.array([0.,(19.5-delta)*scale])
        port={'point':(-4.17*scale,0.)} if i<3 else None
        shift,width,ratio,source=datum.long_datum(None,target,(1080,1920),center,center,
            center,across,inward,26.*scale,bottom,port,100_000_000+i*33_000_000,learn=i<3)
    assert source=='registered_rim'
    assert width==pytest.approx(26.)
    assert ratio==pytest.approx(19.5/26.)
    assert shift==pytest.approx(.8)


def test_stalled_adjustment_adds_one_small_probe_in_the_same_direction():
    v=np.array([.6,.8,0.]);tip=np.zeros(3);target=.43*v
    z=insertion_guard.trim_request(None,tip,target,v,.43,1_000_000_000,900_000_000)
    assert z==(.43,False)
    stopped=(tip,target,900_000_000,1_000_000_000,v,.015,False)
    z=insertion_guard.trim_request(stopped,tip,target,v,.43,1_020_000_000,1_010_000_000)
    assert z==pytest.approx((.57,True))
    tried=(tip,target,1_010_000_000,1_020_000_000,v,.02,True)
    assert insertion_guard.trim_request(tried,tip,target,v,.43,1_050_000_000,1_040_000_000)==(None,False)
    assert insertion_guard.trim_request(tried,.13*v,target,v,.3,1_050_000_000,1_040_000_000)==(.3,False)


def test_small_offset_recovery_keeps_the_current_height(monkeypatch):
    now=1_000_000_000
    target=Target(np.array([[0.,0.,74.],[0.,20.,74.],[40.,0.,74.],
                            [40.,20.,74.],[20.,10.,74.]]),False)
    tip=target.xyz+np.array([.48,.42,.18])
    rows=[Contact(t,960.,480.,155.,.01,.82,.15,False,False,False,31.,.85)
          for t in (900_000_000,930_000_000,963_000_000)]
    monkeypatch.setattr(insertion_guard,'_stationary',lambda _:True)
    monkeypatch.setattr(insertion_guard,'StrokeMonitor',
        lambda *a:NS(stationary_bias=lambda:None,check=lambda _:None))
    monkeypatch.setattr(shell_model,'section_fit',
        lambda *a:NS(low_lip_gap_mm=.14,gap_mm=.18,balance_mm=(.48,.42)))
    entered=[]
    job=NS(effort=NS(error=None),seats=NS(samples=rows),cfg={},grip_ready=lambda:True,
           corrected_tip=lambda p,r:p,pose=lambda:(None,tip,np.eye(3)),
           arm=NS(read=lambda:{},watch=lambda:None,commanded_tip=lambda:tip,
                  go=lambda *a:entered.append(a[0])),status=lambda *a:None,log=lambda *a,**kw:None)
    assert insertion_guard.trim_at_rim(job,target,tip,tip,np.eye(3),now)
    np.testing.assert_allclose(entered[0],target.xyz+[0.,0.,.18],atol=1.e-9)
