from types import SimpleNamespace as NS
from unittest.mock import Mock,patch
import numpy as np
import pytest
from test_r813_guard_recovery import job_at,window
from r1_control.usbc.scene_transfer import displaced_before_retry
from r1_control.usbc.tasks import retry_projection
from r1_control.usbc.tracking import supported_port
import time

def fixture():
    j=job_at(3.,3.,[0,0,0])
    j.target=NS(xyz=np.array([0.,0.,75.]),points=np.array([[0,0,75],[0,1,75],[1,0,75],[1,1,75]]))
    j.corrected_tip=lambda p,r:p
    tr=Mock(cam=j.d.cam)
    tr.sample.return_value=np.array([322.,309.])
    s=NS(cam=j.d.cam,face=NS(recenter_only=True,measured_marks=4,center=np.array([150.,566.])),
         held=(None,np.array([909.,528.])),seat=None,live=lambda:True,scene=NS(ns=10**9))
    return j,tr,s

@pytest.mark.parametrize('block',['engaged','contact_sent','axial_latched','crossed_rim','hold_for_contact','finishing','blocked',None])
def test_shift(block):
    j,tr,s=fixture()
    if block:setattr(j,block,True)
    with patch('r1_control.usbc.scene_transfer._free',return_value=block!='blocked'):
        assert displaced_before_retry(j,tr,s,10**9) is (block is None)
    assert (j.target is None)==(block is None)
    j.arm.go.assert_not_called()

def test_recheck():
    j,tr,s=fixture()
    j.edge_mode=True;j.free_observation=lambda:True;j.face_fit=object()
    j.seats=NS(samples=[x.seat for x in window(j.d.cam,150.,28.)])
    j.axis_geometric=(.24,-.32)
    j.contact_start=None
    assert retry_projection(j,np.array([0,0,78.]),j.target,3.,time.monotonic_ns())
    assert j.recenter_once and not j.seats.samples
    assert not retry_projection(j,np.array([0,0,78.]),j.target,3.,time.monotonic_ns())
    j.arm.go.assert_not_called()

def test_dark_cable():
    im=np.full((480,640,3),210,np.uint8)
    im[320:332,74:88]=110
    assert not supported_port(im,NS(source='port',xy=np.array([81.,326.])))
