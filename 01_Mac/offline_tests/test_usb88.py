import time
from types import SimpleNamespace as Ns
from unittest.mock import Mock,patch
import numpy as np
import pytest
from r1_control.usbc.precision import consistent_pair,approach_locked,corridor
from r1_control.usbc.tasks import Insert,Changed
from r1_control.usbc.geometry_usb import Target,profile
from r1_control.usbc.alignment import tool_rotation
from r1_control.usbc.edge import tracked_edge
from r1_control.usbc.vision import Face

def test_edge():
    a=np.array([[840.,610.],[990.,611.]])
    assert consistent_pair([a,a,a+10]) is None
    assert np.allclose(consistent_pair([a+10,a,a+1]),a+.5)
    assert consistent_pair([a,a*np.nan]) is None
    assert tracked_edge(np.zeros((1080,1920,3),np.uint8),Face(np.vstack((a,a)),a.mean(0),False,0),Face) is None

@pytest.mark.parametrize('args',[(.36,0,5,0,0),(0,.27,5,0,0),(0,0,6.01,0,0),(0,0,3.5,0,0),(0,0,5,1.2,0),(0,0,5,0,1.2)])
def test_bounds(args):
    assert not corridor(*args)

def fixture():
    j=Insert.__new__(Insert)
    j.cfg=profile()
    j.target=Target(np.array([[-10.,-16,74],[10,-16,74],[-10,16,74],[10,16,74],[0,0,74]]),False)
    r=tool_rotation(j.target,np.eye(3),j.cfg)
    j.pose=lambda:(None,np.array([.05,.03,79.]),r)
    j.arm=Mock()
    j.log=j.status=Mock()
    j.edge_mode=True;j.engaged=False;j.seats=Ns(samples=[])
    j.approach_sample=(time.monotonic()-.4,j.target.xyz.copy(),j.target.angle)
    return j

def test_locked():
    j=fixture()
    assert not j.align(2.5)
    p,r,rate=j.arm.go.call_args.args
    np.testing.assert_allclose(p,[.05,.03,75.5])
    np.testing.assert_allclose(r,j.pose()[2])
    assert rate==.25
    j.approach_since-=4
    with patch("r1_control.usbc.tasks.retry_after_contact") as retry:
        assert not j.align(2.5)
        retry.assert_called_once_with(j,"入口前轴向进度停滞",precontact=True)
    j.arm.go.assert_called_once()

def test_motion():
    j=fixture()
    t=time.monotonic()
    assert not approach_locked((t-2,j.target.xyz,0),j.target,t)
    assert not approach_locked((t-.3,j.target.xyz+1,j.target.angle),j.target,t)

def test_contact_does_not_repeat():
    j=fixture()
    j.finishing=False;j.contact_sent=True
    j.contact_start=(np.array([0.,0.,80.]),np.array([0.,0.,1.]))
    j.stroke_stage=0
    assert not j.advance()
    j.check_since-=4
    with pytest.raises(RuntimeError,match='停滞'):j.advance()
    j.arm.go.assert_not_called()
