from types import SimpleNamespace as NS
import pytest
from r1_control.usbc.camera_priority import wrist_owns
from r1_control.usbc.scene_transfer import take_over
from r1_control.usbc.scene_guidance import guide

@pytest.mark.parametrize("weak",[True,False])
def test_wrist_interrupts_active_global_and_owns_short_gaps(weak):
    cam=object()
    def shot(ms,visible):
        return NS(cam=cam,wrist=NS(ns=10**9+ms*10**6,age=.03),face=NS(recenter_only=weak) if visible else None)
    j=NS(occupied=False,engaged=False,contact_sent=False,hold_for_contact=False,finishing=False,contact_start=None,baseline=None,effort=NS(error=None),_scene_transfer=NS(active=True),global_hits=2)
    a=shot(0,True)
    assert not take_over(j,[a],a.wrist.ns+20)
    assert not guide(j,a,None,None,a.wrist.ns+20)
    assert j._scene_transfer is None and j.global_hits==0
    assert wrist_owns(j,shot(240,False))
    assert not wrist_owns(j,shot(350,False))
    assert wrist_owns(j,shot(382,True))
    assert wrist_owns(j,shot(686,True))

