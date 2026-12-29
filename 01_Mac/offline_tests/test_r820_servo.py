"""No serial port, camera or real arm."""
import time
from types import SimpleNamespace as NS
from unittest.mock import Mock
import numpy as np
import pytest
from hardware import StopRequest
from r1_control.usbc.pose_feed import PoseFeed
from r1_control.usbc import insertion_guard as guard
from r1_control.usbc.cartesian import remaining_lift,axial_reference,Unreachable
from test_r815_retreat import setup,retry
from test_r816_model import sample,JOINTS

@pytest.mark.parametrize('along,across,gap',[(.717,.493,1.919),(-.485,.567,2.163),(-.174,.541,2.245),(-.22,.698,1.643)])
def test_attended_reacquires_then_confirms_before_release(monkeypatch,along,across,gap):
    import test_rt123_flow as flow
    pose=flow.entry_pose
    monkeypatch.setattr(flow,'entry_pose',lambda cfg:pose(cfg,gap,-along,-across))
    sim=flow.SimClock(monkeypatch,'entry_repair')
    sim.usb.frames=10
    from r1_control.usbc import approach_servo
    monkeypatch.setattr(approach_servo,"time",sim)
    sim.job.attended_recheck=True;sim.job.cfg["_servo_entry"]=True
    sim.run()
    events=[x['event'] for x in sim.records]
    assert events.index('precontact_reobserve')<events.index('seat_confirmed')<events.index('released')
    assert len(sim.press_starts)==len(sim.grip_calls)==events.count('lifted')==1
    assert abs(sim.grip_calls[0][2]+5.5)<.14
    sim.assert_rev123()
