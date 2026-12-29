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

@pytest.mark.parametrize('cross',[.1011,.246,.6794,.7654])
def test_retry_is_on_new_line_without_depth_accumulation(cross):
    n=np.array([0.,.04,1.]);n/=np.linalg.norm(n)
    goal=n*4.8
    origin=n*2.42+[cross,0.,0.]
    cmd=origin+[.22,.14,.12]
    adjusted=remaining_lift(origin,cmd,goal,n)
    final=axial_reference(origin,cmd,adjusted,-n)
    np.testing.assert_allclose(final,cmd+n*((goal-cmd)@n),atol=1e-9)
    assert abs((final-goal)@n)<1e-10

@pytest.mark.parametrize('origin',[[.851,0.,2.],[0.,0.,5.],[np.nan,0.,0.]])
def test_reject_unsafe_restart(origin):
    with pytest.raises(Unreachable):
        remaining_lift(np.array(origin),np.array(origin),np.array([0.,0.,4.8]),np.array([0.,0.,1.]))

def test_attended_monitor_passes_six_windows_and_pause_does_not_repeat_move():
    j,faces=setup(1.75,[(.1,[0.,0.,0.],0.,0.)]*10)
    j.slip_tracker=object();j.attended_recheck=True
    j.slip_mm=np.zeros(2);j.grip_slip=NS(rotation_deg=0.,status="stable")
    j.d.cancel=NS(wait=Mock(side_effect=StopRequest('用户暂停')))
    go=Mock(side_effect=guard.Blocked('持续高阻力'))
    with pytest.raises(StopRequest):retry(j,faces,go)
    assert j.fresh.call_count>=21
    go.assert_called_once();j.jaw.assert_not_called()
    assert '_precontact_recover' not in j.cfg

def test_snapshot_only_no_bus_or_lock_no_duplicate_or_stale_refresh():
    camera=object()
    s,shot=sample(5.,camera)
    shot.wrist.ns=time.monotonic_ns()
    from dataclasses import replace
    s=replace(s,stamp=shot.wrist.ns)
    saved=s.tip.copy()
    def snap(t):
        return NS(gripper_ready=True,all_arm_ready=True,gripper=NS(q=.04),
                  arm=tuple(NS(q=x,stamp_ns=t) for x in np.deg2rad(JOINTS)))
    ctrl=NS(_snapshot=snap(123),_stop_unconfirmed=None,_stale_channels=[],_gripper_wrap_offset=0.,
            config=NS(gripper=NS(open_rad=1.,closed_rad=0.)),_gripper_active=True)
    host=NS(arm=ctrl,cam=camera,usb=NS(latest=shot,world_sample=s,occupied=False,pull_locked=False),
            active_action='usbInsert',kind='manual',next_action='',block=False)
    reader=PoseFeed()
    first=reader.read(host)
    assert len(first['modelPose'])==27
    assert reader.read(host) is None
    ctrl._snapshot=None
    assert reader.read(host) is None
    ctrl._snapshot=snap(124)
    ctrl._stale_channels=[1]
    assert reader.read(host) is None
    ctrl._stale_channels=[]
    assert reader.read(host)['poseTick']>first['poseTick']
    np.testing.assert_array_equal(s.tip,saved)

@pytest.mark.parametrize('along,across,gap',[(.717,.493,1.919),(-.485,.567,2.163),(-.174,.541,2.245),(-.22,.698,1.643)])
def test_attended_reacquires_then_confirms_before_release(monkeypatch,along,across,gap):
    import test_rt123_flow as flow
    pose=flow.entry_pose
    monkeypatch.setattr(flow,'entry_pose',lambda cfg:pose(cfg,gap,-along,-across))
    sim=flow.SimClock(monkeypatch,'entry_repair')
    sim.usb.frames=10
    sim.job.attended_recheck=True
    sim.run()
    events=[x['event'] for x in sim.records]
    assert events.index('precontact_reobserve')<events.index('seat_confirmed')<events.index('released')
    assert len(sim.press_starts)==len(sim.grip_calls)==events.count('lifted')==1
    assert abs(sim.grip_calls[0][2]+5.5)<.14
    sim.assert_rev123()
