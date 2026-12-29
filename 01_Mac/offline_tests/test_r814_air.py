"""End-to-end air interruption replay on the real task and virtual arm."""
from types import SimpleNamespace as NS
import numpy as np
import pytest
import test_rt123_flow as flow
from r1_control.usbc import insertion_guard as guard
from r1_control.usbc.grasp_reference import predict
from r1_control.rev123_path import RobotunePath

@pytest.mark.parametrize('kind',['持续高阻力','推进时横向偏离孔轴','插头与孔口发生相对侧移','沿轴动作中出现相对滑移，重新判定啮合'])
def test_air_breaks_do_not_use_up_contact_retries(monkeypatch,kind):
    old=guard.StrokeMonitor.check
    interrupted=[]
    def check(self,now):
        old(self,now)
        if self.carrier is not None and self.axis[2]>0 and now-self.start>.485 and not interrupted:
            interrupted.append(now)
            raise (flow.tasks.GripChanged if '滑移' in kind else guard.Blocked)(kind)
    monkeypatch.setattr(guard.StrokeMonitor,'check',check)
    pose=flow.entry_pose
    monkeypatch.setattr(flow,'entry_pose',lambda cfg:pose(cfg,5.2,0.,0.))
    s=flow.SimClock(monkeypatch,'air')
    s.usb.frames=10
    s.run()
    events=[r['event'] for r in s.records]
    assert events.count('outside_interruption')==events.count('outside_verified')==1
    assert 'blocked_insert' not in events
    assert s.job.contact_retries==0
    assert not any(r.get('withdraw') for r in s.records)
    assert events.count('released')==events.count('lifted')==1
    assert events.index('outside_verified')<events.index('crossed_rim')<events.index('released')
    assert min(z for _,_,z,_ in s.trajectory)>-5.8

@pytest.mark.parametrize('values,expected',[
    ((923.32,443.11,.92,53.45,-.31,-52.54,40.,.89,.88),[152.5,-.13,4.53]),
    ((941.96,448.67,-.31,78.47,.24,-18.8,42.4,.78,.91),[156.56,2.17,6.82]),
    ((924.30,432.40,.65,53.3,-.32,-52.5,40.,.87,.91),[152.50,-.03,3.14])])
def test_demonstrated_geometry(values,expected):
    fit=predict(values,100)
    np.testing.assert_allclose(fit.xyz,expected,atol=.12)

def test_speed_only_ramps_after_a_capture_signal():
    r=RobotunePath.__new__(RobotunePath)
    r.axis=np.array([0.,0.,1.]);r.elapsed=0.
    r.peaks=np.ones((3,7))*.01;r.limits=np.ones((3,7))*2.
    r.compliance=NS(capture_ready=False)
    r.capture_time=0.;r.capture_started=False
    assert r.set_capture_clock(.66)
    assert all(r.capture_scale(.01)==.66 for _ in range(90))
    r.compliance.capture_ready=True
    rate=np.array([r.capture_scale(.01) for _ in range(90)])
    assert np.min(np.diff(rate))>=-1.e-9 and rate.max()<=1.+1e-9
    assert rate[0]<.661 and rate[-1]==pytest.approx(1.)

