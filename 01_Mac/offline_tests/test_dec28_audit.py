import numpy as np
from types import SimpleNamespace as NS
from r1_control.usbc import departure as dep,geometry_usb as geo,cartesian
from r1_control import initial_pose as home
from transfer import OBS
import pytest

LOW=np.array([123.943,52.834,85.456,66.209,-108.856,-39.366,-66.541])

def test_low_j6_uses_level_vertical_raise():
    cfg=geo.profile()
    route,xyz,r=dep.wrist_route(LOW,LOW,cfg,.04,.12)
    xyzs=home.geometry_core().batch_fk(route.samples[:,0],OBS,cartesian.tool_frame(cfg))[:,:3]*1000+[0.,0.,26.]
    assert np.all(np.diff(xyzs[:,2])>=-.01) and xyzs[-1,2]>=108.
    assert np.linalg.norm(xyzs[:,:2]-xyzs[0,:2],axis=1).max()<.50
    assert route.wrist_exit and not dep.needs_departure(np.degrees(route.goal))
    assert np.min(np.diff(route.samples[:,0,5]))>=-1.e-9
    with pytest.raises(RuntimeError):dep.vertical_escape(LOW,LOW,dict(cfg,face_z_mm=83.),.04,.12)

def test_mid_fold_uses_one_validated_turn():
    a=np.radians([149.193,133.744,163.576,46.45,5.744,-34.8,-6.174])
    route=home.plan_next(a,a,.4,.36)
    np.testing.assert_allclose(route.goal,home.cartesian_goal(),atol=1.e-6)
    home.verify_usb_trace(np.degrees(route.samples[:,0]),'复测')

@pytest.mark.parametrize('mm',[-4.,-3.,-1.,1.,3.,4.])
def test_common_translation_after_engagement(monkeypatch,mm):
    from test_rt123_flow import SimClock
    sim=SimClock(monkeypatch,'together_3')
    sim.side_amplitude=mm
    sim.run()
    sim.assert_completed()
    assert not any(stage=='withdraw' for _,stage,_,_ in sim.trajectory)
    assert max(row[-1] for row in sim.shifts if row[0]<sim.grip_calls[0][0])<.20
    assert any(r['event']=='matched_motion' for r in sim.records)
    assert sum(r['event']=='released' for r in sim.records)==1
