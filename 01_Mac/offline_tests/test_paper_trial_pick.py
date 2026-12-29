import numpy as np
import pytest

import geometry
from r1_control.paper_pick_calibration import trial_pick_xy


def test_trial_projection_matches_recorded_pair():
    observed=trial_pick_xy({"cap":[326.7792207792208,310.5],"z":50.5},(480,640))
    wrist=np.array([-42.96067384135319,-261.6529150562912])
    assert np.linalg.norm(observed-wrist)<4.


@pytest.mark.parametrize("obj,shape", [
    ({"z":50.5},(480,640)),
    ({"cap":[320.,300.],"z":0.},(480,640)),
    ({"cap":[320.,300.],"z":50.5},(720,1280)),
    ({"cap":[-1.,470.],"z":50.5},(480,640)),
])
def test_trial_pick_holds_without_a_supported_calibrated_target(obj,shape):
    with pytest.raises(ValueError):
        trial_pick_xy(obj,shape)


def test_six_ring_uses_trial_projection_without_offset_and_wrist_still_wins(monkeypatch):
    def record(_scene,_obj,_box,_park,center,_prior,_poll):
        yield center
    monkeypatch.setattr(geometry,"paper_battery_candidates",record)
    obj={"center":np.array([-31.,-309.])}
    box={"paper_ring":True,"trial_pick_xy":np.array([-40.,-279.])}
    trial=next(geometry._battery_candidates(None,obj,box,None))
    np.testing.assert_array_equal(trial,box["trial_pick_xy"])
    wrist=np.array([-42.,-280.])
    confirmed=next(geometry._battery_candidates(None,obj,box,None,observed=wrist))
    np.testing.assert_array_equal(confirmed,wrist)
    np.testing.assert_array_equal(obj["center"],[-31.,-309.])


def test_finite_projection_outside_video_sample_window_reaches_planner():
    from r1_control.paper_pick_calibration import _projection

    xyz=np.array([.101,-.365,.0505,1.])
    uvw=_projection()@xyz
    target=trial_pick_xy({"cap":uvw[:2]/uvw[2],"z":50.5},(480,640))
    np.testing.assert_allclose(target,xyz[:2]*1000.,atol=1e-6)


def test_battery_geometry_uses_calibrated_aim_instead_of_legacy_33mm_gate(monkeypatch):
    from types import SimpleNamespace as S

    src=np.array([-90.88787545,-341.92542062])
    aim=np.array([-100.68282437,-308.35950812])
    q=np.zeros(7)
    path=lambda _:q
    task=S(kind="battery",obj={"center":src},box={"paper_ring":True,"trial_pick_xy":aim},
           opened=.56,grip=np.r_[aim,37.5],pose=lambda _:(None,np.eye(3)),
           hold=q,details={},offset=aim-src,env={},approach=path,descend=path,lift=path,carry=None)
    calls=[]
    monkeypatch.setattr(geometry,"verify_segment",
                        lambda *a,**kw:calls.append(a[3]) or {})
    geometry.check_battery(task)
    assert calls==["approach","lower","lift"]
    task.grip=task.grip+[3.,0.,0.]
    with pytest.raises(RuntimeError,match="逆解未到达"):
        geometry.check_battery(task)
