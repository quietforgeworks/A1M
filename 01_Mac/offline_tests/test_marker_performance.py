from pathlib import Path
import numpy as np
import pytest

from r1_control.auto_pick_native import legacy
from r1_control.cartesian_pacing import predict_native_leg
from r1_control.config import load_config
from r1_control.kinematics import ArmKinematics
from r1_control.marker_clearance import batch_poses, certify_clearance, jacobians
from r1_control.marker_forecast import native_marker_leg, _native_solver

ROOT=Path(__file__).resolve().parents[1]
STARTS=(
    [26.,92.21,13.45,44.37,7.44,10.73,.85],
    [8.54,91.02,-3.37,43.1,6.27,11.05,1.61],
    [41.73,86.21,28.87,64.64,6.23,-14.88,4.97],
)


def test_batch_clearance_uses_same_legacy_kinematics():
    legacy()
    from clearance import _poses
    from model import sigma
    rng=np.random.default_rng(532)
    sample=np.radians(np.repeat(np.array(STARTS),20,axis=0)+rng.normal(0,2,(60,7)))
    r,p=batch_poses(sample,19.8)
    old_r,old_p=_poses(sample,19.8)
    np.testing.assert_allclose(r,old_r,atol=1e-12)
    np.testing.assert_allclose(p,old_p,atol=1e-9)
    np.testing.assert_allclose(np.linalg.svd(jacobians(r,p),compute_uv=False)[:,-1],
                               [sigma(q) for q in sample],atol=1e-12)


def test_native_forecast_and_certificate_match_original_limits():
    if _native_solver() is None:
        pytest.skip("该运行环境使用 Python 后备求解器")
    legacy()
    from wrist import grip,tool
    from geometry import _ik,OBS
    from clearance import ENV,sweep,obb
    kin=ArmKinematics.from_config(load_config(ROOT/"config/profile.yaml").get_arm("arm3"))
    limits=dict(self=7.,shoulder=4.,desk=5.,left=30.,sv=.029,margin=2.)
    env={k:ENV[k] for k in ("desk","left")}
    compiled=0
    for start in map(np.array,STARTS):
        for delta in ([0,0,100],[0,0,35],[4,-3,0]):
            try:
                ref=_ik(grip(start)+delta,tool(start)[:3,:3],start)
                kwargs=dict(rate=100,peak=.05175,floor_m=-.05,timeout=45,poll=lambda:None)
                _,slow=predict_native_leg(kin,start,ref,**kwargs)
            except (ValueError,RuntimeError):
                continue
            test=native_marker_leg(kin,start,ref,**kwargs)
            if test is None:
                continue
            _,fast=test
            np.testing.assert_allclose(slow,fast,atol=5e-7)
            compiled+=1
            for bias in (0.,OBS):
                path=np.radians(fast)+bias
                old=sweep(path,19.8,env=env)
                if certify_clearance(path,19.8,env,limits):
                    assert all(distance>limits.get(key,12.) for key,(distance,_,_) in old.items())
    assert compiled>=5
    obstacle={"test":obb(-500,500,-500,500,-500,500)}
    definitely_collides=np.tile(np.radians(STARTS[0]),(32,1))
    assert not certify_clearance(definitely_collides,19.8,obstacle,limits)
