import numpy as np
import pytest
from test_r816_initial_pose import desktop,send
@pytest.mark.parametrize('j4', [-2.99,-3.01,-2.97])
def test_upper_fold_native_enable(monkeypatch,tmp_path,j4):
    q=[154.89,178.84,176.36,j4,11.85,-39.49,-2.51]
    d,b,c,out=desktop(monkeypatch,tmp_path,q)
    try:
        send(d,'enable',recoverOnly=True,workingClearance=True,confirmed=True)
        assert d.kind=='manual' and not d.block,out
        assert d.op.startup_receipt['sdk_axes']==(1,4)
        assert np.all(np.diff([row[3].q for row in b.log if row[3].mode])>=-1e-8)
        np.testing.assert_allclose(b.q[3],.02,atol=1e-6)
    finally:d.usb.close()

@pytest.mark.parametrize("pose",[[148.8,178.86,173.99,-3.56,7.95,-36.03,-7.03],[135.64,178.89,171.83,-3.57,7.93,-36.02,-7.04],[154.89,163.47,182.37,47.14,-9.37,-37.9,-12.7],[153.75,178.93,185.05,-2.84,-9.42,-35.0,-12.61],[154.89,178.84,176.36,-2.99,11.85,-39.49,-2.51],
 [154.87,176.41,175.53,6.45,13.38,-41.06,-2.47]])
def test_direct_home_from_upper_fold(monkeypatch,tmp_path,pose):
    from test_r816_initial_pose import wp
    d,b,c,out=desktop(monkeypatch,tmp_path,pose)
    try:
        send(d,'enable',initialPose=True,confirmed=True)
        assert d.kind=='manual' and not d.block,out
        np.testing.assert_allclose(np.degrees(b.q),wp.INITIAL_DEG,atol=.01,err_msg=str(out)[-400:])
        assert len(d.op.startup_receipt['initial_pose']['stages'])==1
    finally:d.usb.close()

def test_drag_force(monkeypatch,tmp_path):
    from test_rt123_native import Q
    d,b,c,out=desktop(monkeypatch,tmp_path,Q)
    try:
        send(d,'enable',recoverOnly=True,confirmed=True)
        d.arm.set_mode('guide')
        c.sleep(.15)
        cmd=b.log[-1]
        np.testing.assert_allclose([x.tau for x in cmd],d.arm._rt.core.gravity(b.q),atol=.0001)
        assert np.all([x.kd for x in cmd]>=d.arm._rt.params['kd_max'])
    finally:d.usb.close()
