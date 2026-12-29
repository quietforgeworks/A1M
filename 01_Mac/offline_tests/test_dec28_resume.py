from test_r816_initial_pose import desktop,send,wp
import numpy as np
import pytest

@pytest.mark.parametrize("pose",[
[71.41,128.66,103.95,65.96,-1.2,-6.67,-12.35],
[154.887,178.9071,171.941,-2.94417,2.105,-38.37357,-11.549],
[146.65,176.02,165.07,11.79,4.74,-32.98,-9.21],
[154.87,163.56,182.32,47.13,-9.38,-38.09,-12.78]])
def test_transfer_while_aperture_steady(monkeypatch,tmp_path,pose):
    d,b,c,out=desktop(monkeypatch,tmp_path,pose)
    try:
        send(d,'enable',recoverOnly=True,confirmed=True)
        prior=d.op.feedback
        hits=[]
        def jitter(**kw):
            s,t=prior(**kw)
            if d.arm._cartesian_trajectory is not None:
                hits.append(t[-1])
                if len(hits)%17<2:s['gripper']['dq_rad_s']=.15
            return s,t
        monkeypatch.setattr(d.op,'feedback',jitter)
        send(d,'initialPose',confirmed=True)
        assert len(hits)>30,out
        np.testing.assert_allclose(np.degrees(b.q),wp.INITIAL_DEG,atol=.01,err_msg=str(out)[-320:])
    finally:d.usb.close()

def test_real_aperture_change_cancels(monkeypatch,tmp_path):
    d,b,c,out=desktop(monkeypatch,tmp_path,[146.65,176.02,165.07,11.79,4.74,-32.98,-9.21])
    try:
        send(d,'enable',recoverOnly=True,confirmed=True)
        prior=d.op.feedback
        def changed(**kw):
            s,t=prior(**kw)
            if d.arm._cartesian_trajectory is not None:s['gripper']['opening']+=.03
            return s,t
        monkeypatch.setattr(d.op,'feedback',changed)
        send(d,'initialPose',confirmed=True)
        assert d.arm._cartesian_trajectory is None
        assert any('夹爪状态变化' in x.get('detail','') for x in out),out
    finally:d.usb.close()
