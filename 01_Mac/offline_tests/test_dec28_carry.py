import numpy as np
from test_r816_initial_pose import desktop,send,wp

def test_same_aperture_manual_return(monkeypatch,tmp_path):
    d,b,c,out=desktop(monkeypatch,tmp_path,[11.9,6.18,-13.96,14.65,16.71,-35.88,15.26])
    try:
        send(d,'enable',recoverOnly=True,confirmed=True)
        d.next_action='usbInsert'
        prior=d.op.feedback
        def holding(**kw):
            s,t=prior(**kw)
            s['gripper'].update(active=True,mode=1,grasping=True,torque_limited=True,
                opening=.0326,goal_opening=0.,tau_nm=-.70,dq_rad_s=0.)
            return s,t
        monkeypatch.setattr(d.op,'feedback',holding)
        send(d,'initialPose',confirmed=True)
        assert not d.block and d.kind=='manual',out
        np.testing.assert_allclose(np.degrees(b.q),wp.INITIAL_DEG,atol=.01,err_msg=str(out)[-400:])
    finally:d.usb.close()
