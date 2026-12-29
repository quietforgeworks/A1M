from test_r816_initial_pose import desktop,send,CASES,wp
import pytest
import numpy as np
@pytest.mark.parametrize('pose',CASES)
def test_relaxed_recover_only(monkeypatch,tmp_path,pose):
    d,b,c,out=desktop(monkeypatch,tmp_path,pose)
    try:
        send(d,'enable',recoverOnly=True,confirmed=True)
        assert d.kind=='manual' and b.mode==1 and not d.block,out
        rec=d.op.startup_receipt
        assert 'initial_pose' not in rec and 'unfold' not in rec
        np.testing.assert_allclose(np.degrees(b.q),rec['q_target_deg'],atol=.01)
    finally:d.usb.close()
def test_stationary(monkeypatch,tmp_path):
    d,b,c,out=desktop(monkeypatch,tmp_path,wp.INITIAL_DEG)
    try:
        send(d,'enable',stationaryOnly=True,confirmed=True)
        assert d.kind=='manual' and b.mode==1 and not d.block,out
        np.testing.assert_allclose(np.degrees(b.q),wp.INITIAL_DEG,atol=.01)
    finally:d.usb.close()
def test_auto_closeup():
    from test_r816_model import sample,render,JOINTS,monotonic_ns
    s,w=sample(39)
    arm=render.MeasuredArm(monotonic_ns(),tuple(JOINTS),.05,1,aligning=True)
    row=render.Overview().fields(w,s,arm)
    assert len(row['modelPose'])==27 and 'X ' in row['modelNote'] and 'Y ' in row['modelNote']
