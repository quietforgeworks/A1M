from test_r816_initial_pose import wp,desktop,send
import numpy as np

def test_teaching_reference(monkeypatch,tmp_path):
    start=[3.94205734,-2.33744527,-5.7079225,-.95795858,1.99662822,-34.993214,-9.89245]
    d,b,c,out=desktop(monkeypatch,tmp_path,start)
    try:
        send(d,'enable',confirmed=True,initialPose=True)
        receipt=d.op.startup_receipt
        assert receipt['unfold']['continuous'],out
        stage,=receipt['initial_pose']['stages']
        assert stage['gated_ticks']==0 and stage['max_step_s']>0
        np.testing.assert_allclose(np.degrees(b.q),wp.INITIAL_DEG,atol=.1)
    finally:d.usb.close()
