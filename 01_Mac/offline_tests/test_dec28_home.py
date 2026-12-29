from test_r816_initial_pose import desktop,send,wp
from r1_control.usbc.departure import needs_departure
from r1_control.usbc.geometry_usb import tip_pose,profile
import numpy as np
import pytest
START=[23.34871481,-2.34602825,-11.57028496,-.57632827,2.24989163,-33.67691365,7.36020502]
@pytest.mark.parametrize('home',[True,False])
def test_real_folded(monkeypatch,tmp_path,home):
    d,b,c,out=desktop(monkeypatch,tmp_path,START)
    try:
        opts=dict(initialPose=True) if home else dict(recoverOnly=True,workingClearance=True)
        send(d,'enable',confirmed=True,**opts)
        rec=d.op.startup_receipt
        assert d.kind=='manual' and not d.block,out
        assert not needs_departure(np.degrees(b.q)),out
        if home:
            assert rec['unfold']['continuous']
            assert len(rec['initial_pose']['stages'])==1
            np.testing.assert_allclose(tip_pose(np.degrees(b.q),profile())[0],wp.INITIAL_XYZ_MM,atol=.05)
        else:
            assert tip_pose(np.degrees(b.q),profile())[0][2]>=108
    finally:d.usb.close()

def test_recorded_start_delayed_following():
    from r1_control.cartesian_control import pace_cartesian_axes
    q=np.radians(START);q[[1,3]]=.02
    route=wp._route(q,q,wp.cartesian_goal(),.36,.5,depart=True)
    route.home_transfer=True
    samples=[q]*10
    rates=[]
    for _ in range(1200):
        ref,_,rate=route.next_sample(samples[-1],samples[-10],.01,.36,pace_cartesian_axes)
        rates.append(rate);samples.append(ref[0])
        if route.done:break
    assert route.done and .0<min(rates)<.99 and route.blocked_count==0
    np.testing.assert_allclose(samples[-1],wp.cartesian_goal(),atol=1e-7)
