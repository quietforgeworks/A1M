import pytest,numpy as np
from r1_control.auto_pick_native import legacy
hw,*_=legacy()
@pytest.mark.parametrize('err',[2.3501,2.37])
def test_j2_controller_owns_motion(err):
    a=dict(mode="cartesian",j2_pacing_active=True)
    e=np.zeros(7);e[1]=err
    hw.check_tracking(a,e,2.35,True)
    for state,moving in [(a,False),(dict(a,j2_pacing_active=False),True),(dict(a,mode="joint"),True)]:
        with pytest.raises(hw.FeedbackError,match="J2"):hw.check_tracking(state,e,2.35,moving)
    e[3]=2.5
    with pytest.raises(hw.FeedbackError,match="J4"):hw.check_tracking(a,e,2.35,True)
