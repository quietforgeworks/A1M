import numpy as np,pytest
from r1_control.controller import pace_cartesian_axes
from r1_control.protection import limits
@pytest.mark.parametrize("i",range(7))
@pytest.mark.parametrize("sign",[-1,1])
def test_follow(i,sign,monkeypatch):
    monkeypatch.setitem(limits,'tracking',2.5)
    q=np.zeros(7);m=q.copy();m[i]=np.radians(sign*3.37556)
    step=np.full(7,sign*.003)
    result,axis=pace_cartesian_axes(q,q-step,m,.003)
    assert axis==i and np.allclose(result,q)
    assert np.allclose(pace_cartesian_axes(q,q+step,m,.003)[0],q+step)
    assert np.allclose(pace_cartesian_axes(q,q-step,q,.003)[0],q-step)
