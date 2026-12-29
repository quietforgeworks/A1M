import pytest,numpy as np
from r1_control.auto_pick_native import legacy
legacy()
from hardware import tracking_error_deg
from r1_control.controller import pace_j2
from r1_control.protection import limits

@pytest.mark.parametrize('speed',[.09,.207,.36,1.5])
@pytest.mark.parametrize('sign',[-1,1])
def test_reversal(speed,sign,monkeypatch):
    monkeypatch.setitem(limits,'j2',2.35)
    measured=np.zeros(7);q=measured.copy()
    step=np.radians(speed*180/np.pi/85)
    d=sign*np.full(7,step)
    for _ in range(80):q=pace_j2(q,q+d,measured,cycle_step=step)
    assert abs(np.degrees(q[1]))+.02<2.35
    assert np.ptp(q)<1.e-9
    assert np.allclose(pace_j2(q,q-d,measured,cycle_step=step),q-d)
    assert np.allclose(pace_j2(q,q+d,q,cycle_step=step),q+d)

def test_rounded_boundary():
    assert tracking_error_deg([dict(tracking_error_deg=2.3498)],[2.352])[0]<2.35
    assert tracking_error_deg([dict(tracking_error_deg=-2.3502)],[2.349])[0]>2.35
