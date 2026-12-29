from r1_control.auto_pick_native import legacy
legacy()
from r1_control.legacy_cart_motion import CartesianMotion
from r1_control.protection import limits
import numpy as np
import pytest
from phase_rules import stationary_tracking_ok
from types import SimpleNamespace as S
@pytest.mark.parametrize('limit,ok',[(2.35,True),(1.25,False)])
def test_j2_handoff(monkeypatch,limit,ok):
    monkeypatch.setitem(limits,'j2',limit)
    m=CartesianMotion.__new__(CartesianMotion)
    m.poll=lambda:None;m.telemetry=lambda _:None
    m.ctrl=S(state=lambda:None);m.monitor=S(accept=lambda _,**kw:kw['tracking'])
    for v in (1.25,1.5,1.95,np.full(7,1.25)):
        assert m.state(tracking=v)[1]==limit
    for phase in (None,'approach','test_lift','transfer','return'):
        e=np.zeros(7);e[1]=np.radians(1.46)
        assert bool(stationary_tracking_ok(phase,e))==ok
        e[1]=np.radians(2.36)
        assert not stationary_tracking_ok(phase,e)
