from concurrent.futures import Future
from itertools import chain
from types import SimpleNamespace as S

import numpy as np
import pytest

import paper_ring_flow as paper


@pytest.mark.parametrize("drift,shift,ready,reuse",[
    (.2,.2,True,True),(1.3,.2,True,False),(.2,3.0,True,False),(.2,.2,False,False),
])
def test_only_matching_completed_prefetch_reaches_dispatch(monkeypatch,drift,shift,ready,reuse):
    flow=paper.PaperRingFlow.__new__(paper.PaperRingFlow)
    flow.index=0
    events=[]
    flow.m=S(log=S(note=lambda key,**_:events.append(key)))
    nominal=np.array([30.,98.,20.,53.,-15.,-20.,-25.])
    start=nominal+drift
    aim=np.array([-80.,-260.])
    layout=np.array([aim,aim+[0,-90],aim+[140,0],aim+[140,-90]])
    old=dict(center=aim,layout_xy=layout)
    current=dict(center=aim+shift,layout_xy=layout+shift)
    future=Future()
    end=nominal+np.array([0.,2.,0.,5.,0.,0.,0.])
    if ready:
        future.set_result((np.linspace(nominal,end,81),{}))
    flow.delivery_prefetch=(old,nominal,aim,future)
    monkeypatch.setattr(paper,"replace",lambda _,**kwargs:S(**kwargs))
    real_solves=[]

    def build_live():
        real_solves.append(True)
        yield "live route"
    route=next(chain(flow.prepared_carry(S(park=nominal),current,start,aim+shift),build_live()))
    if reuse:
        assert not real_solves
        np.testing.assert_allclose(route.carry(0.),start)
        np.testing.assert_allclose(route.carry(1.),end)
        assert events==["paper_prefetch_matched"]
    else:
        assert route=="live route" and real_solves==[True]
        assert events==["paper_prefetch_replanned_from_live"]
