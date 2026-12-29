from types import SimpleNamespace as S
from r1_control.auto_pick_native import legacy
import pytest
legacy()
from workflow import JobFlow

def test_refine_without_reissue():
    from r1_control.cartesian_pacing import CannotRoute
    m=S(poll=lambda:None,log=S(note=lambda *a,**kw:None),set_task_geometry=lambda t:None)
    f=JobFlow(m,lambda *a:None);f.task=S(kind='battery');steps=[]
    def attempt(v,row,limit):
        steps.append(limit)
        if limit>2:raise CannotRoute('gap')
    f._correct_hover=attempt
    f.correct_hover(None,None)
    assert steps==[4.,3.,2.]
    def after_write(*args):
        m.write_budget=2
        raise CannotRoute('already moved')
    f._correct_hover=after_write
    with pytest.raises(CannotRoute):f.correct_hover(None,None)
