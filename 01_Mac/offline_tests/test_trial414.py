from types import SimpleNamespace as S
from r1_control.auto_pick_native import legacy
legacy()
from geometry import trial_fraction
import pytest
def test_trial():
    task=S(kind='battery',lift=lambda u:u*u,pose=lambda q:([0,0,47+135*q],None))
    f=trial_fraction(task)
    assert 100<=135*f*f<100.01
    assert trial_fraction(S(kind='roll'))==.5
    task.lift=lambda u:0.
    with pytest.raises(RuntimeError):trial_fraction(task)
