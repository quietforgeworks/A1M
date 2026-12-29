import pytest

from hardware import StopRequest
from test_rt123_flow import SimClock


def normal_insertion(monkeypatch, case):
    sim = SimClock(monkeypatch, case)
    sim.job.single_stroke = True
    sim.job.cfg.update(_servo_entry=True, _single_stroke=True)
    return sim


def test_normal_insertion_uses_one_continuous_stroke(monkeypatch):
    sim = normal_insertion(monkeypatch, 'normal')
    sim.run()
    sim.assert_completed()
    assert len(sim.press_starts) == 1
    strokes = [r for r in sim.records if r['event'] == 'dispatch'
               and r['axial_reference'] and not r['withdraw']]
    assert len(strokes) == 1
    assert strokes[0]['interpolation'] == 'septic_C3'


def test_normal_insertion_holds_when_blocked_without_retry(monkeypatch):
    sim = normal_insertion(monkeypatch, 'obstruction')
    tick=sim.tick
    def cancel_after_observation():
        tick()
        if sim.job.seat_review_only and sim.monotonic()-sim.press_starts[0][0]>.80:
            sim.cancel.set()
    monkeypatch.setattr(sim,'tick',cancel_after_observation)
    with pytest.raises(StopRequest, match='暂停'):
        sim.run()
    sim.assert_held()
    assert len(sim.press_starts) == 1
    assert not any(r['event'] == 'dispatch' and r['withdraw'] for r in sim.records)
