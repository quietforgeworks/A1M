import numpy as np
import pytest

from r1_control.usbc import mating
from r1_control.usbc.alignment import axes
from r1_control.usbc.face_datum import FaceDatum, side_borders
from r1_control.usbc.geometry_usb import Target
from r1_control.usbc.insertion_guard import OutsideOffset
from test_r824_single_stroke import normal_insertion


def test_measures_sleeve_against_current_borders():
    im = np.full((250, 420), 210, np.uint8)
    im[30:200, 105:315] = 130
    left, right = np.array([[135., 165.], [285., 165.]])
    result = side_borders(im, left, right, np.array([0., -1.]),
                          np.array([219., 80.]), 0.)
    assert result is not None
    center, width, sleeve_offset = result
    assert abs(center[0]-210.)<1.
    assert abs(width-210.)<2.
    assert abs(sleeve_offset-9.)<1.


def test_outline_is_primary_for_a_registered_current_face():
    target = Target(np.array([[0.,0.,74.], [0.,20.,74.], [40.,0.,74.],
                              [40.,20.,74.], [20.,10.,74.]]), False)
    datum = FaceDatum()
    datum.corrections.extend(((1_000_000_000,.40,target.xyz), (1_035_000_000,.44,target.xyz)))
    adjusted = datum.final_target(target,1_060_000_000)
    assert adjusted is not target
    np.testing.assert_allclose(adjusted.xyz-target.xyz, .42*axes(target)[:,1])
    assert datum.final_target(target,1_200_000_000) is target


@pytest.mark.parametrize('gap_range', [(2.7,2.95), (1.68,1.75)])
def test_returns_to_insertion_after_one_outside_offset(monkeypatch,gap_range):
    sim = normal_insertion(monkeypatch, 'outside_offset')
    sim.job.cfg['_outline_datum'] = True
    original = mating.near_crossing
    interrupted = False

    def inject_once(job, q, now):
        nonlocal interrupted
        if not interrupted and job.engaged and job.arm.dispatched and gap_range[0]<sim.gap()<gap_range[1]:
            interrupted = True
            raise OutsideOffset('孔前相对偏移 0.52 mm')
        return original(job, q, now)

    monkeypatch.setattr(mating, 'near_crossing', inject_once)
    sim.run()
    sim.assert_completed()
    events = [r['event'] for r in sim.records]
    assert events.count('outside_correction_start') == 1
    assert events.count('outside_correction_complete') == 1
    assert events.count('seat_confirmed') == 1
