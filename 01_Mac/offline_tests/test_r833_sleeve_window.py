"""Upper edge recovery when the first visible wall pair is below the top."""
import numpy as np
import pytest
from r1_control.usbc.grip_pose import _sleeve_top


def signal(*peaks):
    row=np.arange(340,dtype=float)
    inside=np.full_like(row,40.)
    for peak,height in peaks:
        inside+=height*(1.+np.tanh((row-peak)/2.))/2.
    grad=np.gradient(inside)
    return inside,grad,grad.copy()


@pytest.mark.parametrize('first,peak,n,rms',[
    (155,119,16,.1501),  # frame 744, old lower bound 122
    (152,118,17,.1475),  # frame 755, old lower bound 119
    (155,113,14,.49),    # first row of the additional band
    (155,121,14,.49),    # last row of the additional band
    (155,122,12,.68),    # original lower bound still uses the original fit
    (102,154,13,.80),    # earlier cable ridge, late valid rise
])
def test_recovers_measured_edge_only(first,peak,n,rms):
    assert _sleeve_top(*signal((peak,54.)),first,n,rms)==peak


@pytest.mark.parametrize('first,peak,n,rms,contrast',[
    (155,112,19,.09,58.), (155,119,13,.09,58.), (155,119,19,.50,58.),
    (140,106,19,.09,58.), (155,119,19,.09,23.), (155,119,19,.09,0.),
])
def test_does_not_extrapolate_weak_or_out_of_band_edge(first,peak,n,rms,contrast):
    assert _sleeve_top(*signal((peak,contrast)),first,n,rms) is None


def test_lone_central_glint_cannot_restore_top():
    inside,grad,narrow=signal((119,54.))
    narrow[:]=0.
    assert _sleeve_top(inside,grad,narrow,155,16,.15) is None


def test_bright_ridge_outside_search_cannot_move_measured_top():
    assert _sleeve_top(*signal((119,90.),(139,39.)),155,16,.15)==139
