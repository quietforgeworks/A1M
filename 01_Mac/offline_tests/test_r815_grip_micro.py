"""Hand pose changes must not hide a smaller signed in-gripper displacement."""
from pathlib import Path
import numpy as np
import pytest
from test_r814_grip_registration import observe,moved,advance,locked
from r1_control.usbc.slip import SlipTracker


@pytest.fixture(scope='module')
def images():
    source=Path(__file__).resolve().parents[2]/'验证/本轮/握持/fixtures.npz'
    if not source.is_file():pytest.skip('独立腕部小图未随程序安装')
    with np.load(source,allow_pickle=False) as data:return data['pixels']


@pytest.mark.parametrize('dx',[-.25,-.12,-.06,0.,.06,.12,.25])
def test_signed_small_displacement_retained_in_stable_state(images,dx):
    held,s=observe(images[0])
    tr=locked(s)
    translated=moved(s,dx,0.)
    for i in range(3,8):slip=advance(tr,translated,i)
    assert slip.status=='stable'
    assert slip.axial_mm==pytest.approx(dx,abs=.012)
    assert abs(slip.lateral_mm)<.012
    point=tr.register_pixel(translated.shoulder,slip.stamp_ns)
    np.testing.assert_allclose(point,tr.registered_shoulder_px)
    assert tr.register_pixel(translated.shoulder,slip.stamp_ns-1) is None
    assert tr.register_pixel([np.nan,2],slip.stamp_ns) is None
    if not dx:np.testing.assert_allclose(point,s.shoulder,atol=.02)


def test_previous_weak_bevel_real_frame_and_later_cable_occlusion(images):
    tr=SlipTracker()
    for i,tile in enumerate(images[:9]):
        h,s=observe(tile)
        answer=advance(tr,s,i)
    assert answer.status=='stable' and abs(answer.axial_mm)<.12
    before=tr.reference
    for i in range(9,14):
        h,s=observe(images[i]);advance(tr,s,i)
    for i in range(14,16):
        h,s=observe(images[i])
        response=advance(tr,s,i)
        assert response.status=='unknown'
        assert tr.register_pixel(s.shoulder,response.stamp_ns) is None
    assert tr.reference is before
