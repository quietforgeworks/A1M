"""Pixel-only tests for paint, occlusion and red distractors in the wrist ROI."""
from types import SimpleNamespace

import numpy as np
import pytest

from r1_control.usbc.fixed_grip import paint_component
from r1_control.usbc.post_safety import hand_at_contact


LEFT = np.array([828., 631.])
RIGHT = np.array([982., 629.])
INK = (48, 55, 97)
SKIN = (66, 109, 170)


def sample():
    sleeve = SimpleNamespace(shoulder=np.array([905., 488.]), top=np.array([900., 369.]),
                             shoulder_observed=True, confidence=.87, width_px=36.)
    image = np.full((1080, 1920, 3), 165, np.uint8)
    image[369:488, 887:923] = 215
    image[488:521, 898:914] = 102
    return image, sleeve


def test_paint_only_suppresses_its_own_pixels():
    image, sleeve = sample()
    image[488:518, 902:912] = INK
    before = image.copy()
    y, x = paint_component(image, sleeve)
    assert (y.min(), y.max(), x.min(), x.max(), len(x)) == (488, 517, 902, 911, 300)
    assert not hand_at_contact(image, sleeve, LEFT, RIGHT)
    np.testing.assert_array_equal(image, before)
    image[501:531, 945:970] = SKIN
    assert paint_component(image, sleeve) is not None
    assert hand_at_contact(image, sleeve, LEFT, RIGHT)


def test_unmarked_metal_stays_unmarked():
    image, sleeve = sample()
    assert paint_component(image, sleeve) is None
    assert not hand_at_contact(image, sleeve, LEFT, RIGHT)


@pytest.mark.parametrize("x,y,w,h", [(923,488,10,30), (902,500,10,30), (899,488,20,30),
                                    (902,488,10,12), (900,488,10,45)])
def test_displaced_or_misshaped_red_object_is_not_a_marker(x,y,w,h):
    image, sleeve = sample()
    image[y:y+h, x:x+w] = INK
    assert paint_component(image, sleeve) is None


def test_finger_touching_red_ink_remains_an_obstruction():
    image, sleeve = sample()
    image[488:518, 902:912] = INK
    image[493:526, 912:945] = SKIN
    assert paint_component(image, sleeve) is None
    assert hand_at_contact(image, sleeve, LEFT, RIGHT)


@pytest.mark.parametrize("field,value", [("confidence",.1), ("bright_transition",True),
                                        ("shoulder_observed",False)])
def test_unverified_sleeve_cannot_authorize_a_paint_exception(field,value):
    image, sleeve = sample()
    image[488:518, 902:912] = INK
    setattr(sleeve,field,value)
    assert paint_component(image, sleeve) is None
    assert hand_at_contact(image, sleeve, LEFT, RIGHT)


def test_warm_metal_without_a_saturated_core_cannot_be_exempted():
    image, sleeve = sample()
    image[488:518, 902:912] = (40,52,80)
    assert paint_component(image, sleeve) is None
    assert hand_at_contact(image, sleeve, LEFT, RIGHT)


@pytest.mark.parametrize('clip,frame,paint,hand', [
    ('红标试教',388,True,False), ('红标试教',959,True,False),
    ('红标试教',978,True,False), ('红标试教',987,True,True),
    ('红标试教',988,True,True), ('红标试教',990,True,True),
    ('三步试教',5604,False,True),
])
def test_recorded_red_reflections_and_fingers(clip,frame,paint,hand):
    from pathlib import Path
    import cv2 as cv
    from r1_control.usbc.grip_pose import observe_grip
    video=Path(__file__).resolve().parents[3]/'R8.32/.build'/clip/'腕部.mp4'
    if not video.is_file():
        pytest.skip('Independent video is outside the application.')
    reader=cv.VideoCapture(str(video))
    try:
        assert reader.set(cv.CAP_PROP_POS_FRAMES,frame)
        ok,image=reader.read()
        assert ok
    finally:
        reader.release()
    _,sleeve=observe_grip(image)
    assert (paint_component(image,sleeve) is not None) is paint
    assert bool(hand_at_contact(image,sleeve,LEFT,RIGHT)) is hand
