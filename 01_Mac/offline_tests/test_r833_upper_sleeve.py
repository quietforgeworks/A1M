"""Offline checks for the rim and both independent pad/bevel measurements."""
import csv
from pathlib import Path
from types import SimpleNamespace as NS

import cv2 as cv
import numpy as np
import pytest

from r1_control.usbc.grip_pose import observe_grip
from r1_control.usbc.slip import SlipTracker
from r1_control.usbc.upper_sleeve import measured_top, paired_corners


def update(tracker, image, frame, sleeve=None):
    held = None
    if sleeve is None:
        held, sleeve = observe_grip(image)
    stamp = 1_000_000_000 + frame*40_000_000
    shot = NS(wrist=NS(image=image, ns=stamp, age=.025), sleeve=sleeve,
              held=held, seat=None)
    return tracker.update(shot, dict(active=True, mode=1, opening=.0278, stamp_ns=stamp))


@pytest.mark.parametrize('dx,dy,angle,status', [
    (0.,0.,0.,'stable'), (.55,0.,0.,'shift'), (-.55,0.,0.,'shift'),
    (2.2,0.,0.,'slip'), (-2.2,0.,0.,'slip'), (0.,1.1,0.,'slip'),
    (0.,-1.1,0.,'slip'), (0.,0.,3.,'slip'), (0.,0.,-3.,'slip')])
def test_true_signed_motion_with_hidden_tip(dx, dy, angle, status):
    from test_rt123_grip import rg
    tracker = SlipTracker()
    for k in range(10):
        image = rg.withdrawal_frame(5.5, dx=dx if k>=4 else 0., dy=dy if k>=4 else 0.,
                                    tilt=angle if k>=4 else 0., frame=k)
        held, sleeve = observe_grip(image)
        assert held is None and measured_top(image, sleeve) is not None
        observation = update(tracker, image, k, sleeve)
        if k == 3:
            assert observation.status == 'stable'
            tracker.allow_reference = False
            baseline = tracker.reference
    assert tracker.reference is baseline
    assert observation.status == status
    if angle:
        assert observation.rotation_deg == pytest.approx(angle, abs=.2)
        assert observation.source == 'sleeve_rotation'
    else:
        np.testing.assert_allclose([observation.axial_mm, observation.lateral_mm],
                                   [dx, dy], atol=.12)


def artificial_grasp(x=900, y=450, shift=0):
    image = np.full((1080,1920,3), 170, np.uint8)
    image[y-121:y,x-21:x+22] = 21  # dark cavity between the finger pads
    for sign in (-1,1):
        pad = np.array([[21,-121],[120,-121],[120,-76],[49,0],[21,0]], np.int32)
        pad[:,0] *= sign
        cv.fillConvexPoly(image, pad+[x,y], (18,18,18))
    image[y-80:y+35,x+shift-16:x+shift+17] = 213
    sleeve = NS(top=np.array([x+shift+4., y-80.]), shoulder=np.array([x+shift, y+35.]),
                shoulder_observed=True, width_px=33., tilt_deg=0., confidence=.9)
    return image, sleeve


def test_symmetric_rim_corrects_an_asymmetric_full_length_fit_only():
    image, sleeve = artificial_grasp()
    before = sleeve.top.copy()
    np.testing.assert_allclose(measured_top(image,sleeve), [900.,370.], atol=.1)
    np.testing.assert_equal(sleeve.top, before)
    np.testing.assert_equal(sleeve.shoulder, [900.,485.])
    assert paired_corners(image,sleeve) is not None
    image[360:400,902:960] = 210
    assert measured_top(image,sleeve) is None


def test_short_bevel_needs_two_pads_and_cannot_follow_the_cable():
    tracker = SlipTracker()
    for i in range(4):
        image,sleeve = artificial_grasp()
        result = update(tracker,image,i,sleeve)
    assert tracker.local_corners and result.status=='stable'
    tracker.allow_reference = False
    anchor = tracker.reference
    for i in range(4,9):
        image,sleeve = artificial_grasp(913,441)
        result = update(tracker,image,i,sleeve)
    assert result.status == 'stable' and abs(result.axial_mm)<.1 and abs(result.lateral_mm)<.1
    for i in range(9,14):
        image,sleeve = artificial_grasp(913,441,shift=4)
        result = update(tracker,image,i,sleeve)
    assert result.status == 'shift' and result.lateral_mm > .25
    image[320:480,936:1040] = 170
    assert paired_corners(image,sleeve) is None
    assert update(tracker,image,14,sleeve).status == 'unknown'
    assert tracker.reference is anchor


def test_recorded_bright_rebuild_and_shadowed_settle():
    root = Path(__file__).resolve().parents[2]
    video = root.parent/'R8.32/.build/红标试教/腕部.mp4'
    baseline = root/'验证/红标与夹持锁定/R833_final.csv'
    if not video.exists() or not baseline.exists():
        pytest.skip('Independent marked-cable video is outside the application.')
    with baseline.open() as file:
        frames = [int(row['frame']) for row in csv.DictReader(file)
                  if 53.92<=float(row['time'])<54.31 or 65.0<=float(row['time'])<66.]
    cap = cv.VideoCapture(str(video))
    tracker = SlipTracker()
    statuses = []
    try:
        for frame in frames:
            assert cap.set(cv.CAP_PROP_POS_FRAMES, frame)
            ok, image = cap.read()
            assert ok
            record = update(tracker,image,frame)
            if frame < 1700:
                anchor = tracker.reference
            else:
                assert tracker.reference is anchor
                statuses.append(record.status)
    finally:
        cap.release()
    assert anchor is not None and tracker.local_corners
    assert 'slip' not in statuses and statuses.count('stable') >= 12


def test_concurrent_jaw_estimators_transfer_only_with_measured_support():
    from r1_control.usbc.upper_sleeve import CornerRegistration
    estimator = CornerRegistration()
    stamp = 1_000_000_000
    native = np.array([902.,451.]), 97., -.02
    local = np.array([905.,451.2]), 98., -.024
    assert estimator.observe(stamp,native,None,local) is None
    for i in range(1,9):
        assert estimator.observe(stamp+i*40_000_000,native,native,local) is native
    assert estimator.observe(stamp+360_000_000,native,None,None) is None
    shifted = local[0]+[5.,-6.], local[1], local[2]+.01
    target = estimator.observe(stamp+400_000_000,native,None,shifted)
    np.testing.assert_allclose(target[0],native[0]+[5.,-6.])
    assert target[1]==pytest.approx(native[1])
    assert target[2]==pytest.approx(native[2]+.01)
    assert estimator.observe(stamp+440_000_000,native,None,
                             (local[0],104.,local[2])) is None
    assert estimator.observe(stamp+900_000_000,native,None,local) is None


def test_real_motion_remains_after_both_view_offsets_are_learned():
    tracker=SlipTracker()
    for i in range(13):
        image,sleeve=artificial_grasp()
        left,right=paired_corners(image,sleeve)
        sleeve.jaw_left_px=left-[3.,0.]
        sleeve.jaw_right_px=right-[3.,0.]
        sleeve.jaw_confidence=.84
        result=update(tracker,image,i,sleeve)
        if i==3:tracker.allow_reference=False
    assert result.status=='stable' and not tracker.local_corners
    anchor=tracker.reference
    for i in range(13,18):
        image,sleeve=artificial_grasp(910,442)
        result=update(tracker,image,i,sleeve)
    assert tracker.corner_map.applied and result.status=='stable'
    assert abs(result.axial_mm)<.1 and abs(result.lateral_mm)<.1
    for i in range(18,23):
        image,sleeve=artificial_grasp(910,442,shift=4)
        result=update(tracker,image,i,sleeve)
    assert tracker.corner_map.applied and result.status=='shift'
    assert result.lateral_mm > .25 and tracker.reference is anchor
    image[320:480,935:1040]=170
    assert update(tracker,image,23,sleeve).status=='unknown'
