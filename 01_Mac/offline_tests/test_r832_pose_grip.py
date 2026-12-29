"""Image-only regressions from the lateral wrist mount on 28 December."""
from types import SimpleNamespace as NS

import numpy as np
import pytest

from r1_control.usbc.geometry_usb import profile
from r1_control.usbc.grasp_reference import (
    GraspReference, LONG, SHORT, landmarks, paired_lip_length, predict,
)


def sleeve():
    jaw = np.array([896.1, 452.4])
    return NS(jaw_center_px=jaw, jaw_left_px=jaw-[49.,0.], jaw_right_px=jaw+[49.,0.],
              jaw_confidence=.80, confidence=.81, shoulder_observed=True, bright_transition=False,
              top=np.array([896.8,393.3]), shoulder=np.array([903.4,503.4]),
              width_px=39.4, tilt_deg=-.6)


def test_intermediate_two_finger_fit_and_metal_agreement():
    obs = sleeve()
    features = landmarks(obs)
    fit = predict(features,100)
    assert fit.paired_group == 'intermediate'
    assert .4 < fit.blend < .5
    assert 30. < paired_lip_length(fit.blend) < 31.
    cam = object()
    tracker = GraspReference()
    frame = NS(ns=1_000_000_000, age=.02)
    shot = NS(cam=cam, wrist=frame, sleeve=obs, seat=None)
    for _ in range(3):
        frame.ns += 33_000_000
        tracker.observe(shot,frame.ns)
    cfg = dict(profile(),tip_mm=157.49,tip_side_mm=-3.45)
    assert tracker.establish(cfg,frame.ns,lambda *a,**k:None)
    assert cfg['_paired_grip']=='intermediate'
    assert cfg['_grasp_blend']==pytest.approx(fit.blend)
    assert cfg['tip_mm']>=157.49
    assert abs(cfg['tip_side_mm']+3.45)<=.70
    assert 3.08<cfg['tip_cross_mm']<=5.08
    assert not tracker.establish(dict(profile(),tip_mm=170.),frame.ns,lambda *a,**k:None)


def test_continuity_across_both_anchor_edges():
    results=[]
    for frac in np.linspace(0.,1.,201):
        def blend(a,b):
            return (1.-frac)*a+frac*b
        features=[892.,blend(SHORT.jaw_y,LONG.jaw_y),blend(SHORT.shoulder_x,LONG.shoulder_x)-892.,
                  blend(SHORT.shoulder_above_pad,LONG.shoulder_above_pad),0.,
                  blend(SHORT.top_above_pad,LONG.top_above_pad),blend(37.,40.),.84,.8]
        result=predict(features,100)
        assert result is not None
        results.append(result.xyz)
    np.testing.assert_allclose(results[0], SHORT.tool_xyz)
    np.testing.assert_allclose(results[-1], LONG.tool_xyz)
    steps=np.diff(results,axis=0)
    assert np.min(steps[:,0])>0
    assert np.max(np.linalg.norm(steps,axis=1))<.04


def test_conflicting_sleeve_or_missing_corner_is_not_a_fit():
    obs=sleeve()
    obs.top[1]+=18.
    assert landmarks(obs) is None
    obs=sleeve()
    obs.jaw_left_px=None
    assert landmarks(obs) is None
    obs=sleeve()
    obs.shoulder[0]+=10.
    assert landmarks(obs) is None
