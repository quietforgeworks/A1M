"""Independent check of the ungrasped-post veto on production-sized pixels."""
from copy import copy
from pathlib import Path
from types import SimpleNamespace
import sys
import cv2 as cv
import numpy as np
import pytest

from r1_control.usbc.post_safety import inspect_post,_project,_K
from r1_control.usbc.occupied import plugged_face
from r1_control.usbc.wrist_lens import pixels
from r1_control.usbc.geometry_usb import profile
import wrist
import test_rt123_removal_cycle as sim


def pair(seed=511,height=39.5):
    q=sim.flow.entry_pose(profile(),height,0.,0.)
    image=sim.socket_image(q,seed=seed)
    face=plugged_face(image)
    assert face is not None and face.plugged
    return image,face,q


@pytest.mark.parametrize('seed',[501,502,507,508,511,513])
@pytest.mark.parametrize('height',[39.5,10.,-5.5])
def test_measured_post_survives_on_both_three_and_four_mark_paths(seed,height):
    image,face,q=pair(seed,height)
    image.flags.writeable=False
    corners=face.corners.copy()
    assert inspect_post(image,face)
    assert face.measured_marks in (3,4)
    if (seed,height) in ((501,39.5),(502,-5.5)):
        assert face.measured_marks==3
    np.testing.assert_array_equal(face.corners,corners)
    # The latest pixels must still show a post even with a plausible stale pose.
    empty=sim.socket_image(q,seed=seed,show_post=False)
    assert not inspect_post(empty,face)
    assert not inspect_post(np.full_like(image,130),face)


@pytest.mark.parametrize('seed',[501,511])
@pytest.mark.parametrize('where',['root','outer_left','outer_right','upper'])
def test_approach_corridor_must_be_free_of_hands(seed,where):
    image,face,_=pair(seed)
    c=face.post_points[-1];n=face.post_axis
    x=(face.post_points[1]-face.post_points[0])/19.5
    point={'root':c,'outer_left':c-13.*x,'outer_right':c+13.*x,'upper':c+14.*n}[where]
    pixel=tuple(np.rint(pixels(point[None],_K,wrist.D)[0]).astype(int))
    cv.circle(image,pixel,19,(61,103,156),-1)
    assert not inspect_post(image,face)


def test_colour_cast_may_not_mask_a_local_obstruction():
    image,face,_=pair()
    cast=np.diag([.78,.91,1.04])
    assert inspect_post(cv.transform(image,cast),face)
    cv.circle(image,tuple(np.rint(face.center).astype(int)),24,(60,103,148),-1)
    assert not inspect_post(cv.transform(image,cast),face)


@pytest.mark.parametrize('malformed',['missing','wrong_size','not_bgr','wrong_type','wrong_count','nan','clipped','absent'])
def test_invalid_observation_is_not_a_grasp_permission(malformed):
    image,face,_=pair()
    if malformed=='missing':face=None
    elif malformed=='wrong_size':image=image[:640]
    elif malformed=='not_bgr':image=image[:,:,0]
    elif malformed=='wrong_type':image=image.astype(np.float32)
    elif malformed=='wrong_count':
        face=copy(face);face.measured_marks=2
    elif malformed=='nan':
        face=copy(face);face.post_axis=np.full(3,np.nan)
    elif malformed=='clipped':
        face=copy(face);face.post_points=face.post_points+[900.,0.,0.]
    else:face=SimpleNamespace(plugged=True,measured_marks=4)
    assert not inspect_post(image,face)


def test_dense_grid_keeps_the_calibrated_radial_projection():
    rng=np.random.default_rng(816)
    points=rng.uniform([-70.,-95.,95.],[70.,95.,210.],(1000,3))
    np.testing.assert_allclose(_project(points,False),pixels(points,_K,wrist.D),atol=1.e-7)
