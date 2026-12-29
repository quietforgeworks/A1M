"""Numerical A2244 four-dot tests. No stream, current device or calibration writes."""
from copy import deepcopy
from dataclasses import FrozenInstanceError, replace
import cv2 as cv
import numpy as np
import pytest
from r1_control.usbc import geometry_usb as geom
from r1_control.usbc.marker_pitch import PITCHES, observe_pitch, consistent_pitch


Q = np.array([110.725, 52.747, 115.431, 91.641, 48.878, -37.491, 73.726])
SHAPE = (1080, 1920, 3)
STAMP = 1_000_000_000


def scene(pitch, noise=0.):
    cfg = geom.profile()
    p, R = geom.tip_pose(Q, cfg)
    n = np.array([0., 0., 1.])
    a = R[:, 2].copy()
    a[2] = 0.
    a /= np.linalg.norm(a)
    b = np.cross(n, a)
    B = np.column_stack((a, b))
    center = p - n * 6.
    center[2] = 75.
    def project(points):
        return geom.project(Q, np.asarray(points) @ B.T + center, SHAPE)
    u, v = np.array(pitch) / 2.
    uv = project([[16.5, -u], [16.5, u], [-16.5, -v], [-16.5, v]])
    poly = project([[20.14, -12.57], [20.14, 12.57], [-20.14, 12.57], [-20.14, -12.57]])
    im = np.full(SHAPE, 179, np.uint8)
    cv.fillConvexPoly(im, np.rint(poly).astype('i'), (126,)*3, lineType=cv.LINE_AA)
    for x in uv:
        cv.circle(im, tuple(np.rint(x).astype(int)), 4, (38,)*3, -1, lineType=cv.LINE_AA)
    uv += np.random.default_rng(49841).normal(0., noise, uv.shape)
    return cfg, im, uv, center


def vote(pitch=(18.5, 19.5), error=0., stamp=STAMP):
    cfg, im, uv, center = scene(pitch, .14)
    return observe_pitch(Q, uv, cfg, stamp, image=im, height_mm=center[2]+error, height_sigma_mm=.55)


@pytest.mark.parametrize('pitch', PITCHES)
def test_pitch_with_independent_height_and_shell(pitch):
    item = vote(pitch)
    assert item is not None
    assert (item.near_mm, item.far_mm) == pitch
    assert abs(item.height_mm - 75.) < .45 and item.rms_px < .6
    assert min(item.counts) >= 9
    assert item.stamp == STAMP
    with pytest.raises(FrozenInstanceError):
        item.near_mm = 99.


@pytest.mark.parametrize('pitch', [(18.5, 19.5), (19.5, 20.5)])
def test_aliases_do_not_switch_without_independent_height(pitch):
    cfg, im, uv, _ = scene(pitch)
    cfg['face_z_mm'] = 75.
    assert observe_pitch(Q, uv, cfg, STAMP, image=im) is None
    assert vote(pitch, error=4.1) is None


@pytest.mark.parametrize('bad', ['blank','three','missing','reverse','cross','bad_height',
                                 'no_sigma','sigma','xy','invalid_q','no_image','wrong_pixel','small','stamp'])
def test_reject_uncertain_data_without_writing_inputs(bad):
    cfg, im, uv, _ = scene((19.5,18.5))
    q = Q.copy()
    stamp = STAMP
    args = dict(height_mm=75., height_sigma_mm=.55)
    if bad == 'blank': im[:] = 130
    elif bad == 'three': uv = uv[:3]
    elif bad == 'missing':
        cv.circle(im, tuple(np.rint(uv[3]).astype(int)), 6, (126,)*3, -1)
    elif bad == 'reverse': uv = uv[[2,3,0,1]]
    elif bad == 'cross': uv = uv[[0,1,3,2]]
    elif bad == 'bad_height': args['height_mm'] = np.nan
    elif bad == 'no_sigma': args.pop('height_sigma_mm')
    elif bad == 'sigma': args['height_sigma_mm'] = 3.
    elif bad == 'xy': uv[1,1] = np.nan
    elif bad == 'invalid_q': q[0] = np.inf
    elif bad == 'no_image': im = None
    elif bad == 'wrong_pixel': uv[3] += [5.,4.]
    elif bad == 'small': im = im[::2,::2]
    elif bad == 'stamp': stamp = 0
    frozen = deepcopy(cfg)
    if im is not None: im.setflags(write=False)
    q.setflags(write=False); uv.setflags(write=False)
    assert observe_pitch(q, uv, cfg, stamp, image=im, **args) is None
    assert cfg == frozen


def test_consensus_only_advises_on_distinct_coherent_exposures():
    a = vote()
    assert a is not None
    b = replace(a, stamp=STAMP+33_000_000)
    c = replace(a, stamp=STAMP+67_000_000)
    assert consistent_pitch([a,b,c]) is c
    assert consistent_pitch([a,b]) is None
    assert consistent_pitch([a,b,b]) is None
    assert consistent_pitch([a,None,c]) is None
    assert consistent_pitch([a,b,replace(c, stamp=STAMP+400_000_000)]) is None
    assert consistent_pitch([a,b,replace(c, near_mm=19.5)]) is None
    assert consistent_pitch([a,b,replace(c, height_mm=c.height_mm+1.)]) is None
    moved = np.asarray(c.center_mm)+[2.,0.,0.]
    assert consistent_pitch([a,b,replace(c, center_mm=tuple(moved))]) is None

