from collections import deque
from types import SimpleNamespace as NS
from unittest.mock import Mock

import cv2 as cv
import numpy as np
import pytest

from r1_control.usbc.fixture_view import FixtureView
from r1_control.usbc.geometry_usb import profile
from r1_control.usbc.global_motion import Observation
from r1_control.usbc.scene_guidance import coarse_world
from r1_control.usbc.scene_registration import SceneRegistration
from r1_control.usbc import scene_transfer


def scene(x,y):
    image=np.full((480,640,3),245,np.uint8)
    cv.ellipse(image,(x-4,y+20),(22,16),0,0,360,(188,220,227),-1)
    cv.rectangle(image,(x-9,y),(x+9,y+16),(232,234,234),-1)
    cv.rectangle(image,(x-10,y-5),(x+10,y+5),(195,185,182),-1)
    cv.ellipse(image,(x,y),(3,1),0,0,360,(90,89,88),-1)
    return image


def packet(camera, stamp, pixel=(420,367)):
    return NS(cam=camera,wrist=NS(ns=stamp,generation=1),live=lambda:True,
              scene=NS(ns=stamp,age=.02,generation=1,image=scene(*pixel)),
              point=np.array(pixel,float),contact_occluded=False,face=NS(measured_marks=2),
              forecast=NS(stamp_ns=stamp,measured_ns=stamp,observed=True,source='port',
                          confidence=.95,uncertainty_px=1.3))


def setup_job():
    track=SceneRegistration()
    camera=object()
    job=NS(d=NS(cam=camera),cfg=dict(profile(),_servo_entry=True),scene_registration=track,
           free_observation=lambda:True, log=Mock(),status=Mock(),motion_frames=deque(),
           target=NS(xyz=np.array([63.,-332.,76.])), occupied=False,finishing=False,
           effort=NS(error=None),arm=Mock(),grip_ready=lambda:True,tr=NS(),progress=Mock(),
           fit=Mock(),reset_models=Mock(),reacquire=Mock(),
           pose=lambda:(np.zeros(7),np.array([63.,-332.,83.]),np.eye(3)))
    job.arm.commanded_tip.return_value=job.pose()[1]
    for i in range(3):
        stamp=10**9+i*40_000_000
        track.observe(job,packet(camera,stamp),job.target,stamp+20_000_000)
    return job


def test_register_then_use_new_pixel_without_overwriting_mount_profile():
    job=setup_job()
    assert job.cfg['coarse_offset_px']==[7.,26.]
    assert np.linalg.norm(coarse_world([420,367],job.cfg)[:2]-job.target.xyz[:2])<5.
    for stamp in [1_200_000_000,1_200_000_000,1_240_000_000]:
        shot=packet(job.d.cam,stamp,(452,342))
        assert job.scene_registration.displaced(job,shot,stamp+10_000_000) is None
    shot=packet(job.d.cam,1_280_000_000,(452,342))
    np.testing.assert_allclose(job.scene_registration.displaced(job,shot,1_300_000_000),[452,342])
    shot.scene.generation+=1
    assert job.scene_registration.displaced(job,shot,1_300_000_000) is None
    assert '_scene_offset' not in job.cfg


@pytest.mark.parametrize('case',['free','contact','covered','stale','coast','load','crossed'])
def test_handoff_never_chases_a_contact_or_uses_a_prediction(monkeypatch,case):
    job=setup_job()
    shots=[packet(job.d.cam,1_200_000_000+i*40_000_000,(452,342)) for i in range(3)]
    if case=='contact':job.free_observation=lambda:False
    if case=='crossed':job.crossed_rim=True
    if case=='coast':shots[-1].forecast.observed=False
    if case=='stale':shots[-1].scene.age=.4
    if case=='covered':shots[-1].scene.image[:]=190
    monkeypatch.setattr(scene_transfer,'_free',lambda *a,**kw:case!='load')
    consumed=scene_transfer.relocated(job,shots,1_300_000_000)
    assert consumed==(case in ('free','load'))
    assert (job.target is None)==(case=='free')
    assert job.reacquire.call_count==int(case=='free')
    job.arm.go.assert_not_called()


def test_fixture_rejects_an_arm_crease_and_cannot_invent_a_hidden_port():
    tracker=FixtureView()
    im=scene(400,360)
    real=Observation(np.array([400.,360.]),.97)
    other=Observation(np.array([580.,295.]),.99)
    for i in range(3):
        assert tracker.refine(im,[real,other],10**9+i*33_000_000)==[real]
    im[353:367,388:412]=205
    assert not tracker.refine(im,[other],1_100_000_000)
