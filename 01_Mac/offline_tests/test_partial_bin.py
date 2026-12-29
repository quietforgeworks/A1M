from types import SimpleNamespace

import cv2 as cv
import numpy as np
import pytest

from r1_control.auto_pick_native import legacy
from r1_control.live_bin import StableRim, current_rim

legacy()
from perception import RimHistory, box_detect
from transfer import CAM, project, rz


def scene(center, yaw):
    local=np.array([[-60,-60],[60,-60],[60,60],[-60,60]])
    world=local@rz(np.radians(yaw)).T+center
    corners=np.rint(project(CAM,np.c_[world,[76]*4])).astype(int)
    image=np.full((480,640,3),190,dtype=np.uint8)
    cv.polylines(image,[corners],True,(111,111,111),2,cv.LINE_AA)
    for point in corners:
        cv.circle(image,tuple(point),3,(12,12,12),-1)
    return image,corners


@pytest.mark.parametrize("yaw",[0,15,35])
@pytest.mark.parametrize("index,color,radius",[(0,40,11),(1,255,13),(2,255,20)])
def test_one_hidden_corner_with_occlusion_or_glare(yaw,index,color,radius):
    center=np.array([-186.,-262.])
    image,corners=scene(center,yaw)
    cv.circle(image,tuple(corners[index]),radius,(color,)*3,-1)
    expected=corners[index]
    rim=box_detect(image)
    assert rim["marker_inferred"] is not None
    assert np.linalg.norm(rim["marker_px"][rim["marker_inferred"]]-expected)<3.
    assert np.linalg.norm(rim["center"]-center)<3.
    history=RimHistory()
    tracked=StableRim()
    for n in range(1,4):
        frame=SimpleNamespace(image=image,generation=1,seq=n,ns=n*100_000_000,
                              meta={"rgb_only":True})
        assert history.read(frame).box["marker_inferred"] is not None
        assert history.ref is None
        outcome=tracked.add(frame,current_rim(image))
        assert (outcome is not None)==(n==3)


def test_two_hidden_corners_do_not_reuse_a_previous_pose():
    image,corners=scene([-186.,-262.],15)
    prior=box_detect(image)
    for point in corners[:2]:
        cv.circle(image,tuple(point),16,(255,255,255),-1)
    with pytest.raises(ValueError):
        current_rim(image,prior,wide=False)
