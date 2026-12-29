"""Paired background and real-closing-volume challenges, entirely offline."""
from pathlib import Path
import sys
import numpy as np
import cv2 as cv
import pytest

D=Path(__file__).resolve().parents[2]/'验证/本轮/全流程仿真'
if not (D/'backgrounds.py').is_file():
    pytest.skip('全流程仿真夹具随验证目录交付',allow_module_level=True)
saved=list(sys.path)
try:
    sys.path.insert(0,str(D))
    from backgrounds import geometry,paint,execute
    from scenario import flow,pull,nominal,Plate,SHAPE,project,profile
finally:sys.path[:]=saved
from r1_control.usbc import plate_clutter,vision,occupied
from r1_control.usbc.edge import marks
from r1_control.usbc.grip_pose import observe_grip
from r1_control.usbc.post_safety import inspect_post,hand_on_post
from r1_control.usbc.seating import contact


@pytest.fixture(scope='module')
def pose():
    p=Plate(nominal())
    def sample(height):
        q=flow.entry_pose(profile(),height,0.,0.)
        return q,geometry(p,q,np.zeros(3)),project(np.degrees(q),p.origin+p.marks,SHAPE)
    return sample


@pytest.mark.parametrize('case',['edge_person','near_person','debris','amber_base','inside_person'])
@pytest.mark.parametrize('height',[39.5,10.,-5.5])
def test_approach_ignores_only_pixels_outside_swept_footprint(case,height,pose):
    q,uv,_=pose(height)
    base=pull.socket_image(q,seed=501)
    f=occupied.plugged_face(base)
    assert f is not None
    changed=paint(base,uv,case,.2)
    assert not np.array_equal(base,changed)
    blocked=case=='inside_person'
    assert hand_on_post(changed,f)==blocked
    assert inspect_post(changed,f)!=blocked
    updated=occupied.plugged_face(changed)
    if blocked:
        assert updated is None
    else:
        assert updated is not None and updated.measured_marks==f.measured_marks
        assert np.linalg.norm(updated.center-f.center)<1.


@pytest.mark.parametrize('case',['edge_person','near_person','debris','amber_base','inside_person'])
@pytest.mark.parametrize('height',[12.,3.,-5.5])
def test_contact_hand_veto_tracks_sleeve_and_rim(case,height,pose):
    q,uv,markers=pose(height)
    image=pull.withdrawal_frame(-height,edge=markers,seed=511,frame=2,out=np.full(SHAPE,168,np.uint8))
    _,s=observe_grip(image)
    assert s and s.shoulder_observed
    changed=paint(image,uv,case,.2)
    a=contact(image,markers[2:],100,sleeve=s)
    b=contact(changed,markers[2:],100,sleeve=s)
    assert a and not a.obstructed
    if case=='inside_person':
        assert b is None or b.obstructed
    else:
        assert b is not None and not b.obstructed
        assert b.visible_metal_px==a.visible_metal_px and a.hidden==b.hidden


def test_uncorroborated_pair_and_on_face_competitor_are_not_recovered(pose):
    for height in (4.5,55.):
        q,uv,marks_true=pose(height)
        base=pull.withdrawal_frame(-height,edge=marks_true,seed=511,frame=1,out=np.full(SHAPE,168,np.uint8))
        im=paint(base,uv,'debris',0.)
        held,_=observe_grip(im)
        gray=cv.cvtColor(im,cv.COLOR_BGR2GRAY)
        dots=marks(gray)
        assert held is not None and len(dots)>8
        f=plate_clutter.recover(im,gray,dots,held)
        if height<10.:
            assert f is None
            previous=vision.detect(base,None,held)
            assert previous is not None
            f=plate_clutter.recover(im,gray,dots,held,previous)
        assert f is not None and f.measured_marks==2 and not f.slot
        assert np.max(np.linalg.norm(f.edge-marks_true[2:],axis=1))<1.
        competitor=marks_true[2:].mean(0)+[22.,-28.]
        assert plate_clutter.recover(im,gray,np.vstack([dots,competitor]),held,f) is None


@pytest.mark.parametrize('case',['near_person','debris','amber_base','brief_person','inside_person'])
def test_no_search_loop_or_closure_through_a_hand(case):
    result=execute(case,511)
    assert not result['blocked_close']
    assert result['guided_views']==0
    if case=='inside_person':
        assert not result['closed'] and not result['completed'] and result['blocked_frames']>4
    else:
        assert result['completed'] and result['closed']==1
        pulled,inserted=result['rows']
        assert pulled['wait_ready'] and pulled['await_click']
        assert inserted['lifted']==1 and not inserted['false_release']
        if case=='brief_person':
            assert result['blocked_frames']>=7 and result['recovered']


@pytest.mark.parametrize('side',[-1.,1.])
def test_narrow_hand_at_pad_boundary_cannot_be_ignored(pose,side):
    q,_,_=pose(39.5)
    base=pull.socket_image(q,seed=511)
    f=occupied.plugged_face(base)
    assert f and f.measured_marks==4
    plate=Plate(nominal())
    poly=np.array([[side*14.45,-8.,16.],[side*16.45,-8.,16.],
                   [side*16.45,8.,16.],[side*14.45,8.,16.]])
    uv=project(np.degrees(q),poly@plate.basis.T+plate.origin,SHAPE)
    image=base.copy()
    cv.fillConvexPoly(image,np.rint(uv).astype(np.int32),(71,105,165))
    assert hand_on_post(image,f)
    assert not inspect_post(image,f)
