"""R8.11 wrist regression. No credentials, serial I/O or camera acquisition."""
from pathlib import Path
from types import SimpleNamespace as NS
import sys

import numpy as np
import pytest

from r1_control.usbc.grip_pose import observe_grip
from r1_control.usbc.slip import SlipTracker
from r1_control.usbc.vision import detect

ROOT=Path(__file__).resolve().parents[2]
D=ROOT/'验证/本轮/腕部'
sys.path.insert(0,str(ROOT/'验证/夹持'))
from render_grip import withdrawal_frame

@pytest.mark.parametrize('start,target',[(0,1),(0,2),(3,4),(3,5),(3,6),(3,7),(8,9),(8,10)])
def test_real_top_and_shoulder_stay_observable_when_wire_bends(start,target):
    # Original camera timestamps and exact workbench grayscale pixels only.
    with np.load(D/'夹持灰度缓存.npz') as clip:
        images=clip['pixels']
        stamps=clip['wrist_ns']
    rig=np.zeros((1080,1920,3),np.uint8)
    grip=SlipTracker()
    for k in (start,target):
        good=[]
        for i in range(k*5,(k+1)*5):
            rig[250:590,792:1072]=images[i,:,:,None]
            h,s=observe_grip(rig)
            stamp=int(stamps[i])
            sample=NS(wrist=NS(ns=stamp,age=.065),held=h,sleeve=s,seat=None)
            observed=grip.update(sample,dict(active=True,mode=1,opening=.0261,stamp_ns=stamp))
            if observed.status in ('stable','shift') and abs(observed.rotation_deg)<=1.1:
                good.append(observed)
        assert good
        grip.allow_reference=False


@pytest.mark.parametrize('seed',[501,507,508,513])
def test_vanishing_metal_cannot_move_a_rigid_sleeve(seed):
    slip=SlipTracker()
    for i,gap in enumerate([-12.]*5+[-2.5,0.,1.,2.,3.,4.]+[5.5]*5):
        stamp=10_000_000_000+i*40_000_000
        held,sleeve=observe_grip(withdrawal_frame(gap,seed=seed,frame=i))
        shot=NS(wrist=NS(ns=stamp,age=.01),sleeve=sleeve,held=held,seat=None)
        obs=slip.update(shot,dict(active=True,mode=1,opening=.035,stamp_ns=stamp))
        if i==4:slip.allow_reference=False
    assert obs.status=='stable'
    assert abs(obs.axial_mm)<.15 and abs(obs.lateral_mm)<.08


def test_high_grasp_preserves_real_four_corner_solution():
    from test_rt123_flow import entry_pose,MARKS,SHAPE
    from r1_control.usbc.geometry_usb import project,profile
    for height in (55.,45.,35.,25.,12.,5.,2.5):
        q=entry_pose(profile(),height,0.,0.)
        uv=project(np.degrees(q),MARKS,SHAPE)
        im=withdrawal_frame(-height,edge=uv,seed=501,frame=12,out=np.full(SHAPE,168,np.uint8))
        held,_=observe_grip(im)
        face=detect(im,None,held)
        assert face is not None and face.edge is not None
        near=uv[:2] if uv[0,1]>uv[2,1] else uv[2:]
        assert np.max(np.linalg.norm(face.edge-near[np.argsort(near[:,0])],axis=1))<1.


def test_four_grasped_angles_and_negative_frames():
    sys.path.insert(0,str(D))
    from 方位验证 import trial
    seen=0
    for i,az in enumerate((-90,-60,-25,-10,0,5,10,17,33,45,60,75)):
        for kind in ('near','under','clutter','empty'):
            im,points,scene=trial(az,i,kind,2417012)
            h,s=observe_grip(im)
            f=detect(im,None,h)
            if kind in ('clutter','empty'):
                assert f is None or f.edge is None
            elif f is not None:
                if f.edge is not None:
                    assert np.max(np.linalg.norm(f.edge-points[:2],axis=1))<2.
                else:
                    # A foreshortened four-dot cue cannot certify seating.
                    assert f.measured_marks>=3
                seen+=1
    assert seen>=20
