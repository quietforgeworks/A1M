"""Known placement of a rigid housing in a distorted wrist camera.

The case, slot, printed points and occluders are rendered separately. The
physical motion and pose of the camera are supplied independently of the fit.
"""
from types import SimpleNamespace as NS
from dataclasses import replace
from functools import lru_cache
import json
import cv2 as cv
import numpy as np
import pytest

from test_rt123_flow import entry_pose,SOCKET,ROTATION,LONG,SHORT,SHAPE
from r1_control.usbc import geometry_usb as geo,alignment
from r1_control.usbc.housing_model import HousingReference
from r1_control.usbc.shell_model import registered

NS0=1_000_000_000
B=np.column_stack([LONG,SHORT,np.cross(LONG,SHORT)])
if B[2,2]<0:B[:,2]*=-1.
SHIFT=np.array([.26,-.14])
CFG=geo.profile()
@lru_cache(maxsize=48)
def camera(gap):
    return np.degrees(entry_pose(CFG,gap,.22,-.17))


def frame(i,dx=0.,dy=0.,turn=0.,gap=5.,mode='covered',*,light=1.,bias=0.,
          texture=0.,noise=0.,seed=0,mark=True,reverse=False,blur=1.4,scale=1.):
    q=camera(gap).copy()
    rng=np.random.default_rng(seed)
    t=np.deg2rad(turn)
    center=SOCKET+B[:,:2]@np.array([dx,dy])
    rot=np.array([[np.cos(t),-np.sin(t)],[np.sin(t),np.cos(t)]])
    A=B[:,:2]@rot
    local=np.array([[-16.5,-9.75],[-16.5,9.75],[16.5,-9.75],[16.5,9.75],SHIFT])
    if reverse:local=local[[2,3,0,1,4]]
    points=center+local@A.T
    truth=geo.Target(points,False)
    uv=geo.project(q,points,SHAPE)
    edge=uv[:2] if uv[:2,1].sum()>uv[2:4,1].sum() else uv[2:4]
    edge=edge[np.argsort(edge[:,0])]
    # Use rounded corners and a raised bevel of different contrast.
    phi=np.linspace(.01,2*np.pi+.01,100,endpoint=False)
    cs=np.column_stack([np.cos(phi),np.sin(phi)])
    im=np.full(SHAPE,171,np.uint8)
    def draw(length,width,radius,shade):
        xy=(np.sign(cs)*([length-radius,width-radius])+radius*cs)*scale
        pixel=geo.project(q,center+xy@A.T,SHAPE)
        cv.fillConvexPoly(im,np.rint(pixel*16).astype(np.int32),(shade,)*3,cv.LINE_AA,shift=4)
    draw(21.,14.5,5.5,183)
    draw(19.5,13.,4.,144)
    if mode=='clear':
        for x,y in uv[:4]:cv.circle(im,(round(x),round(y)),6,(25,)*3,-1,cv.LINE_AA)
        cv.ellipse(im,tuple(np.rint(uv[-1]).astype(int)),(10,23),turn,0,360,(29,)*3,-1)
    elif mode=='part':
        for x,y in edge[:1]:cv.circle(im,(round(x),round(y)),6,(25,)*3,-1)
    # In all cases the wrist fingers cover most of the upper wall.
    im[245:458,856:998]=(23,)*3
    im[357:492,906:949]=(215,)*3
    im[491:523,919:938]=(62,)*3
    if mode!='clear':im[465:550,896:962]=(45,)*3
    box=im[290:785,680:1180]
    h,w=box.shape[:2]
    yy,xx=np.indices((h,w))
    surface=(np.sin(.29*xx+.04*yy)+.65*np.cos(.18*yy))*texture
    lum=(box.astype(np.float32)*light+bias+
         surface[:,:,None]+rng.normal(0.,noise,(h,w,1))).clip(0,255).astype(np.uint8)
    box[:]=cv.GaussianBlur(lum,(11,11),blur)
    if mode=='hand':im[500:600,905:980]=(73,116,184)
    if mode=='missing':im[416:710,972:1100]=(147,)*3
    if mode=='blank':box.fill(145)
    if mode=='stripe':box[:]=np.where(((xx//13)%2)[:,:,None],132,178)
    if mode=='short':im[590:710,780:1090]=(150,)*3
    if mode=='glare':cv.rectangle(im,(797,491),(828,551),(251,)*3,-1)
    f=NS(measured_marks=2,edge=edge) if mark else None
    ns=NS0+i*60_000_000
    shot=NS(wrist=NS(ns=ns,age=.065,image=im,generation=1),face=f,sleeve=None,held=None,seat=None)
    return shot,q,truth,edge


def trained(**kwargs):
    ref=HousingReference()
    a,q,t,_=frame(0,mode='clear',**kwargs)
    assert ref.arm(a,q,t,CFG,NS0+60_000_000)
    return ref


def evaluate(ref,scene):
    shot,q,_,_=scene
    return ref.estimate(shot,q,CFG,shot.wrist.ns+60_000_000)


@pytest.mark.parametrize('dx,dy,yaw,gap',[(0.,0.,0.,5.),(.9,-.8,1.,2.5),(-1.8,.6,-2.,.5),(.6,1.7,2.,-3.5)])
@pytest.mark.parametrize('reverse',[False,True])
def test_current_edges_under_complete_dot_slot_and_head_occlusion(dx,dy,yaw,gap,reverse):
    ref=trained(reverse=reverse)
    test=frame(1,dx,dy,yaw,gap,mark=False,reverse=reverse,texture=2.,light=.89,bias=9.,noise=1.7)
    result=evaluate(ref,test)
    assert result is not None and result.confidence>.72
    assert result.support>=48 and result.sigma_mm<.30
    assert result.target.slot is False and not hasattr(result.target,'edge')
    assert np.linalg.norm(result.target.xyz-test[2].xyz)<.18
    assert abs(geo.delta(test[2].angle,result.target.angle))<np.deg2rad(.45)
    assert np.max(np.linalg.norm(result.edge_px-test[3],axis=1))<1.75
    assert result.area_px>10_000. and result.reference_area_px>10_000.
    assert json.loads(json.dumps(result.as_dict()))['support']==result.support
    assert test[0].face is None


@pytest.mark.parametrize('mode',['hand','missing','blank','short','stripe'])
def test_missing_or_ambiguous_boundaries_do_not_return_old_centres(mode):
    assert evaluate(trained(),frame(1,mode=mode,mark=False)) is None


def test_marked_origin_not_double_corrected():
    ref=HousingReference()
    s,q,true,_=frame(0,mode='clear')
    points=true.points.copy()
    points[-1]=points[:4].mean(0)
    t=geo.Target(points,False)
    B0=alignment.axes(t)
    d=B0[:,:2].T@(true.xyz-t.xyz)
    cfg=dict(CFG,_rim_anchor=dict(mark=t.xyz,basis=B0,offset=d))
    assert ref.arm(s,q,registered(t,cfg),cfg,NS0+70_000_000)
    test=frame(1,mark=False)
    out=ref.estimate(test[0],test[1],cfg,test[0].wrist.ns+70_000_000)
    assert out is not None and hasattr(out.target,'registration_mm')
    np.testing.assert_allclose(registered(out.target,cfg).xyz,true.xyz,atol=.08)


@pytest.mark.parametrize('cause',['stale','late','duplicate','unpaired','generation','clear','obstructed'])
def test_time_generation_and_pose_guards(cause):
    ref=trained()
    s,q,_,_=frame(1,mark=False)
    if cause=='stale':s.wrist.age=.27
    if cause=='late':s.wrist.ns+=3_100_000_000
    if cause=='duplicate':s.wrist.ns=NS0
    if cause=='unpaired':q=None
    if cause=='generation':s.wrist.generation=2
    if cause=='clear':ref.clear()
    if cause=='obstructed':s.seat=NS(obstructed=True)
    assert ref.estimate(s,q,CFG,s.wrist.ns+65_000_000) is None


def test_reject_reference_without_trustworthy_calibrated_mark_alignment():
    ref=HousingReference()
    s,q,t,_=frame(0,mode='clear',mark=False)
    assert not ref.arm(s,q,t,CFG,NS0+40_000_000)
    s,q,t,_=frame(0,mode='clear')
    s.face.edge+=8
    assert not ref.arm(s,q,t,CFG,NS0+40_000_000)
    assert evaluate(ref,frame(1,mark=False)) is None

