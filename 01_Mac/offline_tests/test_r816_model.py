"""Independent projection and view-state checks, without arm or camera access."""
from dataclasses import replace
from types import SimpleNamespace as NS
from time import monotonic_ns
import numpy as np
import pytest
import wrist
from r1_control.usbc import geometry_usb as geo, world_model as world, model_preview as render
from r1_control.usbc import wrist_lens as lens
from r1_control.usbc.preview_crop import WorkArea
from r1_control.usbc.scene_guidance import scene_hint

CFG=geo.profile()
ZERO=5_000_000_000
JOINTS=np.array([18.,108.,10.,95.,-82.,-5.,-77.])
def target(p=(0.,-310.,74.)):
    raw=np.array([[-16.5,-9.75,0.],[-16.5,9.75,0.],[16.5,-9.75,0.],[16.5,9.75,0.],[0.,0.,0.]])
    return geo.Target(raw+np.array(p),False)

def sample(gap=12.,camera=None):
    t=target()
    shot=NS(cam=object() if camera is None else camera,face=NS(recenter_only=False,confidence=.9,rim=None),
            wrist=NS(age=.06,ns=ZERO,generation=1),seat=NS(hidden=False,obstructed=False),
            held=True,forecast=None,scene=None)
    s=world.matched_sample(shot,JOINTS,t,t.xyz+[0.,0.,gap],geo.orientation(0.),CFG)
    return s,shot

def test_grip_offset_and_angle_change_metal_not_jaw_pose():
    initial=CFG.copy()
    xyz=np.array([42.,-308.,82.])
    r=geo.orientation(.42)
    changed=initial|dict(tip_mm=initial['tip_mm']+3.2,tip_cross_mm=initial['tip_cross_mm']+.85,_plug_tilt_deg=2.3)
    f1,j1,h1=world.geometry(xyz,r,initial)
    pos=xyz+r@np.array([3.2,0.,.85])
    f2,j2,h2=world.geometry(pos,r,changed)
    np.testing.assert_allclose(j1,j2,atol=1.e-8)
    np.testing.assert_allclose(h1,h2)
    assert np.degrees(np.arccos(f1[:,2]@f2[:,2]))==pytest.approx(2.3)
    assert np.linalg.norm(xyz-pos)>3.2
    assert not np.allclose(f1,f2)

def test_near_frames_separate_held_angle_and_finger_transform():
    s,w=sample()
    v=render.near_row(s,.054)
    row=np.array(v['modelPose'])
    assert row.shape==(27,) and row[-1]==.054
    np.testing.assert_allclose(row[:3],[0,0,12],atol=1.e-5)
    assert row[16]-row[2]==pytest.approx(CFG['tip_mm']-137.)
    assert v['modelLive'] and row[13]==0

def test_world_mesh_uses_same_fk_as_tip_solver():
    view=render.Overview()
    s,w=sample(66)
    tip,r=geo.tip_pose(JOINTS,CFG)
    arm=render.MeasuredArm(monotonic_ns(),tuple(JOINTS),.05,1)
    pose=view.fields(w,None,arm)['modelPose']
    assert len(pose)==55 and pose[36]==0
    assert pose[2]==95.
    np.testing.assert_allclose(pose[24:27],tip,atol=2.e-6)
    np.testing.assert_allclose(np.array(pose[52:55]),-r[:,0],atol=1.e-6)

def test_no_near_far_oscillation_or_live_claim_on_stale_frame():
    view=render.Overview()
    arm=render.MeasuredArm(monotonic_ns(),tuple(JOINTS),.05,1)
    cam=object()
    for g,length in [(68.,55),(39.,55),(30.,27),(35.,27),(42.,27),(46.,27),(46.1,55)]:
        s,w=sample(g,cam)
        assert len(view.fields(w,s,arm)['modelPose'])==length
    s,w=sample(13.,cam);assert view.fields(w,s,arm)['modelLive']
    w.wrist.ns+=260_000_000
    stale=view.fields(w,s,arm)
    assert not stale['modelLive'] and stale['modelSource']=='短时遮挡'
    w.wrist.ns+=300_000_000
    assert len(view.fields(w,s,arm)['modelPose'])==55
    w.wrist.generation=2
    assert not view.fields(w,s,None).get("modelPose")

def test_preheld_and_released_have_different_views():
    view=render.Overview();s,w=sample(14.)
    arm=render.MeasuredArm(monotonic_ns(),tuple(JOINTS),.36,2)
    post=view.fields(w,s,arm)
    assert not post['modelLive'] and post['modelPose'][2]==-5.5
    assert len(view.fields(w,s,replace(arm,part=3))['modelPose'])==55

def test_outlier_vs_moving_target_and_symmetry():
    tracker=world.WorldTrack()
    base=world.pose_of(target(),ZERO)
    tracker.push(base)
    # Rotation of 180 degrees leaves the same mechanical slot.
    sym=tracker.push(replace(base,stamp=ZERO+30_000_000,long=-base.long))
    np.testing.assert_allclose(sym.long,base.long)
    assert tracker.push(replace(base,stamp=ZERO+60_000_000,center=base.center+[30.,70.,0.])) is None
    measured=tracker.push(replace(base,stamp=ZERO+90_000_000,center=base.center+[.18,.02,0.]))
    assert 0<measured.center[0]<.17
    assert tracker.push(replace(base,stamp=ZERO+120_000_000,center=base.center+[10.,0.,0.])) is None
    moved=tracker.push(replace(base,stamp=ZERO+155_000_000,center=base.center+[10.8,0.,0.]))
    assert moved.center[0]==10.8
    assert tracker.push(base) is None
    assert tracker.current is moved

@pytest.mark.parametrize('gap',[.5,3.,6.5,55.,70.])
def test_no_control_adjustment_at_entry_or_remote(gap):
    t=target()
    pose=replace(world.pose_of(t,ZERO),center=t.xyz+[.3,.2,.12],count=5)
    assert world.filtered_goal(t,pose,ZERO,t.xyz+[1.,1.,gap]) is t

def test_control_only_reduces_dominant_axis_jitter():
    t=target()
    old=t.points.copy()
    pose=replace(world.pose_of(t,ZERO),center=t.xyz+[.3,.2,.12],count=5)
    final=world.filtered_goal(t,pose,ZERO,t.xyz+[2.,.10,18.])
    np.testing.assert_allclose(final.xyz-t.xyz,[.13,.0,.0],atol=1.e-9)
    np.testing.assert_equal(t.points,old)
    for rejected in (replace(pose,source='housing'),replace(pose,sigma=2.0),replace(pose,count=1)):
        assert world.filtered_goal(t,rejected,ZERO,t.xyz+[2.,4.,18.]) is t

def test_corrected_lens_avoids_folded_outer_range():
    K=wrist.K.copy();K[:2]*=3.
    phi=np.linspace(0.,2*np.pi,800)
    radius=np.linspace(0,1.099,len(phi))
    xy=np.c_[np.sin(phi),np.cos(phi)]*radius[:,None]
    uv=xy*K.diagonal()[:2]+K[:2,2]
    rays=lens.rays(uv,K,wrist.D)
    projected=lens.pixels(np.c_[rays,np.ones(len(rays))],K,wrist.D)
    assert np.max(np.linalg.norm(projected-uv,axis=1))<1.e-6
    far=K[:2,2]+K.diagonal()[:2]*[1.25,0.]
    assert lens.rays(far[None,:],K,wrist.D) is None
    assert lens.rays(far[None,:],K,wrist.D,search=True) is not None
    assert lens.rays(np.array([[np.nan,0.]]),K,wrist.D) is None

@pytest.mark.parametrize("center",[(930,510),(50,48),(1890,20),(1810,992),(410,775)])
def test_work_area_holds_during_short_loss_without_mutating_input(center):
    im=np.full((1080,1920,3),77,np.uint8)
    t=np.asarray(center)
    f=NS(center=t,corners=t+np.array([[-86,115],[84,115],[-75,-95],[77,-95]]))
    s=NS(wrist=NS(ns=ZERO,generation=3,age=.03),cam=object(),face=f,sleeve=None,held=None)
    view=WorkArea()
    for _ in range(5):
        s.wrist.ns+=35_000_000
        a=view.crop(s,im)
    for key in ('wristROI','wristDetailBounds'):
        x,y,w,h=a[key]
        assert min(x,y)>=0 and x+w<=1.000001 and y+h<=1.000001
    s.face=None;s.wrist.ns+=100_000_000
    assert a['wristROI']==view.crop(s,im)['wristROI']
    assert im.min()==im.max()==77
