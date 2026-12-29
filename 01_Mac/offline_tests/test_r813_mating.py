"""Same-plane edge alignment, through-rim tracking and a current-body fallback."""
from types import SimpleNamespace as NS
import numpy as np
import cv2 as cv
import pytest
from scipy.spatial.transform import Rotation
import test_rt123_flow as sim
from r1_control.usbc import geometry_usb as geo,alignment as align
from r1_control.usbc.face_fit import fit_corners
from r1_control.usbc.rim_choice import choose_source
from r1_control.usbc.shell_model import section_fit,bind_rim,registered,view_sections,stadium
from r1_control.usbc.tracking import Tracker
from hardware import StopRequest

def standard():
    cfg=geo.profile()
    face=geo.Target(np.vstack((sim.MARKS,sim.SOCKET)),True)
    return cfg,face,align.axes(face)

@pytest.mark.parametrize('flip',[False,True])
def test_opposed_shell_edges_share_a_plane_across_depth(flip):
    cfg,t,A=standard()
    r=align.tool_rotation(t,sim.ROTATION,cfg,flip)
    n=A[:,2]
    for depth in [-8.,-3.,0.,2.2,5.5]:
        tip=t.xyz-depth*n
        x=section_fit(t,tip,r,cfg)
        assert x.model_ok
        np.testing.assert_allclose(x.body_mm,[.045,.045,.08,.08],atol=1.e-7)
        np.testing.assert_allclose(x.mouth_mm,[.145,.145,.18,.18],atol=1.e-7)
        assert x.gap_mm==pytest.approx(-depth)
        assert x.minimum_mm==pytest.approx(.045)
        assert np.linalg.norm(x.balance_mm)<1.e-8

@pytest.mark.parametrize('d,within',[(.49,True),(.50,True),(.51,False),(.80,False)])
@pytest.mark.parametrize('angle',[0,45,90,120,180,210,270])
def test_radial_contour_not_a_rectangular_or_pixel_gate(angle,d,within):
    cfg,t,B=standard()
    side=d*np.array([np.cos(np.radians(angle)),np.sin(np.radians(angle))])
    x=section_fit(t,t.xyz+B@np.r_[side,5.],sim.ROTATION,cfg)
    assert x.model_ok==within
    np.testing.assert_allclose(x.balance_mm,side,atol=1.e-7)
    assert x.body_mm[0]-x.body_mm[1]==pytest.approx(side[0]*2)
    assert x.body_mm[2]-x.body_mm[3]==pytest.approx(side[1]*2)

@pytest.mark.parametrize('tilt',[1.,-1.5,4.,-4.8])
def test_skewed_shell_runout_checked_at_both_ends(tilt):
    cfg,t,B=standard()
    hand=Rotation.from_rotvec(B[:,0]*np.radians(tilt)).as_matrix()@sim.ROTATION
    x=section_fit(t,t.xyz+5*B[:,2],hand,cfg)
    assert np.linalg.norm(x.runout_mm)==pytest.approx(5.5*abs(np.tan(np.radians(tilt))))
    assert np.linalg.norm(x.balance_mm)==pytest.approx(.5*np.linalg.norm(x.runout_mm))
    assert x.low_lip_gap_mm<x.gap_mm
    tip=t.xyz+5*B[:,2]+.43*(B[:,:2]@np.array(x.runout_mm))/np.linalg.norm(x.runout_mm)
    assert not section_fit(t,tip,hand,cfg).model_ok

@pytest.mark.parametrize('height',[2.5,6.,12.])
def test_drawn_contours_are_in_same_plane_not_the_lip_pixel(height):
    cfg,t,B=standard()
    q=np.degrees(sim.entry_pose(cfg,height,0.,0.))
    port,plug=view_sections(q,t,t.xyz+height*B[:,2],sim.ROTATION,cfg,sim.SHAPE)
    a=geo.intersections(q,port,sim.SHAPE,t.xyz[2])
    b=geo.intersections(q,plug,sim.SHAPE,t.xyz[2])
    for data,size in [(a,[8.34,2.56]),(b,[8.25,2.40])]:
        proj=(data-t.xyz)@B
        np.testing.assert_allclose(np.ptp(proj,0)[:2],size,atol=1.e-6)
        assert np.max(abs((proj.max(0)+proj.min(0))*.5))<1.e-6

def test_marker_bias_once_and_with_new_orientation():
    cfg,t,B=standard()
    m=NS(offset_mm=(.42,-.15),confidence=.92,valid=(True,True),source='both_ends_four_marks',stamp_ns=123)
    tx=bind_rim(t,m,sim.ROTATION,cfg)
    np.testing.assert_array_equal(t.points[:4],tx.points[:4])
    np.testing.assert_allclose((tx.xyz-t.xyz)@B,[.42,-.15,0.],atol=1e-7)
    assert registered(tx,cfg) is tx
    flip=geo.Target(t.points[[2,3,0,1,4]]+[.4,.2,0.],False)
    np.testing.assert_allclose(registered(flip,cfg).xyz,tx.xyz+[.4,.2,0.],atol=1e-7)
    moved=geo.Target(t.points+[17.,0,0],True)
    assert registered(moved,cfg) is moved

@pytest.mark.parametrize('gap',[4.,10.,25.])
@pytest.mark.parametrize('width',[18.5,19.5,20.5])
def test_nonrectangular_optical_pitch_is_supported_only_by_current_corners(width,gap):
    cfg,t,B=standard()
    q=np.degrees(sim.entry_pose(cfg,gap,0.,0.))
    uv=geo.project(q,t.points[:4],sim.SHAPE)
    pts=t.points[:4].copy()
    if uv[:2,1].sum()<uv[2:,1].sum():pts=pts[[2,3,0,1]]
    mid=pts[2:].mean(0)
    pts[2:]=mid+(pts[2:]-mid)*(width/19.5)
    uv=geo.project(q,pts,sim.SHAPE)
    v=fit_corners(q,uv,cfg,20)
    assert v and v.width==width
    assert np.linalg.norm(v.face.xyz-t.xyz)<.01
    assert v.rms<.001
    uv[2]+=[22.,-16.]
    assert fit_corners(q,uv,cfg,21) is None

def test_hysteresis_is_based_on_support_and_not_which_point_is_more_centred():
    assert choose_source(.82,.84,'marks')=='marks'
    assert choose_source(.82,.84,'housing')=='housing'
    assert choose_source(.58,.88,'marks')=='housing'
    assert choose_source(.91,.72,'housing')=='marks'
    assert choose_source(.88,0.,None)=='marks'
    assert choose_source(0.,0.,'marks')=='none'

def shell_case(mp,mode):
    original=sim.wrist_image;pose=sim.entry_pose
    phi=np.linspace(.01,2*np.pi+.01,100,endpoint=False)
    cs=np.column_stack([np.cos(phi),np.sin(phi)])
    def render(q,gap,**kwargs):
        covered=gap<3.77 and (mode!='return' or gap>-3.5)
        layer=original(q,gap,**dict(kwargs,marks=not covered))
        im=np.full(sim.SHAPE,171,np.uint8)
        def draw(length,width,radius,shade):
            xy=np.sign(cs)*([length-radius,width-radius])+radius*cs
            pts=sim.SOCKET+np.outer(xy[:,0],sim.LONG)+np.outer(xy[:,1],sim.SHORT)
            uv=geo.project(np.degrees(q),pts,sim.SHAPE)
            cv.fillConvexPoly(im,np.rint(uv*16).astype(np.int32),(shade,)*3,cv.LINE_AA,shift=4)
        if not (covered and mode=='empty'):
            draw(21.,14.5,5.5,183)
            draw(19.5,13.,4.,144)
        box=im[290:785,680:1180]
        box[:]=cv.GaussianBlur(box,(11,11),1.4)
        roi=layer[170:790,650:1210]
        w=im[170:790,650:1210];cv.copyTo(roi,np.uint8(roi[:,:,0]!=168),w)
        return im
    mp.setattr(sim,'wrist_image',render)
    mp.setattr(sim,'entry_pose',lambda cfg:pose(cfg,5.,.02,.0))
    class BodyCamera(sim.Camera):
        def expose(self,stamp,q,gap):
            super().expose(stamp,q,gap)
            if gap<3.77 and (mode!='return' or gap>-3.5):
                assert self.latest.face is None or self.latest.face.edge is None
                self.missing+=1
            if self.sim.press_starts and self.sim.monotonic()-self.sim.press_starts[0][0]>8.:
                self.sim.cancel.set()
    mp.setattr(sim,'Camera',BodyCamera)
    s=sim.SimClock(mp,'body')
    s.usb.frames=10
    return s

@pytest.mark.parametrize('mode',['return','hidden','empty'])
def test_contact_keeps_the_original_controller_and_observes_the_visible_case(monkeypatch,mode):
    s=shell_case(monkeypatch,mode)
    try:s.run()
    except (StopRequest,RuntimeError):
        if mode!='empty':
            print(s.observation())
            raise
    assert s.usb.missing>2 and s.press_starts
    log=[r['event'] for r in s.records]
    assert 'housing_reference' in log
    if mode=='empty':
        assert not s.grip_calls and 'released' not in log
        assert min(z for _,_,z,_ in s.trajectory)>1.48
    else:
        assert any(v.get('event')=='port_source' and v['source']=='housing' for v in s.records)
        assert log.count('seat_confirmed')==log.count('released')==log.count('lifted')==1
        assert abs(s.grip_calls[0][2]+5.5)<.2
        assert len(s.press_starts)==1
        s.assert_rev123()

