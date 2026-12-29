from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import cv2 as cv
from scipy.spatial.transform import Rotation
from r1_control.usbc.alignment import Fit,axes
from r1_control.usbc.geometry_usb import Target,profile,Face
from r1_control.usbc.plane import near_plane,planar_pose
from r1_control.usbc.tracking import Tracker,Snapshot

def test_tilt_to_partial_edge():
    K=np.array([[930.,0,960],[0,930,540],[0,0,1.]])
    D=np.zeros(5)
    for yaw in range(0,360,15):
        for tilt in [-22.,-7.,7.,22.]:
            cfg=profile()
            fit=Fit(cfg)
            R=Rotation.from_euler("zyx",[yaw,tilt,6],degrees=True).as_matrix()
            center=np.array([4.,0.,74.])
            obj=fit.obj@R.T+center
            for dx in [0.,9.]:
                C=np.diag([1.,-1.,-1.,1.]);C[:3,3]=[dx,0,240.]
                pc=(obj-C[:3,3])@C[:3,:3]
                uv=cv.projectPoints(pc,np.zeros(3),np.zeros(3),K,D)[0].reshape(-1,2)
                f=Face(uv[:4],uv[-1],True,.22)
                measured=planar_pose(C,K,D,f,cfg)
                assert measured is not None
                np.testing.assert_allclose(measured[-1],center,atol=.001)
                with patch("r1_control.usbc.alignment.camera",return_value=(C,K)),patch("r1_control.usbc.alignment.wrist.D",D):
                    fit.update_plane([None],[f],(1080,1920))
                if dx==0:assert '_plane_normal' not in cfg
            n=np.array(cfg['_plane_normal'])
            np.testing.assert_allclose(n,R[:,2],atol=1e-4)
            pair=max([uv[:2],uv[2:4]],key=lambda p:p[:,1].mean())
            world=near_plane(C,K,D,pair,cfg,n)
            np.testing.assert_allclose(world[-1],center,atol=.001)
            np.testing.assert_allclose(axes(Target(world,False))[:,2],n,atol=.001)
            f.inferred=True
            assert planar_pose(C,K,D,f,cfg) is None
            fit.clear()
            assert '_plane_normal' not in cfg

def test_native_view_does_not_change_measurements():
    a=SimpleNamespace(seq=1,image=np.zeros((480,640,3),np.uint8),native_color=np.zeros((960,1280,3),np.uint8))
    b=SimpleNamespace(image=np.zeros((1080,1920,3),np.uint8))
    out=Tracker().preview(Snapshot(None,a,b,np.array([320,300]),None,(None,[925,490])))
    assert out['scene'].shape==(960,1280,3) and out['wrist'].shape==(540,960,3)
    assert not (a.image.any() or a.native_color.any() or b.image.any())

def test_estimate_is_distinct_from_measured_rim():
    from r1_control.usbc.tracking import projected_outline
    pts=np.array([[850.,605.],[1010.,605.],[850.,385.],[1010.,385.]])
    f=Face(pts,pts.mean(0),False,.51,edge=pts[:2],inferred=True)
    assert np.linalg.norm(projected_outline(f).mean(0)-f.center)<2
    f.inferred=False
    assert projected_outline(f) is None
    f.inferred=True;f.rim=pts
    assert projected_outline(f) is None
