import numpy as np
import pytest
from r1_control.usbc.geometry_usb import project,register_edges,Face,Target,profile
from r1_control.usbc.torque import tool_projection,sustained_load,summarize
from r1_control.usbc.geometry_usb import tip_pose

def test_registered_edge():
    q=np.array([18.,109.,10.,87.,-81.,-5.,-69.])
    qs=[q+[.25,0,0,0,0,0,0],q+[.11,0,0,0,0,0,0],q]
    shape=(1080,1920)
    edges=np.array([[-82.,-315.,74.],[-82.,-295.,74.]])
    frames=[Face(None,None,False,.51,edge=project(a,edges,shape)) for a in qs]
    registered=register_edges(qs,frames,shape,74.)
    assert len(registered)==3
    assert np.max(abs(frames[0].edge-frames[-1].edge))>1
    for f in registered:np.testing.assert_allclose(f.edge,frames[-1].edge,atol=1e-3)
    frames[-1].edge=None
    assert not register_edges(qs,frames,shape,74.)

def test_projection_jacobian():
    q=np.radians([18.,109.,10.,87.,-81.,-5.,-69.])
    cfg=profile()
    n=np.array([.05,-.02,1.]);n/=np.linalg.norm(n)
    xyz,jac=tool_projection(q,n,cfg)
    np.testing.assert_allclose(xyz,tip_pose(np.degrees(q),cfg)[0],atol=1.e-8)
    def f(q):return tip_pose(np.degrees(q),cfg)[0]@n
    h=1.e-6
    approx=[(f(q+e*h)-f(q-e*h))/(2*h) for e in np.eye(7)]
    np.testing.assert_allclose(jac,approx,atol=1e-5)

def test_load():
    s=dict(status='measured',samples=55,max_gap_ms=20,tail_nm=.9,peak_nm=1.)
    assert sustained_load(s)
    for fields in [dict(status='unavailable'),dict(tail_nm=.4),dict(load_break=True),dict(max_gap_ms=70),dict(samples=1)]:
        assert not sustained_load(dict(s,**fields))

def test_transverse_motion_is_not_axial():
    t=np.arange(0.,.60,.01)
    pos=np.zeros((len(t),3));pos[t>.33,2]=-4.
    tau=np.ones((len(t),7));tau[t>.33]=0.
    jac=np.ones_like(tau)
    result=summarize(t,pos,tau,np.zeros_like(tau),jac,np.zeros(len(t)),.20,np.array([1.,0,0]))
    assert result['z_travel_mm']==4 and result['axial_travel_mm']==0 and not result['load_break']
