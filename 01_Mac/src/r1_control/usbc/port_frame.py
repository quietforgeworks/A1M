"""Shared coordinate convention. Millimetres, radians, outward +Z."""
import numpy as np
from .geometry_usb import delta
from .plug_axis import hand_rotation,plug_rotation

def unit(v):return v/np.linalg.norm(v)
def axes(target):
    a,b,c,d=target.points[:4]
    long=unit(c+d-a-b)
    n=unit(np.cross(long,b-a))
    if n[2]<0:n=-n
    return np.column_stack([long,np.cross(n,long),n])

def errors(target,tip,rotation,cfg):
    frame=axes(target)
    along,across,gap=frame.T@(tip-target.xyz)
    rotation=plug_rotation(rotation,cfg)
    twist=np.deg2rad(cfg['plug_twist_deg'])
    plug=rotation[:,2]*np.cos(twist)+rotation[:,1]*np.sin(twist)
    uv=frame.T@plug
    turn=delta(0,np.arctan2(uv[1],uv[0]))
    tilt=np.arccos(np.clip(-frame[:,2]@rotation[:,0],-1,1))
    return np.array([along,across,gap,turn,tilt])

def tool_rotation(target,r,cfg,flip=False):
    x,y,n=axes(target).T
    if (x@plug_rotation(r,cfg)[:,2]<0)!=flip:x=-x;y=-y
    a=np.deg2rad(cfg['plug_twist_deg'])
    z=x*np.cos(a)-y*np.sin(a)
    return hand_rotation(np.column_stack([-n,np.cross(z,-n),z]),cfg)

