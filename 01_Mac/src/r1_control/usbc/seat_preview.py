"""Project two current, measured marks into candidate end-of-stroke views.

This is a pre-contact correction cue only. No motion, release, depth credit,
or modification of a camera snapshot or contact history is permitted here.
"""
from __future__ import annotations

import math
import cv2 as cv
import numpy as np
import wrist

from .alignment import axes,errors
from .geometry_usb import camera,tip_pose
from .seating import recent_three


def future_side(job,t,p,r,now_ns):
    """Return (straight, after an 85% planar correction), or no preview.

    Sides are signed fractions of observed marker span, using the exact
    convention of seating.contact. All world coordinates are millimetres.
    Both candidates retain the measured hand orientation. Neither changes
    the requested insertion depth or assumes a correction has succeeded.
    """
    if (not getattr(job,'edge_mode',False) or not job.free_observation()
        or not job.grip_ready() or t is None or getattr(t,'recenter_only',False)):
        return None
    shots=tuple(job.seats.samples)
    if (not recent_three(shots,now_ns,age_ns=150_000_000,span_ns=350_000_000)
        or any(getattr(s,'source','marks')!='marks' or s.hidden or s.entering or s.seated
               or s.obstructed or s.shadow<=.10
               or not .70<=(s.sleeve_quality or 0.)<=1. for s in shots)
        or np.ptp([s.span for s in shots])>2.5
        or np.ptp([s.side for s in shots])>.018
        or np.ptp([s.separation for s in shots])>.035):
        return None
    shot=job.tr.latest
    if (not shot or not shot.live() or shot.cam is not job.d.cam
        or shot.wrist.ns!=shots[-1].stamp or shot.seat is not shots[-1]
        or not shot.face or shot.face.edge is None or getattr(shot.face,'recenter_only',False)
        or getattr(shot.face,'measured_marks',0)<2):
        return None
    q=job.exposure_pose(shot.wrist.ns)
    shape=shot.wrist.image.shape
    p=np.asarray(p,float);r=np.asarray(r,float)
    uv=np.asarray(shot.face.edge,float)
    xy=np.array([[s.center,s.shoulder] for s in shots])
    if (q is None or np.shape(q)!=(7,) or not np.isfinite(q).all()
        or shape[:2]!=(1080,1920) or uv.shape!=(2,2) or not np.isfinite(uv).all()
        or not np.isfinite(xy).all() or np.max(np.ptp(xy,axis=0))>2.
        or p.shape!=(3,) or r.shape!=(3,3) or not np.isfinite(p).all() or not np.isfinite(r).all()
        or np.linalg.norm(r.T@r-np.eye(3))>1.e-5):return None
    cfg=job.cfg
    depth=float(cfg['seat_depth_mm'])
    if not 0.<depth<=5.5:return None
    pe,re=tip_pose(q,cfg)
    if np.linalg.norm(pe-p)>.20 or np.linalg.norm(re-r)>.006:return None
    a,b,gap,yaw,tilt=errors(t,p,r,cfg)
    if (not np.isfinite([a,b,gap,yaw,tilt]).all() or not 2.4<gap<=6.
        or abs(yaw)>math.radians(1.1) or tilt>math.radians(1.1)):return None

    # Undistort the actual pair into the observed, possibly tilted plane.
    # The registered aperture may be eccentric; its centre sets the desired
    # tip but must not move the printed marks.
    C,K=camera(q,shape)
    normal=axes(t)[:,2]
    uv=uv[np.argsort(uv[:,0])]
    v=uv[1]-uv[0]
    span=float(np.linalg.norm(v))
    if (not 115.<span<230. or abs(v[1])>.25*span
        or abs(span-shots[-1].span)>.8
        or abs((uv.mean(0)-xy[-1])@v/span**2-shots[-1].side)>.003):return None
    rays=cv.undistortPoints(uv[:,None,:],K,wrist.D).reshape(2,2)
    rays=np.column_stack((rays,np.ones(2)))@C[:3,:3].T
    den=rays@normal
    if not np.isfinite(den).all() or np.max(den)>=-.2:return None
    scale=float((t.xyz-C[:3,3])@normal)/den
    if not np.isfinite(scale).all() or np.min(scale)<=0:return None
    observed=C[:3,3]+rays*scale[:,None]
    marks=np.asarray(t.points[:4],float)
    if (marks.shape!=(4,3) or not np.isfinite(marks).all()
        or abs(np.linalg.norm(observed[1]-observed[0])-cfg['dot_width_mm'])>.35
        or max(np.min(np.linalg.norm(marks-u,axis=1)) for u in observed)>.36):return None

    # Express both candidate poses through the very same paired exposure.
    # If p/r have settled slightly since exposure, also transport the small
    # change in hand rotation. No new tip is inferred from an occluded lip.
    residual=p-t.xyz-normal*gap
    straight=p-normal*(gap+depth)
    corrected=straight-.85*residual
    candidates=np.stack((observed-straight,observed-corrected))
    seen=pe+(candidates@r)@re.T
    local=(seen.reshape(-1,3)-C[:3,3])@C[:3,:3]
    if not np.isfinite(local).all() or np.min(local[:,2])<=0:return None
    points=cv.projectPoints(local,np.zeros(3),np.zeros(3),K,wrist.D)[0].reshape(2,2,2)
    if not np.isfinite(points).all() or (points<=0).any() or (points>=[shape[1],shape[0]]).any():
        return None
    widths=points[:,1]-points[:,0]
    spans=np.linalg.norm(widths,axis=1)
    if min(spans)<=115. or max(spans)>=230. or np.min(widths[:,0])<=0:return None
    relative=points.mean(1)-np.median(xy,axis=0)
    side=np.einsum('ij,ij->i',relative,widths)/spans**2
    return float(side[0]),float(side[1])
