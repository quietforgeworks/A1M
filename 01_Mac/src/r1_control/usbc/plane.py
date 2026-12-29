"""Metric, upward-facing charger geometry. No drive or camera acquisition."""
import cv2 as cv
import numpy as np

def unit_normal(value):
    n=np.asarray(value,float)
    if n.shape!=(3,) or not np.isfinite(n).all() or np.linalg.norm(n)<1e-8:
        raise ValueError("端面法线无效")
    n=n/np.linalg.norm(n)
    return n if n[2]>0 else -n

def planar_pose(C,K,D,face,cfg):
    """Only the four measured dots can establish tilt. Rank both IPPE branches."""
    if not face.slot or face.quality==.33 or getattr(face,'inferred',False) or getattr(face,'recenter_only',False):return None
    w,h=cfg['dot_width_mm']/2,cfg['dot_length_mm']/2
    local=np.array([[-w,-h,0],[w,-h,0],[-w,h,0],[w,h,0],[0,0,0]],float)
    corners=np.ascontiguousarray(face.corners,dtype=np.float64)
    if not np.isfinite(corners).all():return None
    try:_,rs,ts,_=cv.solvePnPGeneric(local[:4],corners,K,D,flags=cv.SOLVEPNP_IPPE)
    except cv.error:return None
    prior=cfg.get('_plane_normal')
    solutions=[]
    for rot,pos in zip(rs,ts):
        R=cv.Rodrigues(rot)[0]
        pc=local@R.T+pos.ravel()
        if not np.isfinite(pc).all() or np.min(pc[:,2])<35:continue
        world=pc@C[:3,:3].T+C[:3,3]
        n=unit_normal(C[:3,:3]@R[:,2])
        if n[2]<.72 or (C[:3,3]-world[-1])@n<=0:continue
        reproj=cv.projectPoints(pc,np.zeros(3),np.zeros(3),K,D)[0].reshape(-1,2)
        rms=np.sqrt(np.mean(np.sum((reproj[:4]-corners)**2,axis=1)))
        err=np.linalg.norm(reproj[-1]-face.center)
        if rms>5. or err>8. or abs(world[-1,2]-cfg['face_z_mm'])>18:continue
        score=rms+.35*err
        if prior is not None:score+=2*np.linalg.norm(n-prior)
        solutions.append((score,world))
    if not solutions:return None
    return min(solutions,key=lambda x:x[0])[1]

def near_plane(C,K,D,uv,cfg,normal):
    """Two known-width marks, constrained to the last reliable face normal."""
    rays=cv.undistortPoints(uv.reshape(-1,1,2),K,D).reshape(2,2)
    rays=np.c_[rays,np.ones(2)]@C[:3,:3].T
    den=rays@normal
    if not np.isfinite(den).all() or np.max(den)>-.2:return None
    rays/=den[:,None]
    span=np.linalg.norm(rays[0]-rays[1])
    if span<1.e-7:return None
    a,b=C[:3,3]-(cfg['dot_width_mm']/span)*rays
    h=np.cross((b-a)/cfg['dot_width_mm'],normal)*cfg['dot_length_mm']
    mid=(a+b)/2
    # The near edge is the lower image edge. Select the facing half-plane.
    points=(np.stack([mid+h/2,mid-h/2])-C[:3,3])@C[:3,:3]
    if points[:,2].min()<=0:return None
    pixels=cv.projectPoints(points,np.zeros(3),np.zeros(3),K,D)[0].reshape(-1,2)
    if pixels[0,1]>pixels[1,1]:h=-h
    center=mid+h/2
    if abs(center[2]-cfg['face_z_mm'])>18:return None
    return np.array([a,b,a+h,b+h,center])
