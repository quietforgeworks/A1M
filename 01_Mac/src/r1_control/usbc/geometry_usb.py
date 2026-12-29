import numpy as np
import cv2 as cv
from pathlib import Path
import json
import wrist
from transfer import CAM,xy
from .contracts import Face
from .plane import unit_normal,planar_pose,near_plane

def profile():
    return json.loads(Path(__file__).with_name('profile.json').read_text())

def top(pixel,cfg):
    return np.r_[xy(CAM,np.array([pixel]),cfg['face_z_mm'])[0],cfg['face_z_mm']]

def orientation(theta):
    z=np.array([np.cos(theta),np.sin(theta),0.])
    x=np.array([0.,0.,-1.])
    return np.column_stack((x,np.cross(z,x),z))

def yaw(r):return np.arctan2(r[1,2],r[0,2])
def delta(a,b):return (a-b+np.pi/2)%np.pi-np.pi/2

def tool_offset(cfg):
    return np.array([cfg['tip_mm']-143.3,cfg['tip_side_mm'],cfg['tip_cross_mm']])

def tip_pose(q,cfg):
    T=wrist.tool(q)
    return T[:3,3]+T[:3,:3]@tool_offset(cfg),T[:3,:3]

def camera(q,shape):
    K=wrist.K.copy();K[:2]*=shape[1]/640
    return wrist.tool(q)@wrist.A,K

def project(q,points,shape):
    C,K=camera(q,shape)
    local=(np.atleast_2d(points)-C[:3,3])@C[:3,:3]
    if local[:,2].min()<=0:return None
    return cv.projectPoints(local,np.zeros(3),np.zeros(3),K,wrist.D)[0].reshape(-1,2)

def intersections(q,pixels,shape,z,*,normal=None):
    C,K=camera(q,shape)
    from .wrist_lens import rays as calibrated_rays
    rays=calibrated_rays(np.asarray(pixels,float).reshape(-1,2),K,wrist.D)
    if rays is None:return None
    directions=np.c_[rays,np.ones(len(rays))]@C[:3,:3].T
    if normal is None:
        if np.any(directions[:,2]>=-.1):return None
        return C[:3,3]+directions*((z-C[2,3])/directions[:,2:])
    normals=np.asarray(normal,float)
    distance=float((np.asarray(z)-C[:3,3])@normals)
    den=directions@normals
    if distance>=0. or np.any(den>=-.1):return None
    return C[:3,3]+directions*(distance/den)[:,None]

class Target:
    def __init__(self,world,slot,*,recenter_only=False):
        self.recenter_only=bool(recenter_only)
        self.xyz=world[-1];self.points=world;self.slot=slot
        h=world[2:4].mean(0)-world[:2].mean(0)
        self.angle=np.arctan2(h[1],h[0])
    def predict(self,q,shape):
        uv=project(q,self.points,shape)
        return None if uv is None else Face(uv[:4],uv[-1],False,0.)
    @classmethod
    def observe(cls,q,face,shape,cfg):
        if face is None or getattr(face,"recenter_only",False):return None
        if getattr(face,'housing',None) is not None:return face.housing.target
        C,K=camera(q,shape)
        if getattr(face,'plugged',False):
            # The plug is present; the slot is hidden. Use directly measured
            # marks, never a dark pixel or the far end of the cable as origin.
            world=face.post_points@C[:3,:3].T+C[:3,3]
            n=C[:3,:3]@face.post_axis
            if abs(world[-1,2]-cfg['face_z_mm'])>18. or n[2]<.78:return None
            if face.edge is not None and n[2]>.96:
                # With the upward-facing charger, an oblique four-point
                # solution can over-tilt a flat surface. Check against the
                # directly observed near edge before using its constrained pose.
                near=edge_target(q,[face],shape,cfg)
                if near is not None and np.linalg.norm(near.xyz-world[-1])<5.:
                    return near
            return cls(world,False)
        world=planar_pose(C,K,wrist.D,face,cfg)
        if world is not None:return cls(world,True)
        if face.edge is not None:
            near=edge_target(q,[face],shape,cfg)
            if near is not None:return near
        uv=np.vstack([face.corners,face.center])
        z=cfg['face_z_mm']
        points=intersections(q,uv,shape,z)
        if points is None:return None
        # The legacy fisheye coefficients are not invertible at every edge.
        # Require that the reconstructed points map back onto this image.
        projected=project(q,points,shape)
        if projected is None or np.max(np.linalg.norm(projected-uv,axis=1))>6:return None
        # Known plane dimensions set scale. Use IPPE's two planar solutions
        # only when all four marks were directly observed.
        w=cfg['dot_width_mm'];h=cfg['dot_length_mm']
        a,b,c,d=points[:4]
        scale=np.mean([np.linalg.norm(b-a)/w,np.linalg.norm(d-c)/w,np.linalg.norm(c-a)/h,np.linalg.norm(d-b)/h])
        if not .45<scale<1.9:return None
        measured_z=C[2,3]+(z-C[2,3])/scale
        # Incomplete face: retain a coarse centre for re-observation only.
        if face.slot and abs(measured_z-z)<8:
            points=intersections(q,uv,shape,measured_z)
        return cls(points,face.slot)

def held_tip(im,cfg):
    from .outlines import plug
    contour=plug(im)
    return None if contour is None else grip_sample(contour[1],im.shape,cfg)

def edge_target(q,faces,shape,cfg,*,raw=False):
    """Reconstruct a charger face from its near-side fiducials.
    The known separation provides depth independently of the apparent hole."""
    if not faces or faces[-1].edge is None or any(getattr(f,"recenter_only",False) for f in faces):return None
    # Workpiece contours are measured independently. Preserve their 3-D
    # pose; do not triangulate a projected mark a second time.
    backup=getattr(faces[-1],"housing",None)
    if backup is not None:
        return backup.target
    faces=[f for f in faces if getattr(f,'housing',None) is None]
    pairs=[np.asarray(f.edge,float) for f in faces if f.edge is not None]
    if any(pair.shape!=(2,2) or not np.isfinite(pair).all() for pair in pairs):return None
    C,K=camera(q,shape)
    tool=wrist.tool(q)
    normal=unit_normal(cfg.get("_plane_normal",[0.,0.,1.]))
    if normal@tool[:3,0]>-.963:return None
    from .precision import consistent_pair
    uv=pairs[0] if len(pairs)==1 else consistent_pair(pairs)
    if uv is None:return None
    points=near_plane(C,K,wrist.D,uv,cfg,normal)
    if points is None:return None
    far=cfg.get('_far_width_mm')
    if far is not None and np.isfinite(far) and abs(far-cfg['dot_width_mm'])<=1.01:
        mid=points[2:4].mean(axis=0)
        points[2:4]=mid+(points[2:4]-mid)*(far/cfg['dot_width_mm'])
    t=Target(points,False)
    if not raw and cfg.get('_rim_anchor') is not None:
        from .shell_model import registered
        t=registered(t,cfg)
    return t

def grip_sample(uv,shape,cfg):
    # Map the visible lip to the taught entrance plane. This calibration is
    # local to the fixed plug geometry and the wrist mount, never base XYZ.
    A=wrist.A
    K=wrist.K.copy();K[:2]*=shape[1]/640
    teach=cfg['entrance_reference']
    uv0=np.array(teach['lip_px'])*shape[1]/1920
    rays=cv.undistortPoints(np.array([uv,uv0],float).reshape(-1,1,2),K,wrist.D).reshape(-1,2)
    rays=np.c_[rays,np.ones(2)]@A[:3,:3].T
    if np.min(abs(rays[:,2]))<.05:return None
    depth=teach['center_mm'][2]+cfg['plug_width_mm']/2
    xyz=A[:3,3]+rays*((depth-A[2,3])/rays[:,2:])
    return np.array(teach['center_mm'])[:2]+(xyz[0]-xyz[1])[:2]

def register_edges(poses,frames,shape,plane_z,*,plane=None):
    """Express measured near marks in the newest camera frame before averaging."""
    from dataclasses import replace
    if not frames or frames[-1].edge is None or len(poses)!=len(frames):return []
    if any(getattr(f,'recenter_only',False) for f in frames):return []
    newest=poses[-1];result=[]
    last=frames[-1]
    current=np.asarray(last.edge,float)
    if current.shape!=(2,2) or not np.isfinite(current).all():return []
    baseline=current[1]-current[0]
    span=np.linalg.norm(baseline)
    if span<1.e-6:return []
    for q,face in zip(poses[:-1],frames[:-1]):
        if face.edge is None:continue
        edge=np.asarray(face.edge,float)
        if edge.shape!=(2,2) or not np.isfinite(edge).all():continue
        if plane is None:points=intersections(q,face.edge,shape,plane_z)
        else:
            center,normal=plane
            C,K=camera(q,shape)
            rays=cv.undistortPoints(np.asarray(face.edge,float)[:,None,:],K,wrist.D).reshape(2,2)
            rays=np.c_[rays,np.ones(2)]@C[:3,:3].T
            den=rays@normal
            if np.any(den>-.2):continue
            points=C[:3,3]+rays*((center-C[:3,3])@normal/den[:,None])
        if points is None:continue
        measured=project(q,points,shape)
        predicted=project(newest,points,shape)
        if measured is None or predicted is None:continue
        if not np.isfinite([measured,predicted]).all():continue
        if np.max(abs(measured-face.edge))>.5:continue
        # Compare measured pairs *after* warping into the latest camera.
        # At 160 px across 19.5 mm a 7 px shift is roughly 0.85 mm.
        # Never combine a displaced target with an old majority, or fall
        # back to mixing the raw pixels of different exposures.
        direction=predicted[1]-predicted[0]
        if np.linalg.norm(direction-baseline)>min(2.5,.015*span):continue
        if abs(np.linalg.norm(direction)-span)>min(1.5,.009*span):continue
        if np.linalg.norm((predicted-current).mean(axis=0))>min(2.5,.012*span):continue
        result.append(replace(face,edge=predicted))
    return result+[last]
