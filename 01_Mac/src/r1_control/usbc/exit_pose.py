"""Plan the open-jaw exit before entry. Never used to change a loaded pose."""
from __future__ import annotations
import numpy as np
from scipy.spatial.transform import Rotation
import math
from transfer import OBS

def rank(rows,engine,tool,spec,cfg):
    """Prefer an IK branch supporting both full insertion and straight exit."""
    if len(rows)<2:return rows
    from .approach_pose import pose_at,MARGIN
    dz=(55.+cfg['seat_depth_mm'] if getattr(spec,'confidence',None)=='grasp_observation'
        else cfg['post_insert_lift_mm'])
    pos=spec.center-spec.normal*spec.depth+[0.,0.,dz]
    # The candidates are sorted by distance. Only compare nearby alternatives.
    scores=[]
    for i,(cost,pre,end,R,hover) in enumerate(rows[:9]):
        try:
            q=engine.solve(end,OBS,tool,pose_at(pos,R),MARGIN)
            free=bool(np.max(abs(q-end))<.52)
        except (ValueError,RuntimeError):free=False
        if i==0 and free:return rows
        scores.append((cost+(0. if free else .55),i))
    return [rows[i] for _,i in sorted(scores)]+rows[len(scores):]

def rotations(initial):
    for degrees in (3.,5.,7.):
        for direction in (-1.,1.):
            for i in (0,1,2):
                yield Rotation.from_rotvec(np.eye(3)[i]*math.radians(degrees*direction)).as_matrix()@initial

def options(job,p,r,remaining):
    """Only after confirmed release and at least 8 mm of verified straight
    rise. Preserve the same vertical tip line with a small wrist rotation.
    """
    from .cartesian import tool_frame
    from .approach_pose import pose_at,MARGIN,geometry_core
    if not (job.finishing and job.release_started and job.opened and job.effort is not None
            and job.lift_goal is not None and job.cfg['post_insert_lift_mm']-remaining>=8.
            and 1.<remaining<=job.cfg['post_insert_lift_mm']
            and abs(float(p[2]+remaining-job.lift_goal[2]))<1.e-4
            and np.linalg.norm(p[:2]-job.lift_goal[:2])<.8):return []
    arm=getattr(getattr(job.arm,'io',None),'arm',None)
    if arm is None:return []
    with arm._lock:q=arm._q_cmd.copy()
    engine=geometry_core();tool=tool_frame(job.cfg)
    result=[]
    for lift in (remaining,min(remaining,9.),min(remaining,4.)):
        point=p+[0.,0.,lift]
        for angle in rotations(job.lift_rotation):
            job.arm.poll()
            if Rotation.from_matrix(angle@r.T).magnitude()>math.radians(7.01):continue
            try:end=engine.solve(q,OBS,tool,pose_at(point,angle),MARGIN)
            except (ValueError,RuntimeError):continue
            if np.max(abs(end-q))>.34:continue
            cost=.12*(remaining-lift)+np.linalg.norm(end-q)+.018*np.linalg.norm(angle-r)
            result.append((cost,point,angle,False))
        if result:break
    return sorted(result,key=lambda a:a[0])[:4]

def check(route,engine,tool,opening,*,pull_axis=None):
    from clearance import sweep,ENV
    if pull_axis is None:
        if not .30<opening<.65:raise ValueError('张开回执不满足抬手条件')
        normal=np.array([0.,0.,1.])
    else:
        normal=np.asarray(pull_axis,float)
        if (not .009<opening<.18 or normal.shape!=(3,) or not np.isfinite(normal).all()
            or normal[2]<.96 or abs(np.linalg.norm(normal)-1.)>1.e-6):
            raise ValueError('请先重新确认脱开方向和夹持')
    xyz=engine.batch_fk(route.samples[:,0],OBS,tool)[:,:3]*1000.
    d=xyz-xyz[0]
    along=d@normal
    if (not np.isfinite(xyz).all() or np.min(np.diff(along))<-.005
        or np.max(np.linalg.norm(d-along[:,None]*normal,axis=1))>.4):
        raise ValueError('未找到竖直离孔路径')
    for bias in (0.,OBS):
        gap=sweep(route.samples[:,0]+bias,81.*opening+1.6,
                  env={k:ENV[k] for k in ('desk','left')})
        if any(gap[k][0]<=m for k,m in (('self',7.),('desk',8.),('left',30.),('shoulder',4.))):
            raise ValueError('离孔路径净空不足')

