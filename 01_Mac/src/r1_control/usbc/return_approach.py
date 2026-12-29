"""Continuation from the high, verified USB-C hold, in free space only."""
import numpy as np
from scipy.interpolate import CubicSpline
import math
from .axial_posture import _null_direction
from r1_control.usbc.path_safety import verify_usb_trace
from r1_control.rev123 import geometry_core
from r1_control.rev123_path import RobotunePath
from transfer import OBS

def glide(route,cfg,log):
    from r1_control.usbc.cartesian import tool_frame
    if ((cfg.get('_depth_recovery') or {}).get('source')!='verified_extraction'
        or not route or route.kind!='MoveL' or not route.protect or route.axis is not None
        or route.micro_step is not None or route.done or route.elapsed or route.departing or route.free_alignment
        or not cfg.get('_live_face') or cfg.get('_lateral_monitor') or cfg.get('_open_exit')
        or cfg.get('_released_lift') or cfg.get('_clear_pull')):return route
    tool=tool_frame(cfg)
    center=np.array(cfg['_live_face'])
    K=geometry_core()
    curve=route.samples[:,0]
    frame=K.batch_fk(curve,OBS,tool)
    heights=frame[:,2]*1000.+26.-center[2]
    if (not 42.<heights[0]<63. or not 5.<heights[-1]<18. or heights.min()<4.6
        or np.max(np.diff(heights))>.001 or route.duration<.40 or abs(frame[-1,5]+1.)>.025):return route
    v=_null_direction(K,route.goal,tool)
    if v is None:return route
    if v[2]+v[4]<0:v=-v
    if np.max(abs(route.start-route.measured_start))<.00025:return route
    phase=(heights[0]-heights)/(heights[0]-heights[-1])
    idx=np.unique(np.r_[0,np.searchsorted(phase,np.linspace(0,1,16)),len(phase)-1])
    idx=idx[idx<len(curve)]
    # The bow starts and ends at the original joint coordinates.
    # Choose its sign in encoder space, independent of SVD sign.
    for a in (85.,55.25,34.):
        try:
            seed=curve-np.outer((256./27.)*phase**3*(1.-phase),v)*a*.001
            difference=[]
            for i in idx:
                pose=K.fk(curve[i]+OBS,tool)
                sol=K.solve(seed[i],OBS,tool,pose,math.radians(2.65))
                difference.append(sol-seed[i])
            if np.max(abs(np.array(difference)))>.023:continue
            pts=seed+CubicSpline(phase[idx],np.array(difference))(phase)
            pts[0]=route.start
            pts[-1]=route.goal
            target=RobotunePath(pts,route.measured_start,route.limits[0].max(),'MoveL',
                protect=True,minimum=route.duration)
            if (not np.array_equal(route.limits,target.limits) or target.duration>route.duration*1.25):continue
            y=K.batch_fk(target.samples[:,0],OBS,tool)
            h=y[:,2]*1000.+26.-center[2]
            if (np.min(h)<4.6 or np.max(np.diff(h))>.001 or abs(h[-1]-heights[-1])>.004
                or np.linalg.norm(y[-1,:3]-frame[-1,:3])>.000008
                or np.linalg.norm(y[-1,3:]-frame[-1,3:])>.0003):continue
            x=(heights[0]-h)/(heights[0]-heights[-1])
            compare=np.array([np.interp(x,phase,f) for f in frame.T]).T
            if (np.max(np.linalg.norm(y[:,:3]-compare[:,:3],axis=1))>.000025
                or np.max(np.linalg.norm(y[:,3:]-compare[:,3:],axis=1))>.00035):continue
            speed=lambda xyz: np.max(np.linalg.norm(np.diff(xyz[:,:3],axis=0),axis=1))/.01
            if speed(y)>min(.100,speed(frame)+.00001):continue
            for trace in target.validation_paths():verify_usb_trace(trace,'空中调姿')
            target.lowest_tip=min(route.lowest_tip,26.+1000.*min(y[:,2]))
            log('return_arc',amplitude_mrad=a,height_mm=h[-1],duration_s=target.duration)
            return target
        except (ValueError,RuntimeError,ArithmeticError,np.linalg.LinAlgError):continue
    return route


def observation(job,t,p,r,options,now):
    # Never extend a stored pose into a command. Requested direction and
    # height use today's observed mark pair in the current camera frame.
    if (job.occupied or not job.edge_mode or not job.free_observation()
        or not job.grip_ready() or not options or t.slot or job.effort is None
        or job.effort.error or getattr(job,'_return_approached',False)
        or getattr(job,'recheck_before_rim',False) or getattr(t,'recenter_only',False)):
        return options
    marker=job.cfg.get('_depth_recovery') or {}
    if (marker.get('source')!='verified_extraction' or job.cfg.get('_plane_normal') is None
        or not 0<=now-marker.get('stamp_ns',0)<5_000_000_000):return options
    s=job.tr.latest
    if (not s or not s.live() or s.cam is not job.d.cam
        or not 0<=now-s.wrist.ns<220_000_000 or not s.face or s.face.edge is None
        or getattr(s.face,'recenter_only',False) or getattr(s.face,'measured_marks',0)<2
        or getattr(s.face,'housing',None) is not None or getattr(s,'contact_occluded',False)
        or s.seat and (s.seat.obstructed or s.seat.hidden or s.seat.entering)
        or job.grip_slip.status!='stable'):return options
    from .alignment import axes,errors,tool_rotation
    a,b,g,y,u=errors(t,p,r,job.cfg)
    n=axes(t)[:,2]
    ref=job.arm.commanded_tip()
    drift=np.linalg.norm(ref-p)
    if (not .10<drift<2.5 or not 40.<g<=62. or not math.hypot(a,b)<1.
        or not abs(y)<.025 or not u<.064 or not n[2]>.98
        or not (ref-t.xyz)@n>37.):return options
    goal=t.xyz+12.*n
    if goal[2]<job.cfg['face_z_mm']+6.:return options
    job._return_approached=True
    job.log('return_observation',stamp=s.wrist.ns,gap_mm=g,goal=goal,follow_mm=drift)
    return [(0.,goal,tool_rotation(t,r,job.cfg),False),*options]
