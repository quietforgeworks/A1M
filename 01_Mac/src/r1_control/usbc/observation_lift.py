"""Level out a clearly free, low wrist before turning toward a distant target."""
from collections import deque
from types import SimpleNamespace
import numpy as np
from .scene_transfer import _free
from .geometry_usb import tip_pose
from .seating import SeatHistory

def request(job,shot,q,p,r,now):
    from .cartesian_guidance import controller
    if (not job.free_observation() or not shot or not shot.face
        or not getattr(job,'grip_ready',lambda:False)() or not getattr(job,'effort',None)
        or job.effort.error or not getattr(job,'slip_tracker',None)
        or not hasattr(job.arm,'commanded_tip') or getattr(job,'_freed_view',False)
        or getattr(shot,'contact_occluded',False) or q is None
        or getattr(job,'recheck_before_rim',False) or getattr(job,'partial_baseline',None) is not None
        or getattr(job,'air_break_kind',None) or r[2,0]>-.994):
        return False
    f=shot.face
    if (not shot.held or not f.measured_marks>=2 or
        not 0<=now-shot.wrist.ns<155_000_000 or not 0<=shot.wrist.age<.16):return False
    # A long exposed shaft, far from a visible port, is necessary. A prior
    # estimate or a camera-frame displacement alone never clears a contact.
    separation=np.linalg.norm(np.asarray(shot.held[1])-np.asarray(f.center))
    if separation<40.:return False
    if not f.slot and not getattr(f,'outline_only',False) and separation<135.:
        # At large yaw the near pair remains measurable but the contact
        # photometry strip leaves the ROI. Demand separation ACROSS the
        # known chord, well beyond the width of the slot and plug together.
        edge=np.asarray(getattr(f,'edge',None),float)
        if edge.shape!=(2,2) or separation<90. or shot.seat is not None:return False
        chord=edge[1]-edge[0];span=np.linalg.norm(chord)
        if (not 104.<span<226. or abs(chord[1])<.25*span or
            abs((np.asarray(shot.held[1])-f.center)@chord)<.38*span*span):return False
    if shot.seat is not None and (shot.seat.obstructed or shot.seat.hidden or shot.seat.entering
        or shot.seat.seated or shot.seat.separation<.75 or shot.seat.shadow<.1):return False
    z=min(float(p[2]),float(job.arm.commanded_tip()[2]))-job.cfg['face_z_mm']
    if not 2.5<z<33.:return False
    old=getattr(job,'_low_free_samples',None)
    if old is None:old=job._low_free_samples=deque(maxlen=3)
    if old and (shot.cam is not old[-1].cam or
                getattr(shot.wrist,'generation',0)!=getattr(old[-1].wrist,'generation',0)
                or np.linalg.norm(shot.face.center-old[-1].face.center)>8.):
        old.clear()
    if not old or old[-1].wrist.ns<shot.wrist.ns:old.append(shot)
    if len(old)<3:
        job.status('低位调整取景','先保持夹紧，核对线头与端面是否分离',.21)
        return True
    feedback=[]
    if not _free(job,SimpleNamespace(wrist_rows=old,last=0),now,report=feedback):
        if not feedback:return False
        if feedback[-1]!=getattr(job,'_free_lift_feedback',None):
            job.log('observation_load',reason=feedback[-1])
            job._free_lift_feedback=feedback[-1]
        waiting='负载' in feedback[-1]
        job.status('待卸力' if waiting else '低位取景',
                   feedback[-1]+'。已保持夹持，负载消退且复核通过后再抬起。按暂停可接管。',.21)
        return True
    for row in old:
        recorded=job.exposure_pose(row.wrist.ns)
        if recorded is None:return False
        pt,rot=tip_pose(recorded,job.cfg)
        if np.linalg.norm(pt-p)>.25 or np.linalg.norm(rot-r)>.0025:return False
    # Never move on an old exposure after a long computation or a cancelled job.
    job.arm.poll()
    job.log('outside_view_lift',height_mm=z,pixel_separation=separation)
    job.tr.prediction=None
    job.target=job.anchor=job.stable_scene=job.global_lock=None
    job.fit.clear();job.progress.clear();job.seats=SeatHistory()
    job.approach_sample=job.entry_stamp=None;controller(job).reset()
    job.pending_view=job.edge_mode=job.observing=job.near=False
    old.clear()
    job.reacquire(p,r)
    job._freed_view=True
    return True
