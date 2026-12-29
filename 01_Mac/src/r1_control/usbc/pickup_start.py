"""Opt-in load acquisition for a cable already between passive fingers."""
import time
import numpy as np
from .removal import GraspMixin,loaded
from .plug_model import measure_lip
from .insertion_guard import _stationary

def ready(state):
    g=state.get('gripper') or {}
    return (_stationary(state) and state.get('mode')=='cartesian' and g.get('detected')
            and g.get('mode')==int(bool(g.get('active'))) and not loaded(g) and not g.get('fault')
            and not g.get('error_code') and .009<g.get('opening',0.)<.10
            and g.get('speed_percent',0)>0 and abs(g.get('dq_rad_s',1))<.06)

def contour_lip(shot,cfg):
    """Use the current preview contour only with independent end-edge support."""
    from .grip_pose import GripObservation
    from .plug_model import _centres,LipMeasurement
    import cv2 as cv
    h=shot.held;s=shot.sleeve
    if (type(h) is not GripObservation or h.foreshortened or shot.seat is not None
        or getattr(shot,'occupied',False) or getattr(shot,'contact_occluded',False)
        or s is None or not s.shoulder_observed or s.bright_transition
        or min(h.confidence,s.confidence,s.jaw_confidence)<.70 or h.support<12
        or h.wall_rms_px>.65 or not 24.<h.lip[1]-s.shoulder[1]<42.
        or abs(h.tilt_deg)>4.5 or not 0<=getattr(shot.wrist,'age',float('inf'))<.18):return None
    if shot.face is not None and not np.linalg.norm(shot.face.center-h.lip)>100.:return None
    x,y=h.lip
    tile=cv.getRectSubPix(shot.wrist.image,(41,35),(float(x),float(y-7)))
    g=cv.GaussianBlur(cv.cvtColor(tile,cv.COLOR_BGR2GRAY),(3,3),.8).astype(float)
    # Two sides of the shaft must differ from the background over its length.
    shaft=g[3:14,16:25].mean(1)
    left=g[3:14,1:6].mean(1)-shaft
    right=g[3:14,-6:-1].mean(1)-shaft
    if np.count_nonzero((left>12)&(right>12))<9:return None
    d=np.gradient(g[:,16:25],axis=0)[21:29]
    peaks=d.argmax(0)+21
    if np.count_nonzero(d.max(0)>3.)<7 or np.ptp(peaks)>3 or abs(np.median(peaks)-24)>2:return None
    if np.median(g[30:34,16:25])-np.median(shaft)<15:return None
    result=_centres(h.lip,shot.wrist.image.shape,cfg)
    if result is None or not np.isfinite(result).all():return None
    xy,px=result
    return LipMeasurement(xy,h.lip.copy(),px,min(s.confidence,h.confidence),shot.wrist.ns,
            float(h.outline[5,0]-h.outline[8,0]),h.support,float(np.ptp(peaks)),'metal_lip_contour')

def one_pad_center(image,sleeve):
    """A measured pad and the calibrated grip window can locate the sleeve."""
    import cv2 as cv
    from .grip_pose import _JCOL_FINE,_JX_FINE,_finger_corners
    height=float(sleeve.shoulder[1]-sleeve.top[1])
    if (image.shape!=(1080,1920,3) or sleeve.confidence<.74
        or sleeve.wall_rms_px>.70 or not 60.<height<160.):return None
    axis=sleeve.top+(442.-sleeve.top[1])*(sleeve.shoulder-sleeve.top)/height
    dx=int(np.clip(round(axis[0]-929.),-40,40))
    for offset in dict.fromkeys((0,dx)):
        tile=image[250:590,792+offset:1072+offset]
        gray=cv.GaussianBlur(cv.cvtColor(tile,cv.COLOR_BGR2GRAY).astype(np.float32),(7,7),1.25)
        for side in (0,1):
            pad=_finger_corners(gray,_JX_FINE,_JCOL_FINE,True,only_side=side)
            if pad is None or pad[1]<.73:continue
            x,y=pad[0]+[offset,0]
            if not sleeve.top[1]+8.<y<sleeve.shoulder[1]-8.:continue
            center=sleeve.top[0]+(y-sleeve.top[1])*(sleeve.shoulder[0]-sleeve.top[0])/height
            inward=(center-x)*(1. if side==0 else -1.)
            if 46.<inward<57. and inward+sleeve.width_px*.5<82.:
                return np.array([x+(51.5 if side==0 else -51.5),y])
    return None


def evidence(shot,cfg,*,partial_pad=False):
    """One visual verdict for the UI and the pre-grasp command gate."""
    from .vision import skin_on_target
    s=shot.sleeve
    if shot.held is None:return None,'等待线头'
    if not 0<=getattr(shot.wrist,'age',float('inf'))<.18:return None,'等待新帧'
    if (getattr(shot,'contact_occluded',False) or getattr(shot,'occupied',False)
        or (shot.seat and (shot.seat.obstructed or shot.seat.hidden or shot.seat.entering or shot.seat.seated))):
        return None,'核对插口遮挡'
    if not s or not s.shoulder_observed or s.confidence<.65 or s.bright_transition:
        return None,'套管边缘不清'
    center=s.jaw_center_px if s.jaw_confidence>=.67 else None
    if center is None and partial_pad:center=one_pad_center(shot.wrist.image,s)
    if center is None:return None,'夹爪位置未确认'
    x,y=center
    span=s.shoulder[1]-s.top[1]
    if not span>0 or not s.top[1]<y<s.shoulder[1]:return None,'套管未跨过夹持线'
    # Test where the sleeve actually passes through the pads, not its lower end.
    axis=s.top[0]+(y-s.top[1])*(s.shoulder[0]-s.top[0])/span
    if not abs(axis-x)<=6.:return None,'线头偏离指间'
    x,y=np.rint([x,y]).astype(int)
    if skin_on_target(shot.wrist.image[y-22:y+44,x-43:x+44]):return None,'夹持区有遮挡'
    lip=measure_lip(shot,cfg,acquiring=True)
    if lip is None:lip=contour_lip(shot,cfg)
    if lip is None or not lip.source.startswith('metal_lip'):
        return None,'金属末端待确认'
    return lip,'线头在指间'

def secure(job,state):
    if not ready(state):
        g=state.get('gripper') or {}
        if (state.get('mode')=='cartesian' and g.get('detected')
            and not g.get('fault') and not g.get('error_code') and g.get('speed_percent',0.)>0
            and .009<g.get('opening',0.)<.10):
            settle=time.monotonic()+.45
            while not ready(state) and time.monotonic()<settle:
                job.arm.poll()
                job.d.cancel.wait(.02)
                state=job.arm.read()
                if loaded(state.get('gripper') or {}):return
        if not ready(state):raise RuntimeError('夹紧前夹爪或关节尚未停稳，已保持当前位置')
    job.status('核对线头','确认外露金属与夹持位置',.06)
    deadline=time.monotonic()+4.
    prev=None;last=None;reason="等待新帧";counts={};seen=False
    while time.monotonic()<deadline:
        job.arm.poll()
        shot=job.tr.latest
        if not shot or not shot.live() or shot.cam is not job.d.cam or shot.wrist.ns==last:
            job.d.cancel.wait(.012);continue
        last=shot.wrist.ns
        seen=seen or shot.held is not None
        lip,reason=evidence(shot,job.cfg,partial_pad=getattr(job,'single_stroke',False))
        counts[reason]=counts.get(reason,0)+1
        if lip is None:
            if reason in ('核对插口遮挡','套管未跨过夹持线','线头偏离指间','夹持区有遮挡'):
                prev=None
            continue
        reason='线头位置尚未稳定'
        if prev and 0<last-prev.stamp_ns<260_000_000 and np.linalg.norm(lip.center_xy_mm-prev.center_xy_mm)<.45:
            current=job.arm.read()
            if not ready(current) or abs(current['gripper']['opening']-state['gripper']['opening'])>.004:
                raise RuntimeError('夹持位置变化，请重新确认')
            try:
                GraspMixin.close_cable(job)
            finally:
                job.tr.pull_locked=False
                job.engaged=False
                job.effort.mark('approach')
            if not loaded(job.arm.read()['gripper']):raise RuntimeError('未确认夹紧，机械臂保持')
            return
        prev=lip
    job.log('pickup_evidence',frames=counts,last_reason=reason)
    if seen and reason=='等待线头':reason='线头轮廓间歇丢失'
    raise RuntimeError('未夹紧 · '+reason)
