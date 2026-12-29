"""Refit a neural search seed against the current sleeve and metal edges."""
import numpy as np
from dataclasses import replace
from .grip_pose import _scan,_lip,_subpixel,_tilt

def refine(frame,sleeve,result,previous=None):
    if not result or not 0<=frame.age<.16 or sleeve is None or sleeve.bright_transition:return None
    seed_frame=result[0]
    if seed_frame is not frame and (seed_frame is not previous
        or getattr(seed_frame,'generation',None)!=getattr(frame,'generation',None)
        or not 0<frame.ns-seed_frame.ns<=75_000_000):return None
    points=result[1][:5]
    if len(points)!=5 or any(p is None for p in points[2:]):return None
    left,right,top,neck,lip=points
    if not (np.isfinite(points[2:]).all() and np.linalg.norm(top-sleeve.top)<3.
        and 24.<lip[1]-neck[1]<39.
        and abs(neck[0]-lip[0])<5.):return None
    for predicted,measured in ((left,sleeve.jaw_left_px),(right,sleeve.jaw_right_px)):
        if predicted is not None and measured is not None and np.linalg.norm(predicted-measured)>=3.:
            return None
    if sleeve.jaw_confidence<.67 and (sleeve.support<13 or sleeve.wall_rms_px>.55):return None
    seen=_scan(frame.image)
    if seen is None:return None
    _,data=seen
    strip,mid,obs,upper,prior,b,m=data
    u=int(round(neck[1]-250.))
    if not 211<=u<=273 or not 91.<u-upper<129.:return None
    k=u-3+int(np.argmax(-obs[u-3:u+4]))
    if -obs[k]<2.8 or mid[k-6]-mid[k+6]<21. or np.min(
        strip[k-6,24:37]-strip[k+6,24:37])<10.:return None
    y=k+float(_subpixel(-obs,k))
    measured=np.array([792+b+m*y,250.+y])
    if np.linalg.norm(measured-neck)>3.:return None
    tilt=_tilt(sleeve.top,measured,measured+[m*30,30])
    if tilt is None or abs(tilt)>4.5:return None
    s=replace(sleeve,shoulder=measured,shoulder_observed=True,tilt_deg=tilt)
    h=_lip(s,(strip,mid,obs,upper,k,b,m),extended=True)
    if h is None or h.confidence<.72 or np.linalg.norm(h.lip-lip)>2.5:return None
    return h,s
