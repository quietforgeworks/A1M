"""Choose corrections in the moving socket frame. Never grant entry or release."""
import math
import numpy as np
from .alignment import axes
from .geometry_usb import delta

def select_correction(job,t,p,r,along,across,gap,turn,tilt):
    original=(float(along),float(across),None)
    if (job.occupied or job.engaged or job.contact_sent or getattr(job,'hold_for_contact',False)
        or job.contact_start is not None or job.baseline is not None or not job.edge_mode
        or not 2.4<gap<15. or abs(turn)>math.radians(1.1) or tilt>math.radians(1.1)
        or not np.isfinite([along,across,gap,turn,tilt]).all()):return original
    prior=getattr(job,'axis_lock',None)
    same=(prior is not None and np.linalg.norm(t.xyz-prior[1])<1.8 and
            abs(delta(t.angle,prior[2]))<.035 and axes(t)[:,2]@prior[3]>.999)
    limits=np.array([.32,.24])
    values=np.array([along,across],float)
    normalized=np.abs(values)/limits
    raw=getattr(job,'axis_geometric',None)
    if raw is None:raw=values
    raw=np.asarray(raw,float)
    if raw.shape!=(2,) or not np.isfinite(raw).all():return original
    names=('along','across')
    evidence=getattr(job,'axis_evidence',None)
    lock=None
    for i,name in enumerate(names):
        j=1-i
        keep=same and prior[0]==name
        # Hysteresis is confined to motion selection; the entrance uses
        # independently observed, unmodified errors and distinct windows.
        if normalized[i]>(1. if keep or normalized[j]>=2.0 else .88):continue
        if abs(raw[i])>limits[i]+.045:continue
        if normalized[j]<=(1. if keep else 1.08) or normalized[j]<1.40*normalized[i]:continue
        if abs(values[j])>8. or abs(values[j])<.18:continue
        if abs(raw[j])>limits[j] and raw[j]*values[j]<0:continue
        ev=getattr(evidence,('long','short')[i],None)
        if (ev is not None and ev.error_mm is not None and ev.confidence>=.75
                and abs(ev.error_mm)>limits[i]+max(.10,2.*(ev.sigma_mm or .05))):continue
        lock=name
        # Suppress sub-noise motion; if still near the tolerance boundary
        # allow a smaller, same-sign correction, never a second full step.
        band=.125 if i==0 else .08
        values[i]=0. if abs(values[i])<=band else .60*values[i]
        break
    job.axis_lock=None if lock is None else (lock,t.xyz.copy(),t.angle,axes(t)[:,2].copy())
    if lock is None:return original
    prev=getattr(job.arm,'last_tip_report',None)
    job.log("axis_priority",hold=lock,correct='across' if lock=='along' else 'along',
            geometric=raw,measured=[along,across],step_errors=values.copy(),gap=gap,
            previous_displacement=prev.get('axis_actual_mm') if isinstance(prev,dict) else None)
    return float(values[0]),float(values[1]),lock
