"""Select a checked observation lift without changing the controller limits."""
from __future__ import annotations
import numpy as np
from transfer import OBS
from ..rev123 import geometry_core


def wrist_cost(q):
    """Soft cost of combinations with persistent measured tracking error.

    Do not turn a few observed postures into a new joint limit. A large
    J7 alone did not reliably predict high effort. Both axes must overlap
    the logged region for an appreciable cost.
    """
    rows=np.atleast_2d(q)
    j6,j7=np.degrees(rows[:,5:7]).T
    combined=np.abs(j6)+np.abs(j7)
    level=np.where(j6<0.,115.,123.)
    active=(j6<0.)|(j7<0.)
    proximity=np.clip((combined-level+6.)/6.,0.,1.)
    strong=np.clip((abs(j7)-71.)/8.,0.,1.)*np.clip((abs(j6)-25.)/6.,0.,1.)
    return float(np.max(active*proximity*strong))


def recovery_options(job,p,r,options):
    """Rank the supplied pure lifts with the actual MoveL preflight.

    The normal Cartesian writer checks the fresh start and the submitted
    trajectory again. Nothing is submitted or modified in this selector.
    """
    from .cartesian import plan,Unreachable
    options=list(options)
    if len(options)<2:return options
    arm=job.arm
    host=getattr(getattr(arm,'io',None),'arm',None)
    # Pure analysis fixtures and older controllers have no reference snapshot.
    if host is None or any(free for _,_,_,free in options):return options
    p=np.asarray(p,float)
    if any(np.linalg.norm(point[:2]-p[:2])>.1 or point[2]<=p[2]
           or np.linalg.norm(rot-r)>.001 for _,point,rot,_ in options):return options
    state=arm.read()
    q=np.degrees([j['q_rad'] for j in state['joints']])
    with host._lock:
        command=np.degrees(host._q_cmd.copy())
    velocity=min(state['stream_cap'],.28*arm.feed*.85)
    pars=geometry_core().params()
    lower=pars['lo']+np.maximum(-OBS,0.)
    upper=pars['hi']-np.maximum(OBS,0.)
    scored=[];seen=set()
    for i,item in enumerate(options):
        arm.poll()
        _,point,rotation,_=item
        rise=float(point[2]-p[2])
        if round(rise,2) in seen:continue
        seen.add(round(rise,2))
        try:
            route=plan(q,command,point,rotation,job.cfg,velocity)
        except Unreachable:
            continue
        if route is None:continue
        path=route.samples[:,0]
        room=float(np.degrees(min(np.min(path[:,6]-lower[6]),np.min(upper[6]-path[:,6]))))
        burden=wrist_cost(path)
        # Prefer the original high viewpoint if it doesn't create a long
        # near-limit crawl. A shorter observed lift is better than retaining
        # a 25-second command that cannot reach its next useful viewpoint.
        if i==0 and route.duration<=2.4 and room>3.25 and burden<.4:
            return options
        cost=(route.duration+1.8*max(0.,3.3-room)+1.7*burden+
              .15*max(0.,15.-rise)-.018*min(30.,rise)-(.50 if i==0 else 0.))
        scored.append((cost,i,item,rise,route.duration,room,burden))
    if not scored:
        raise Unreachable('当前位置无法安全抬升复测，请调整充电器位置')
    scored.sort(key=lambda v:(v[0],v[1]))
    best=scored[0]
    job.log('recovery_view',rise_mm=best[3],planned_s=best[4],j7_room_deg=best[5],
            wrist_cost=best[6],candidates=[dict(rise_mm=v[3],planned_s=v[4],
            j7_room_deg=v[5],wrist_cost=v[6]) for v in scored])
    return [v[2] for v in scored]

