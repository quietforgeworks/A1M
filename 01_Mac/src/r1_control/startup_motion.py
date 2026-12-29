"""Directional validation for the SDK's inward motion and explicit unfolding.

No alternate motor limits are introduced here. A passive folded arm can
start with neighbouring shells nested inside conservative convex envelopes.
The ordinary flying clearances are not a predicate on the stationary pose.
Reject a newly approaching contact. Require separation on the existing
link contacts, checking both native and observation coordinates.
"""
from functools import lru_cache
import math,time
import numpy as np
from transfer import OBS

def folded(q):
    q=np.asarray(q,float)
    return bool(q.shape==(7,) and np.isfinite(q).all() and
                -.060<=q[1]<.11 and -.035<=q[3]<.175 and abs(q[2])<.36)

# The original assembly contains explicitly nested shoulders and wrist
# geometry. These are *not* exclusions. All pairs are tested at every step.
_FOLD_PAIRS={(0,2),(1,5),(1,6),(1,7),(2,4),(2,5),(2,6),(2,7)}

@lru_cache(maxsize=6)
def triangle_model(i):
    import coal
    from model import meshset
    points=meshset()[1][i].astype(float)*1000.
    if not len(points) or len(points)%3 or not np.isfinite(points).all():
        raise ValueError('启动装配网格无效')
    tree=coal.BVHModelOBBRSS()
    if tree.beginModel(len(points)//3,len(points))!=0:raise ValueError('装配网格初始化失败')
    for a,b,c in points.reshape((-1,3,3)):tree.addTriangle(a,b,c)
    if tree.endModel()!=0:raise ValueError('装配网格没有闭合')
    return tree

def prime(q):
    # Cache before taking the writer lock. No device operations.
    if folded(q):
        for i in (1,2,4,5,7):triangle_model(i)
    elif q[3]<.32:
        for i in (1,2,4,5):triangle_model(i)

def _check(v,opening,*,fold,launch):
    import clearance as cl
    from wrist_envelope import enabled
    if not enabled():raise ValueError('腕部附件模型不可用')
    fixed,axes,pairs,(local,extent),outer=cl._fixed_shapes()
    n=len(fixed)
    env=[cl.ENV['desk'],cl.ENV['left']]
    boundaries,boxes=cl._bounds(env)
    poses,xyz=cl._poses(v,81.*opening+1.6)
    p=xyz[:,axes]+(poses[:,axes]@local[...,None])[...,0]
    b=(np.abs(poses[:,axes])@extent[...,None])[...,0]
    count=len(v)
    p=np.concatenate((p,np.broadcast_to(boundaries,(count,2,3))),axis=1)
    b=np.concatenate((b,np.broadcast_to(boxes,(count,2,3))),axis=1)
    if not np.isfinite(p).all() or not np.isfinite(b).all():raise ValueError('装配位置无效')
    shapes=fixed+env
    groups=[(i,j,tag,7.) for i,j,tag in pairs]+[(0,2,(0,2),4.)]
    for idx,first,limit in ((0,2,8.),(1,1,30.)):
        groups.extend((i,n+idx,('桌面' if idx==0 else '左侧',i),limit)
                      for i in range(first,12+outer) if i!=9)
    left,right,labels,limits=zip(*groups)
    lower=np.maximum(np.abs(p[:,left]-p[:,right])-b[:,left]-b[:,right],0.)
    close=np.einsum('nki,nki->nk',lower,lower)<=(np.asarray(limits)+1.e-6)**2
    transforms={}
    # Rigid point displacement from the previous transform is bounded by
    # the box-centre shift plus the rotation chord times the box radius.
    # Reuse a positive separation only over points entirely within that bound.
    travel=None
    if not launch and count>=32:
        centre_step=np.linalg.norm(np.diff(p[:,:n],axis=0),axis=2)
        chord=np.linalg.norm(np.diff(poses,axis=0),axis=(2,3))/np.sqrt(2.)
        step=centre_step+chord[:,axes]*np.linalg.norm(extent,axis=1)
        travel=np.zeros((count,len(shapes)))
        travel[1:,:n]=np.cumsum(step,axis=0)
    def transform(t,idx):
        if idx>=n:return cl.IDENT
        k=axes[idx]
        if (t,k) not in transforms:
            transforms[t,k]=cl.coal.Transform3s(poses[t,k],xyz[t,k])
        return transforms[t,k]
    for column in np.flatnonzero(close.any(axis=0)):
        a,c,key,limit=groups[column]
        times=np.flatnonzero(close[:,column])
        # A broad-phase placeholder (limit+1) is not a distance sample.
        # Evaluate the entire native recovery for signed monotonicity.
        if launch and key in _FOLD_PAIRS:times=np.arange(count)
        values=np.full(count,limit+1.)
        if travel is None or (fold and key in _FOLD_PAIRS and times[0]==0 and cl.dist(shapes[a],transform(0,a),shapes[c],transform(0,c))<=limit):
            for t in times:
                values[t]=cl.dist(shapes[a],transform(t,a),shapes[c],transform(t,c))
        else:
            lengths=travel[times,a]+travel[times,c]
            i=0
            while i<len(times):
                t=times[i]
                d=cl.dist(shapes[a],transform(t,a),shapes[c],transform(t,c))
                if not math.isfinite(d):raise ValueError('启动路径几何计算无效')
                values[t]=d
                if d<=limit:break
                i=max(i+1,int(np.searchsorted(lengths,lengths[i]+d-limit-.001)))
        if not np.isfinite(values).all():raise ValueError('启动路径几何计算无效')
        if np.min(values)>limit:continue
        def conflict(*, c=c, key=key):
            if c>=n:raise ValueError('启动路径靠近'+key[0]+'，保持静止')
            raise ValueError(f'启动路径无法确认部件 {key[0]}、{key[1]} 可分离，保持静止')
        # During SDK recovery, a close pair that is already disjoint
        # and strictly separating need not satisfy the free-flight margin.
        # J1 rotates both bodies together. Check the inward J2 and J4 sweep together.
        if (launch and key==(1,5) and v[0,3]<.175 and values[0]>0.
            and values[-1]>limit and np.all(np.diff(values)>0.)
            and np.all(np.diff(v[:,3])>0.) and np.ptp(v[:,[2,4]],axis=0).max()<1e-10):
            continue
        if key==(1,5) and v[0,3]<.32 and values[0]<=limit:
            # The enclosing hulls can overlap across the folded shoulder.
            # Certify the actual mesh along the full inward segment.
            d=np.array([cl.dist(triangle_model(a),transform(i,a),triangle_model(c),transform(i,c))
                        for i in range(count)])
            if (np.isfinite(d).all() and (d.min()>limit or
                (d.min()>=.8 and d.min()>=d[0]-.002 and d[-1]>=d[0]-.002
                 and (launch or d[-1]>limit)))):continue
            # The as-stowed meshes may already touch. Permit only escape:
            # no new overlap, signed separation increases on the whole SDK
            # prefix and both the physical and calibrated endpoints clear.
            if (launch and v[0,3]<.175 and v[0,1]<.11 and values[0]<=0.
                and values[0]>=-5.5 and values[-1]>0. and d[-1]>0.
                and np.min(np.diff(values))>=-.0001
                and np.min(np.diff(v[:,[1,3]],axis=0))>=-1e-9):continue
        if not launch and fold and key==(2,4) and v[0,1]>2.65 and values[0]<=limit:
            # Check the real cutout until the convex envelope is clear.
            first=cl.dist(triangle_model(a),transform(0,a),triangle_model(c),transform(0,c))
            threshold=max(.8,first-.002)
            if not math.isfinite(first) or first<threshold:conflict()
            ids=times[values[times]<threshold]
            travel_sum=travel[ids,a]+travel[ids,c] if travel is not None else None
            i=0
            while i<len(ids):
                t=ids[i]
                d=cl.dist(triangle_model(a),transform(t,a),triangle_model(c),transform(t,c))
                if not math.isfinite(d) or d<threshold:conflict()
                if travel_sum is None:i+=1
                else:i=max(i+1,int(np.searchsorted(travel_sum,travel_sum[i]+d-threshold-.001)))
            if values[-1]>limit and np.min(np.diff(np.minimum(values,limit)))>=-.002:continue
        if launch and key==(2,4) and values[0]<=limit and v[0,3]<.32:
            # The convex elbow covers a recess. A stationary elbow need not
            # separate when only other axes recover. Check real surfaces.
            d=np.array([cl.dist(triangle_model(a),transform(i,a),triangle_model(c),transform(i,c))
                        for i in range(count)])
            # At the passive mechanical stop the elbow meshes can touch.
            # Require a strictly opening signed hull and verified surface
            # separation in the first part of the native trajectory.
            if (fold and v[0,1]>2.65 and np.isfinite(d).all() and d[0]==0.
                and np.all(np.diff(v[:,3])>0.) and np.ptp(v[:,2])<1e-10
                and np.min(np.diff(values))>0 and np.min(np.diff(d))>=-1.e-6
                and d[max(1,count//5)]>.8 and d[-1]>limit):continue
            if (np.isfinite(d).all() and d.min()>0. and np.min(np.diff(d))>0.
                and d[-1]>limit and np.all(np.diff(v[:,3])>0.)):continue
            if np.isfinite(d).all() and d.min()>=.8 and d.min()>=d[0]-.002 and np.min(np.diff(d))>=-.002:
                continue
        if not fold or key not in _FOLD_PAIRS:conflict()
        # A pre-existing close pair may separate, never close farther or
        # re-enter this zone later. A normal new intrusion always fails.
        if values[0]>limit or np.min(np.diff(np.minimum(values,limit)))<-.002:
            conflict()
        if values[-1]<=values[0]+.001:conflict()
        if not launch and values[-1]<=limit:conflict()
        if np.min(values)<=0.:
            if key in ((2,4),(2,5),(2,7)):
                # The Link2 convex hull fills the elbow cutout. Validate
                # actual surfaces at both extremes and midpoint as well.
                d=[cl.dist(triangle_model(a),transform(i,a),triangle_model(c),transform(i,c))
                   for i in (0,count//2,count-1)]
                if not np.isfinite(d).all() or min(d)<.8 or np.min(np.diff(d))<-.002:conflict()
            elif key in ((1,5),(1,7),(0,2)):
                # Only the native inward recovery can unwind an existing
                # resting intersection. Disallow deep, new or retained overlap.
                if (not launch or values[0]<-5.5 or values[-1]<=0.
                    or np.min(np.diff(values))<-.0001 or v[-1,3]<v[0,3]):conflict()
            else:conflict()

def upper_fold(q):
    return bool(2.65<q[1]<3.15 and abs(q[2]-math.pi)<.45 and 0.<q[3]<.30)

def validate(path,opening,*,launch):
    x=np.asarray(path,float)
    if (x.ndim!=2 or x.shape[1]!=7 or len(x)<2 or not np.isfinite(x).all()
        or not 0.<=opening<=1. or np.max(abs(np.diff(x,axis=0)))>math.radians(.30)):
        raise ValueError('需要连续的实测起姿与回限路径')
    fold=folded(x[0]) and bool(np.all(x[-1,[1,3]]>=x[0,[1,3]]) and
                              np.min(np.diff(x[:,[1,3]],axis=0))>=-1.e-9)
    # The opposite shoulder fold has J2 and J3 near pi. Permit the
    # same monitored escape only for a native inward elbow recovery.
    if (launch and math.pi-.11<x[0,1]<=math.pi+.06 and abs(x[0,2]-math.pi)<.36
        and x[0,3]<.02 and np.all(np.diff(x[:,3])>=0.)
        and x[-1,3]>x[0,3] and np.all(np.diff(x[:,1])<=1.e-10) and np.ptp(x[:,2])<1.e-10):
        fold=True
    if (not launch and upper_fold(x[0]) and x[-1,3]>.3
        and np.all(np.diff(x[x[:,3]<.30,3])>=-1e-9)):
        fold=True
    for bias in (0.,OBS):_check(x+bias,opening,fold=fold,launch=launch)

def check_native(plan):
    if not plan.axes:return
    span=float(np.max(abs(plan.goal-plan.initial)))
    if not 0.<span<=.221:raise ValueError('请核查当前关节反馈')
    count=max(8,math.ceil(span/math.radians(.15))+1)
    validate(np.linspace(plan.initial,plan.goal,count),plan.aperture,launch=True)


def unfold_path(actual,command,opening,cap):
    """One low-speed free-space move, only for an explicitly requested unfold."""
    from .rev123_path import RobotunePath
    from .rev123 import geometry_core
    from .usbc.cartesian import tool_frame
    from .usbc.geometry_usb import profile
    start=np.asarray(command,float)
    measured=np.asarray(actual,float)
    if (not folded(start) or not folded(measured)
        or np.max(abs(measured-start))>=math.radians(.75)):
        raise ValueError('已保持原位，当前姿态不属于收拢启动范围')
    engine=geometry_core()
    params=engine.params()
    lo=np.maximum(params['lo'],params['lo']-OBS)+math.radians(3.5)
    hi=np.minimum(params['hi'],params['hi']-OBS)-math.radians(3.5)
    cap=min(.16,float(cap),float(np.min(params['joint_vel']))*.25)
    if not np.isfinite(cap) or not cap>.005:raise ValueError('启动速度反馈无效')
    tool=tool_frame(profile())
    end=np.clip(start,lo,hi)
    end[1]=max(end[1],math.radians(6.))
    end[3]=max(end[3],math.radians(14.))
    if np.max(abs(end-start))>math.radians(15.):raise ValueError('收拢角度超出单段展开范围')
    nodes=engine.joint(start,end,cap,.65)
    route=RobotunePath(nodes,measured,cap,'MoveJ',protect=True,minimum=.65,departure_opening=opening)
    # Motor feedback may not be exactly at the last reference. Check the
    # measured start separately before committing the original command.
    if np.max(abs(start-measured))>1.e-5:
        validate(np.linspace(measured,end,max(2,math.ceil(np.max(abs(measured-end))/math.radians(.18))+1)),
                 opening,launch=False)
    for offset in (np.zeros(7),OBS):
        tip=engine.batch_fk(route.samples[:,0],offset,tool)[:,:3]*1000.+[0.,0.,26.]
        if (not np.isfinite(tip).all() or np.min(tip[:,2])<tip[0,2]-.20
            or tip[-1,2]<108. or np.min(np.diff(tip[:,2]))<-.01
            or np.max(np.linalg.norm(tip[:,:2]-tip[0,:2],axis=1))>54.):
            raise ValueError('展开方向未能保持上升净空，保留当前姿态')
    return route

def unfold(operator,cancelled,notice):
    """Arm must already have completed the native, continuously guarded enable."""
    from .cartesian_pacing import hold_measured
    arm=operator.arm
    def read():
        if cancelled():raise RuntimeError('现场已取消')
        s,_=operator.feedback(grip=True)
        g=s['gripper']
        if (s['mode']!='cartesian' or s.get('fault') or s.get('stop_unconfirmed')
            or s.get('stale_channels') or s.get('stream_blocked') or s.get('startup_recovery')
            or s.get('startup_aborted') or g['active'] or g.get('fault') or g['mode']
            or any(j['mode']!=1 or j['error_code'] for j in s['joints'])):
            raise RuntimeError('展开前设备状态变化，保持当前位置')
        return s,np.array([j['q_rad'] for j in s['joints']])
    s,q=read()
    with arm._lock:
        if not arm._rt.allow_departure or arm._rt.start_plan is None or arm._cartesian_trajectory is not None:
            raise RuntimeError('本次使能没有可执行的收拢转场')
        cmd=arm._q_cmd.copy()
    if any(abs(j['dq_rad_s'])>.04 for j in s['joints']):raise RuntimeError('原位回限尚未停稳')
    opening=s['gripper']['opening']
    route=unfold_path(q,cmd,opening,s['stream_cap'])
    if cancelled():raise RuntimeError('现场已取消')
    s,_=read()
    if abs(s['gripper']['opening']-opening)>.01:raise RuntimeError('夹爪状态变化，未展开')
    if not arm.start_cartesian_trajectory(route):raise RuntimeError('起始角度已变化，未展开')
    try:
        notice('startup','展开至工作位','保持空爪，沿已核对的方向离开收拢位',.62)
        end=time.monotonic()+route.duration+5.
        last=None;quiet=0
        while time.monotonic()<end:
            s,q=read()
            if (np.any(q<np.minimum(cmd,route.goal)-math.radians(.75)) or
                np.any(q>np.maximum(cmd,route.goal)+math.radians(.75))):
                raise RuntimeError('实测角度偏离展开路径，已停止继续展开')
            ts=tuple(j['stamp_ns'] for j in s['joints'])
            if (route.done and not s.get('motion_active') and
                all(abs(j['dq_rad_s'])<=.04 for j in s['joints'])
                and np.max(abs(q-route.goal))<math.radians(.75)):
                if last is None or all(a>b for a,b in zip(ts,last)):
                    last=ts;quiet+=1
                if quiet>=3:
                    operator.park=q.copy()
                    operator.trail.clear()
                    operator.startup_receipt['unfold']=dict(duration=route.duration,
                        goal_deg=np.degrees(route.goal).tolist(),measured_deg=np.degrees(q).tolist())
                    return
            else:quiet=0
            time.sleep(.010)
        raise RuntimeError('未取得展开终点回执，保持当前位置')
    except BaseException:
        arm.cancel_cartesian_trajectory()
        if not arm._stop_unconfirmed and arm.mode.value=='cartesian':hold_measured(arm)
        raise
