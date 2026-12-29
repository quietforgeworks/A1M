"""Six-direction acceptance. This never gates starting normal moves."""
import numpy as np
from .core import Model,Sequence,Line,vec,norm
from .calibrate import Profile,atomic,_sample,settled_trial,confirmed_miss
from .measurement import Measurement

def measure(points,delta,uncertainty=0.,hold=1):
    """Use displacement uncertainty (mm), including both ends and timing."""
    p=np.array(points,float); delta=vec(delta,3)
    if p.ndim!=2 or p.shape[1]!=3 or len(p)<2 or not np.isfinite(p).all():
        raise ValueError('need a finite 3D trajectory')
    if not np.isfinite(uncertainty) or uncertainty<0 or not 1<=hold<len(p):raise ValueError('measurement input')
    L=norm(delta)
    if not L>0:raise ValueError('zero length')
    u=delta/L; v=p-p[0]; along=v@u
    perpendicular=v-np.outer(along,u)
    nearest=v-np.outer(np.clip(along,0,L),u)
    peak=float(norm(perpendicular,axis=1).max())
    deviation=float(norm(nearest,axis=1).max())
    reverse=float(np.max(np.maximum.accumulate(along)-along))
    finish=float(np.max(norm(v[-hold:]-delta,axis=1)))
    err=(v[-1]-delta).tolist()
    # Half-step resolution check supplements 0.50 mm tolerance.
    end_lim=min(.5,.5*L)
    passed=(max(deviation,reverse,finish)+uncertainty<.5 and finish+uncertainty<=end_lim
            and along[-1]>0)
    return dict(passed=bool(passed),peak_cross_mm=peak,segment_error_mm=deviation,
                peak_by_axis_mm=np.max(abs(perpendicular),axis=0).tolist(),end_error_mm=finish,
                end_xyz_error_mm=err,progress_mm=float(along[-1]),reverse_mm=reverse,
                uncertainty_mm=uncertainty,endpoint_limit_mm=float(end_lim),samples=len(p))

def summarize(rows):
    return dict(count=len(rows),anchor_error_mm=max(r['anchor_error_mm'] for r in rows),anchor_path_mm=max(r['anchor_path_mm'] for r in rows),passed=sum(int(r['passed']) for r in rows),
        cross_mm=max(r['peak_cross_mm'] for r in rows),end_mm=max(r['end_error_mm'] for r in rows),
        segment_mm=max(r['segment_error_mm'] for r in rows),reverse_mm=max(r['reverse_mm'] for r in rows),
        axis_errors_mm=np.max(np.abs([r['end_xyz_error_mm'] for r in rows]),axis=0).tolist())

def qualify(initial,*,model=None,profile=None,repeat=10,lengths=(.5,5.),speed=8.,dt=.01,
            source='encoder',uncertainty=None,observe=None,centered=False):
    """Measure every tick with encoder FK or independent synchronous tip (mm)."""
    if source not in ('simulation','encoder','external'):raise ValueError('invalid source')
    if source=='external' and (uncertainty is None or not float(uncertainty)>0):
        raise ValueError('external acceptance requires displacement uncertainty in mm')
    if not isinstance(repeat,int) or repeat<1 or not lengths or not 0<dt<=.05 or not speed>0:
        raise ValueError('invalid measurement plan')
    if not all(np.isfinite(v) and v>0 for v in lengths):raise ValueError('invalid step')
    profile=profile or Profile();model=model or Model()
    fb=initial; q,dq=_sample(fb);cmd=vec(initial.get('command',q),7)
    if not centered and getattr(model,"native_follow",False) and profile.tune.response:
        from .response import release_preload
        updated=yield from release_preload(model,cmd,q,dq,profile.load,dt,
                    observe or (lambda *a,**kw:None),'verify',profile.tune.response)
        if updated is not None:
            fb=updated
            q,dq=_sample(fb)
            cmd=vec(fb['command'],7)
    rows=[];last_stamp=fb.get('stamp')
    sequence=Sequence(q,model,profile.tune,fixed=centered)
    auxiliary=[]
    last_external=None
    def position():
        nonlocal last_external
        if source!='external': return model.fk(q)[0]
        # Require measurements aligned to each feedback frame, not a cached camera result.
        ex=float(fb['external_stamp'])
        if (not np.isfinite(ex) or not np.isfinite(fb['stamp']) or
            (last_external is not None and ex<=last_external) or abs(ex-fb['stamp'])>dt):
            raise RuntimeError('unsynchronized external samples')
        last_external=ex
        return vec(fb['external_mm'],3)
    external_anchor=position().copy()
    last_position=external_anchor.copy()
    def prepare(delta,phase,reverse=None):
        nonlocal fb,q,dq,cmd,last_stamp,last_position
        path=Line(q,delta,min(speed,4.),model=model,tune=profile.tune,command=cmd,
                  fixed=True,reverse_of=reverse)
        ok=yield dict(event='preview',phase=phase,nodes=path.nodes.copy())
        if isinstance(ok,dict):
            fb=ok
            q,dq=_sample(fb)
            last_stamp=fb.get('stamp')
        elif ok is not True:raise RuntimeError('host declined '+phase)
        probe=Measurement(path)
        positions=[last_position.copy()]
        while True:
            state,ref,metrics=probe.step(q,dq,dt)
            if ref is None:raise RuntimeError(phase+' '+state)
            cmd=ref[0].copy()
            fb=yield dict(event='tick',phase=phase,reference=ref,load=profile.load,dt=dt,drive=path.drive_nm)
            q,dq=_sample(fb);model.check(q)
            stamp=fb.get('stamp')
            if stamp is not None and (not np.isfinite(stamp) or
                    (last_stamp is not None and not 0.<stamp-last_stamp<=max(.1,3*dt))):
                raise RuntimeError('stale or missing feedback')
            last_stamp=stamp
            positions.append(position())
            if state in ('sampled','done'):break
        last_position=positions[-1].copy()
        sequence.offset+=delta
        auxiliary.append(dict(phase=phase,**measure(positions,delta,float(uncertainty or 0.))))
        return path
    for iteration in range(repeat):
        for L in lengths:
            for axis in range(3):
                half=-np.eye(3)[axis]*(.5*L)
                entry=None
                if centered and axis<2 and L>=5.:
                    entry=yield from prepare(half,f'prepare {iteration+1} {"XYZ"[axis]}')
                for sign in (1,-1):
                    label='XYZ'[axis]+('+' if sign>0 else '-')
                    delta=np.eye(3)[axis]*sign*L
                    phase=f'test {iteration+1} {label} {L}mm'
                    plan=sequence.move(q,delta,min(speed,2.) if L<=.5 else speed,cmd)
                    offset=sequence.offset
                    if observe:observe('segment',phase,idx=len(rows),total=6*repeat*len(lengths),
                                       axis=label,length=L,delta=delta,goal=plan.p0+plan.delta)
                    ok=yield dict(event='preview',phase=phase,nodes=plan.nodes+plan.bias)
                    if isinstance(ok,dict):
                        fb=ok
                        q,dq=_sample(fb)
                        last_stamp=fb['stamp']
                    elif ok is not True:raise RuntimeError('host declined '+phase)
                    # The previous final observation may also be the next start.
                    points=[last_position.copy()];hold=0;goal=max(1,round(.12/dt))
                    frozen=None;settled=[];speeds=[]
                    probe=Measurement(plan)
                    while hold<goal:
                        if frozen is None:
                            state,ref,metrics=probe.step(q,dq,dt)
                            if ref is None:
                                frozen=settled_trial(plan,state,metrics,q,dq,cmd,dt)
                                if frozen is None:raise RuntimeError(phase+' '+state+str(metrics))
                                ref=frozen
                        else:ref=frozen
                        cmd=ref[0].copy()
                        fb=yield dict(event='tick',phase=phase,reference=ref,load=profile.load,dt=dt,
                                      drive=plan.drive_nm if frozen is None else None)
                        q,dq=_sample(fb);model.check(q)
                        stamp=fb.get('stamp')
                        if stamp is not None and (not np.isfinite(stamp) or
                            (last_stamp is not None and not 0<stamp-last_stamp<=max(.1,3*dt))):
                            raise RuntimeError('stale or missing feedback')
                        last_stamp=stamp
                        points.append(position())
                        if frozen is not None:
                            settled.append(model.fk(q)[0]);speeds.append(dq)
                            hold+=1
                        elif state in ('done','sampled'):hold+=1
                    if state=='sampled':sequence.active=None
                    if frozen is not None:
                        confirmed_miss(plan,metrics,settled,speeds)
                        # Leave the original datum and offset unchanged. The
                        # next segment starts from the actual stopped pose.
                        sequence.active=None
                    last_position=points[-1]
                    result=measure(points,delta,float(uncertainty or 0.),hold=goal)
                    absolute=measure([external_anchor+offset-delta,*points],delta,float(uncertainty or 0.),hold=goal)
                    result['anchor_error_mm']=absolute['end_error_mm']
                    result['anchor_path_mm']=absolute['segment_error_mm']
                    result['settled_miss']=frozen is not None
                    result['passed']=bool(frozen is None and result['passed'] and
                        max(absolute['end_error_mm'],absolute['segment_error_mm'])+float(uncertainty or 0.)<.5
                        and
                        absolute['end_error_mm']+float(uncertainty or 0.)<=result['endpoint_limit_mm']
                        and absolute['reverse_mm']+float(uncertainty or 0.)<.5)
                    rows.append(dict(direction=label,length_mm=L,iteration=iteration+1,**result))
                    if observe:observe('qualification',phase,rows=rows,total=6*repeat*len(lengths))
                if entry is not None:
                    yield from prepare(-half,f'return {iteration+1} {"XYZ"[axis]}',entry)
    by_dir={key:summarize([r for r in rows if r['direction']==key])
            for key in ('X+','X-','Y+','Y-','Z+','Z-')}
    complete=repeat>=10 and .5 in lengths and max(lengths)>=5.
    within=all(r['passed'] for r in rows)
    return dict(source=source,complete=complete,within=within,
                physical_pass=bool(source=='external' and complete and within),
                overview=summarize(rows),directions=by_dir,rows=rows,centered=bool(centered),
                auxiliary=auxiliary)

def run_test(host,path,profile=None,**options):
    profile=profile or Profile()
    task=qualify(host.read(),profile=profile,**options)
    try:
        event=next(task)
        while True:
            if event['event']=='preview':reply=bool(host.preview(event['nodes'],event['phase']))
            else:reply=host.tick(event['reference'],event['load'],event['dt'],event['phase'])
            try:event=task.send(reply)
            except StopIteration as end:
                result=end.value
                atomic(path,result)
                return result
    except BaseException as exc:
        host.abort(profile)
        atomic(path,dict(complete=False,physical_pass=False,within=False,error=str(exc)))
        raise
