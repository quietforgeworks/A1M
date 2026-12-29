"""Cooperative, single-writer calibration. The host owns motor timing and IO."""
from dataclasses import asdict,dataclass,field,replace
import json,os,tempfile
from pathlib import Path
import numpy as np
from .core import Line,Model,Tune,vec,norm,smooth,unit
from .identify import NOMINAL,fit_gravity,fit_follow,gravity_terms
from .measurement import Measurement

@dataclass
class Profile:
    load: list=field(default_factory=lambda:NOMINAL.copy())
    tune: Tune=field(default_factory=Tune)
    def __post_init__(self):
        self.load=vec(self.load,4).tolist()
        if isinstance(self.tune,dict): self.tune=Tune(**self.tune)
    def delta_tau(self,q,base=NOMINAL):
        return gravity_terms(q)[1]@(vec(self.load,4)-vec(base,4))

def atomic(path,doc):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    data=json.dumps(doc,ensure_ascii=False,indent=2,allow_nan=False)
    with tempfile.NamedTemporaryFile('w',dir=path.parent,encoding='utf8',delete=False) as f:
        f.write(data); f.flush();os.fsync(f.fileno())
    os.replace(f.name,path)

def read_profile(path):
    return Profile(**json.loads(Path(path).read_text(encoding='utf8'))['profile'])

def excitation(q,model,amplitude_deg=8.,poses=16):
    """Balanced, smooth joint sweeps with stationary endpoints, relative to measured q."""
    if not 0<amplitude_deg<=30 or not 4<=poses<=100:
        raise ValueError('check sweep amplitude or pose count')
    q=vec(q,7);model.check(q)
    span=np.minimum(np.radians(amplitude_deg),.85*np.minimum(model.hi-q,q-model.lo))
    # Orthogonal signed patterns excite all 7 axes; both directions are visited.
    H=np.array([[1.]])
    for _ in range(3): H=np.block([[H,H],[H,-H]])
    pattern=H[:,1:]
    rng=np.random.default_rng(488)
    pts=[]
    for i in range(0,poses,2):
        v=span*pattern[(i//2)%8]*rng.uniform(.65,1.,7)
        pts.extend([q+v,q-v])
    return np.vstack([q,*pts[:poses],q])

def segment(a,b,speed,dt):
    """Quintic reference, zero v/a at both ends."""
    dist=max(abs(b-a))
    n=max(2,int(np.ceil(max(1.875*dist/speed,np.sqrt(6*dist/1.15),.2)/dt)))
    for i in range(1,n+1):
        u=i/n; T=n*dt
        yield np.stack([a+(b-a)*smooth(u),(b-a)*30*u*u*(1-u)**2/T,
                        (b-a)*60*u*(1-u)*(1-2*u)/T**2])

def validation_moves(model,size=5.,speed=9.):
    n=model.normal
    x=unit(model.horizontal([1,0,0] if abs(n[0])<.9 else [0,1,0]))
    y=np.cross(n,x)
    return [(d*size*sign,speed*scale) for d,scale in [(x,.65),(y,1.),(n,.65)]
            for sign in (1,-1)]

def _sample(fb):
    if fb.get('stop') or fb.get('contact') or fb.get('fault'):
        raise RuntimeError('host stopped, fault or contact')
    return vec(fb['q'],7),vec(fb['dq'],7)

def settled_trial(line,state,metrics,q,dq,command,dt):
    """Only a *measurement* may end outside its precision target.

    A completed timing curve and a stationary, correctly directed measured
    displacement are required. No extra increment is issued after timeout.
    None leaves the original cancellation, fault or lack of travel in force.
    """
    if (state!='timeout' or metrics.get('fraction',0.)<1.-1.e-9
            or line.length<=0. or not np.isfinite([q,dq,command]).all()
            or np.max(abs(dq))>=.025 or line.last is None
            or np.max(abs(line.last[0]-command))>1.e-8
            or np.max(abs(line.last[1]))>line.tune.amax*dt+1.e-9):
        return None
    values=np.array([metrics.get(k,np.nan) for k in
                     ('progress_mm','remaining_mm','angle_deg','peak_mm','reverse_mm')])
    if (not np.isfinite(values).all() or values[0]<=0.
            or values[1]>max(.5,.5*line.length) or values[2]>1.0):
        return None
    # Freeze the last acknowledged reference. Never send the unconsumed
    # line.cmd, which can be one control cycle ahead of physical feedback.
    return np.stack((command,np.zeros(7),np.zeros(7)))

def confirmed_miss(line,metrics,positions,velocities):
    """Final hold samples must be stationary and independent of the command."""
    p=np.asarray(positions,float)
    if (len(p)<4 or not np.isfinite(p).all() or not np.isfinite(velocities).all()
            or np.max(np.abs(velocities))>=.025 or norm(np.ptp(p,axis=0))>.12):
        raise RuntimeError('对照段未停稳，保持当前姿态')
    x=p-line.p0
    travel=x@line.d
    cross=norm(x-np.outer(travel,line.d),axis=1)
    remaining=norm(x-line.delta,axis=1)
    if min(travel)<=0. or max(remaining)>max(.5,.5*line.length):
        raise RuntimeError('对照段缺少相符的实测行程，保持当前姿态')
    return dict(metrics,settled_miss=True,remaining_mm=float(max(metrics['remaining_mm'],max(remaining))),
                peak_mm=float(max(metrics['peak_mm'],max(cross))),
                reverse_mm=float(max(metrics['reverse_mm'],line.best_s-min(travel))))

def one_click(initial,*,model=None,current=None,dt=.01,amplitude_deg=8.,poses=16,
              distance=5.,speed=9.,torque=True,observe=None,drive_gains=None,fit_worker=None):
    """Generator. Yield a single event, receive feedback via .send(). No wall-clock sleeps.
    A preview must be checked by the host before its reference stream is consumed.
    """
    model=model or Model(); old=current or Profile()
    native=bool(getattr(model,'native_follow',False))
    if native and old.tune.response:
        # The control experiment must not transfer an old force model to
        # another candidate payload, session, tool or geometric branch.
        old=replace(old,tune=replace(old.tune,response=None))
    notify=observe or (lambda *a,**kw:None)
    if not (0<dt<=.05 and 0<distance and 0<speed and np.isfinite([distance,speed]).all()):
        raise ValueError('check dt, distance and speed')
    q0,dq0=_sample(initial)
    cmd0=vec(initial.get('command',q0),7)
    model.check(cmd0)
    poseset=excitation(cmd0,model,amplitude_deg,poses)
    moves=validation_moves(model,distance,speed)
    fb=initial; last_stamp=initial.get('stamp')
    command=cmd0.copy()
    active=np.array(old.load)
    observed=[]
    def tick(ref,phase,drive=None):
        nonlocal fb,command,last_stamp
        model.check(ref[0])
        fb=yield dict(event='tick',phase=phase,reference=ref.copy(),load=active.copy(),dt=dt,drive=drive)
        q,dq=_sample(fb)
        model.check(q)
        stamp=fb.get('stamp')
        if (fit_worker is None and native and drive_gains is not None and phase in ('sweep','settle','measure')
                and stamp is not None and fb.get('tau') is not None):
            observed.append((float(stamp),i//4,phase!='sweep',q.copy(),vec(fb['tau'],7),
                             ref[0].copy(),ref[1].copy()))
        if stamp is not None:
            if not np.isfinite(stamp) or (last_stamp is not None and not 0<stamp-last_stamp<=max(.1,3*dt)):
                raise RuntimeError('stale feedback or interrupted clock')
            last_stamp=stamp
        command=ref[0].copy()
        return q,dq
    def preview(nodes,phase):
        nonlocal fb,last_stamp
        ok=yield dict(event='preview',phase=phase,nodes=nodes.copy())
        # The host can take longer than a tick to validate a full sweep.
        # Refresh only with a measured, stationary acknowledgement.
        if isinstance(ok,dict):
            _sample(ok)
            fb=ok
            last_stamp=ok['stamp']
            return
        if ok is not True: raise RuntimeError('host declined trajectory')
    def hold(target,phase,duration):
        ref=np.zeros((3,7));ref[0]=target
        for _ in range(max(1,round(duration/dt))): yield from tick(ref,phase)
    def go_home(phase,target=None):
        target=cmd0 if target is None else target
        yield from preview(np.array([command,target]),phase)
        for ref in segment(command,target,.16,dt): yield from tick(ref,phase)
        yield from hold(target,phase,.45)
    def blend(load,phase):
        nonlocal active
        first=active.copy()
        count=max(2,round(.75/dt))
        for k in range(1,count+1):
            active=first+smooth(k/count)*(np.array(load)-first)
            yield from hold(cmd0,phase,dt)
        yield from hold(cmd0,phase,.4)
    applied=set()
    def evaluate(profile,phase,plan):
        nonlocal fb,command,last_stamp
        results=[]
        forward=None
        # Reuse an already checked sweep pose for the independent comparisons.
        # No free-space rotation or swing is part of the local/near-face probe.
        stand=cmd0+.70*(poseset[3]-cmd0) if native and phase in ('check_old','check_new') else cmd0
        for idx,(delta,v) in enumerate(plan):
            # Return to the same joint reference between paired directions.
            if idx%2==0:yield from go_home(phase,stand)
            if idx==0 and native and profile.tune.response is not None:
                actual,velocity=_sample(fb)
                update=yield from response.release_preload(model,command,actual,velocity,
                                                            active,dt,notify,phase,profile.tune.response)
                if update is not None:
                    fb=update
                    last_stamp=fb['stamp']
                    stand=command=vec(fb['command'],7).copy()
            q,dq=_sample(fb)
            line=Line(q,delta,v,command=command,model=model,tune=profile.tune,
                      reverse_of=forward if native and idx%2 else None)
            if not idx%2:forward=line
            notify('move',phase,idx=idx,total=len(plan),delta=delta,
                   start=line.p0,goal=line.p0+line.delta)
            yield from preview(line.nodes+line.bias,phase)
            q,dq=_sample(fb)
            probe=Measurement(line)
            while True:
                state,ref,metrics=probe.step(q,dq,dt)
                if ref is None:
                    frozen=settled_trial(line,state,metrics,q,dq,command,dt)
                    if frozen is None:
                        raise RuntimeError(phase+' '+state+': '+str(metrics))
                    positions=[];velocities=[]
                    for _ in range(max(4,round(.12/dt))):
                        q,dq=yield from tick(frozen,phase)
                        positions.append(model.fk(q)[0]);velocities.append(dq)
                    metrics=confirmed_miss(line,metrics,positions,velocities)
                    break
                q,dq=yield from tick(ref,phase,line.drive_nm)
                if phase=='response' and fb.get('drive_nm') is not None:
                    applied.update((np.flatnonzero(abs(fb['drive_nm'])>1.e-6)+1).tolist())
                if state in ('done','sampled'):break
            results.append(metrics)
            notify('move_result',phase,idx=idx+1,total=len(plan),metrics=metrics)
        yield from go_home(phase)
        return results
    stationary=[]; records=[];motor_samples=[];response_rows=[];rests=[]
    from . import response
    # Always approach each gravity pose from both directions. Settle torque
    # contains stiction with a direction-dependent sign even when dq is tiny.
    sweep=[cmd0]
    marks=[]
    room=np.minimum(model.hi-cmd0,cmd0-model.lo)
    wiggle=np.minimum(np.minimum(.035,.25*np.radians(amplitude_deg)),room*.20)
    for i,b in enumerate(poseset[1:]):
        target=cmd0+.70*(b-cmd0)
        offset=wiggle*np.where((np.arange(7)+i)%2==0,1.,-1.)
        if torque:
            sweep.extend([target-offset,target,target+offset,target])
            marks.extend([0,1,0,2])
        else:
            sweep.append(b)
            marks.append(0)
    yield from preview(np.array(sweep),'sweep')
    if 'sweep_nodes' in fb:
        verified=np.asarray(fb["sweep_nodes"],float)
        scale=vec(fb["sweep_scale"],7)
        if (np.any(scale<0.) or np.any(scale>1.) or verified.shape!=np.shape(sweep)
                or not np.allclose(verified,cmd0+(np.asarray(sweep)-cmd0)*scale,rtol=0.,atol=1.e-10)):
            raise ValueError('标定摆动变化与预览不一致')
        sweep=verified
        poseset=cmd0+(poseset-cmd0)*scale
        if np.min(scale)<.99999:notify('sweep_range','sweep',scale=scale.tolist())
    paired=[]; half_diff=[]
    for i,(a,b,mark) in enumerate(zip(sweep,sweep[1:],marks)):
        notify('pose','sweep',idx=i,total=len(marks),pose=i//4+1 if torque else i+1,
               poses=poses+1,target=b,sign=mark)
        rate=.16 if mark else (.18 if (i//4 if torque else i)%4<2 else .32)
        for ref in segment(a,b,rate,dt):
            q,dq=yield from tick(ref,'sweep')
            if fit_worker is not None:continue
            records.append([ref[0].copy(),q.copy(),dq.copy(),ref[1].copy()])
            if native and torque and fb.get('tau') is not None and fb.get('stamp') is not None:
                motor_samples.append((i//4,i,float(fb['stamp']),q.copy(),dq.copy(),
                                      vec(fb['tau'],7),ref[1].copy()))
                response_rows.append((*motor_samples[-1][:6],ref[0].copy()))
        if not mark: continue
        yield from hold(b,'settle',.35)
        frames=[]
        for _ in range(max(4,round(.26/dt))):
            last=(fb.get('stamp'),np.array(fb['dq'])) if fb.get('stamp') is not None else None
            yield from hold(b,'measure',dt)
            if fb.get('tau') is not None and max(abs(np.asarray(fb['dq'])))<.025:
                frames.append(np.r_[vec(fb['q'],7),vec(fb['tau'],7)])
                if fit_worker is None and native and last is not None:
                    r=response.record_hold(fb,last,i//4)
                    if r is not None:rests.append(r)
        if mark==1: paired=[]
        if len(frames)>=4: paired.append(np.median(frames,axis=0))
        if mark==2 and len(paired)==2:
            med=np.mean(paired,axis=0)
            stationary.append((med[:7],med[7:]))
            half_diff.append(np.abs(paired[0][7:]-paired[1][7:])*.5)
        notify('samples','measure',valid=len(frames),pairs=len(stationary),idx=i+1,total=len(marks))
    if fit_worker is not None:
        notify('fit_begin','fit',poses=len(stationary))
        result=fit_worker(old,drive_gains,stationary,half_diff,native,torque)
        load,fit,tune,axes,model_drive,drive_info=result
        notify('fit_completed','fit',worker=True,poses=len(stationary))
    else:
        load,fit,tune,axes,model_drive,drive_info=fit_collected(
            stationary,half_diff,records,old,native,motor_samples,response_rows,rests,observed,drive_gains)
    proposed=Profile(load,tune)
    notify('fit','fit',fit=fit,profile=proposed,axes=axes,stationary=stationary)
    baseline=yield from evaluate(old,'baseline',moves)
    trials={'baseline':baseline}
    candidates=[]
    if fit['accepted']: candidates.append(('gravity',Profile(load,old.tune)))
    if not native or tune.translation_scale<old.tune.translation_scale or (
            native and tune.friction_curve!=old.tune.friction_curve):
        candidates.append(('follow',proposed))
    if native and model_drive is not None:
        # Keep the existing geometric reference and motor gains. Measure the
        # effect of the inverse drag model separately from the pace-only trial.
        tune_drive=replace(old.tune,response=model_drive)
        candidates.append(('response',Profile(load,tune_drive)))
    if not native:
        # Only tune the geometric outer loop. Never write motor gains here.
        fast=replace(tune,contour=.90,integral=5.5)
        candidates.append(('contour',Profile(load,fast)))
        if fit['accepted']: candidates.append(('gravity_contour',Profile(load,replace(old.tune,contour=.90,integral=5.5))))
    if not np.allclose(proposed.load,old.load): yield from blend(proposed.load,'blend')
    def score(rows):
        vals=[r['peak_mm']+.6*r['remaining_mm']+.25*r['reverse_mm']+.5*r['angle_deg'] for r in rows]
        return float(np.mean(vals)+.25*max(vals))
    def worst(rows):return max(r['peak_mm'] for r in rows)
    def complete(rows):
        if native and any(r['progress_mm']<=0. or r['angle_deg']>old.tune.angle_deg or
                          max(r['remaining_mm'],r['reverse_mm'],r['peak_mm'])>=.5 for r in rows):
            return False
        return all(not r.get('settled_miss') for r in rows)
    def improves(candidate,reference):
        if not native:return worst(candidate)<=worst(reference)+.02
        return all(max(v[key] for v in candidate)<=max(v[key] for v in reference)+1.e-8
                   for key in ('peak_mm','remaining_mm','reverse_mm'))
    before=score(baseline)
    notify('score','baseline',score=before,profile=old)
    scores={'baseline':before}; best=before
    best_name='baseline'; trial=baseline; selected=old
    for name,candidate in candidates:
        rows=yield from evaluate(candidate,name,moves)
        trials[name]=rows
        val=score(rows); scores[name]=val
        notify('score',name,score=val,profile=candidate)
        if name=='response':notify('drive_trial',name,drives=response.drive_display(drive_info,applied))
        if complete(rows) and val<best and improves(rows,baseline):
            selected=candidate; best=val; trial=rows; best_name=name
    # An independent pair of diagonal and normal traversals at a different speed.
    n=model.normal; x=moves[0][0]/distance; y=moves[2][0]/distance
    checks=[(v*distance*.8*sign,speed*.82) for v in [unit(x+y),n] for sign in [1,-1]]
    if not np.allclose(active,old.load):yield from blend(old.load,'restore')
    verify_old=[];verify_new=[]
    better=False
    if native and best_name=='baseline' and 'response' in trials:
        # A first improvement short of the user's acceptance limit still
        # deserves a held-out comparison. Do not activate it on score alone.
        rows=trials['response']
        if scores['response']<.95*before and improves(rows,baseline):
            selected=dict(candidates)['response'];trial=rows;best_name='response'
            best=scores['response']
    if best_name!='baseline':
        verify_old=yield from evaluate(old,'check_old',checks)
        notify('score','check_old',score=score(verify_old),profile=old)
        if not np.allclose(active,selected.load):yield from blend(selected.load,'blend')
        verify_new=yield from evaluate(selected,'check_new',checks)
        notify('score','check_new',score=score(verify_new),profile=selected)
        better=(complete(trial) and complete(verify_new) and score(verify_new)<score(verify_old)
                and improves(verify_new,verify_old))
    if not better and not np.allclose(active,old.load): yield from blend(old.load,'restore')
    final=selected if better else old
    if native:fit['drives']=response.drive_display(drive_info,applied,better and best_name=='response')
    return dict(accepted=bool(better),profile=asdict(final),candidate=asdict(selected),
                proposed=asdict(proposed),scores=scores,selected=best_name,
                verify_before=score(verify_old) if verify_old else None,
                verify_after=score(verify_new) if verify_new else None,
                verify_old=verify_old,verify_new=verify_new,
                gravity=fit,identified_joints=axes,baseline_score=before,trial_score=best,
                baseline=baseline,trial=trial,comparisons=trials,
                settled_misses=sum(bool(r.get('settled_miss')) for rows in
                                   [*trials.values(),verify_old,verify_new] for r in rows),
                stationary=[np.r_[a,b].tolist() for a,b in stationary],
                center_rad=q0.tolist(),tip_mm=model.tip.tolist(),normal=model.normal.tolist(),
                sample_period_s=dt,amplitude_deg=amplitude_deg,validation_mm=distance)

def run(host,path,**options):
    """Host is already in closed-loop hold. No connect, enable or homing here."""
    path=Path(path)
    old=options.pop('current',None) or (read_profile(path) if path.exists() else Profile())
    machine=one_click(host.read(),current=old,**options)
    try:
        event=next(machine)
        while True:
            if event['event']=='preview':
                reply=bool(host.preview(event['nodes'],event['phase']))
            else:
                reply=host.tick(event['reference'],event['load'],event['dt'],event['phase'])
            try: event=machine.send(reply)
            except StopIteration as done:
                result=done.value
                break
        atomic(path.with_suffix('.report.json'),result)
        if result['accepted']:
            atomic(path.with_suffix('.previous.json'),dict(profile=asdict(old)))
            atomic(path,result)
        return result
    except BaseException:
        host.abort(old)
        raise


def fit_collected(stationary,half_diff,records,old,native,motor_samples,response_rows,rests,observed,drive_gains):
    from . import response
    load,fit=fit_gravity(stationary,old.load)
    if half_diff:
        fit['directional_half_gap_Nm']=np.median(half_diff,axis=0).tolist()
    quality=[]
    tune,axes=fit_follow(records,old.tune,diagnostics=quality,native=native)
    fit['joint_validation']=quality
    model_drive=None
    drive_info=[]
    if native:
        from .friction import identify_curve
        curves,identified=identify_curve(motor_samples,load)
        fit['directional_friction']=identified
        axes=[v['axis'] for v in identified if v['accepted']]
        # Deployment requires an independent pose/trajectory win too.
        # Never copy the fitted motor offset into position or torque.
        tune=replace(old.tune,translation_scale=max(.5,.75*old.tune.translation_scale),
                     friction_curve=curves if len(axes)>=3 else old.tune.friction_curve)
        model_drive,drive_info,_=response.identify(response_rows,load,curves)
        if model_drive is not None:
            if fit['accepted']:
                load=response.refine_settling(model_drive,drive_info,rests,load)
            if any(v.get('velocityResolution',0.)>.0002 for v in drive_info):
                from .window_fit import estimate,update
                check=estimate(observed,drive_gains,np.asarray(old.load),np.asarray(load))
                fit['window_fit']=check
                if check and check["accepted"]:
                    update(model_drive,drive_info,check)
                    load=check["solution"][:4]
            model_drive=response.validate(model_drive)
        fit['drives']=drive_info
    return load,fit,tune,axes,model_drive,drive_info
