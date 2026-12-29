"""Bounded, paired, low-clearance translations. No hardware or jaw API."""
from __future__ import annotations
from dataclasses import asdict,replace
import numpy as np
from .core import Line,vec,norm
from .calibrate import _sample
from .measurement import Measurement
from .qualify import measure


def _quality(rows):
    values=[max(v['peak_mm'],v['remaining_mm'],v['reverse_mm']) for v in rows]
    return float(np.mean(values)+.25*max(values))


def _response(rows):
    # Column i is the measured response along each basis axis per mm requested.
    return np.stack([np.median([np.array(x['basis_mm'])/x['signed_mm']
        for x in rows if x['axis_index']==k],axis=0) for k in range(3)],axis=1)


def local_probe(initial,*,model,current,basis,observe=None,dt=.01):
    """10 paired baseline segments, then 10 independent slower validation segments.

    The caller must install a live local_window on the hardware host. Every
    forward/return preview and tick passes through that same signed envelope.
    No adjustment in this routine can change the nominal travel or the load.
    """
    B=np.asarray(basis,float)
    if (B.shape!=(3,3) or not np.isfinite(B).all() or norm(B.T@B-np.eye(3))>1.e-4
            or B[2,2]<.75 or not 0<dt<=.05):raise ValueError('局部标定基准无效')
    notify=observe or (lambda *a,**kw:None)
    fb=initial
    q,dq=_sample(fb)
    neutral=cmd=vec(fb.get('command',q),7)
    anchor=model.fk(q)[0]
    candidate=replace(current,tune=replace(current.tune,
                      translation_scale=max(.5,.75*current.tune.translation_scale)))
    plans=[((0,.5),(1,.5),(0,1.),(1,1.),(2,2.7)),
           ((1,1.),(0,1.),(1,.5),(0,.5),(2,2.7))]
    rows=[]
    stamp=fb.get('stamp')
    for batch,group in enumerate(plans):
        stage=('baseline','validation')[batch]
        profile=(current,candidate)[batch]
        for axis,length in group:
            forward=None
            # Exchange transverse start directions during validation. The
            # return now starts at a different physical joint pose. Along
            # the normal the outward leg must come first in both batches.
            signs=(-1,1) if batch and axis<2 else (1,-1)
            for leg,sign in enumerate(signs):
                if not leg and np.max(abs(cmd-neutral))>1.e-8:
                    raise RuntimeError('局部标定中立参考未恢复')
                label=('长边','短边','法向')[axis]+('+' if sign>0 else '−')
                delta=sign*length*B[:,axis]
                shift=delta if not leg else np.zeros(3)
                # A positive gap is outward. The downward segment is exactly
                # the reverse trajectory of the upward segment, ending at zero.
                line=Line(q,delta,2. if length<=1. else 4.,model=model,command=cmd,
                          tune=profile.tune,fixed=True,reverse_of=forward)
                if not leg:forward=line
                idx=len(rows)
                notify('local_segment','local',idx=idx,total=20,axis=label,length=length,
                       delta=delta.copy(),goal=anchor+shift,stage=stage)
                ok=yield dict(event='preview',phase='local',nodes=line.nodes.copy())
                if isinstance(ok,dict):
                    q,dq=_sample(ok)
                    stamp=ok.get('stamp')
                elif ok is not True:raise RuntimeError('局部标定未通过路径预览')
                points=[model.fk(q)[0]]
                probe=Measurement(line)
                hold=0;need=max(1,round(.12/dt))
                while hold<need:
                    state,ref,metrics=probe.step(q,dq,dt)
                    if ref is None:raise RuntimeError('局部标定未完成 · '+state)
                    cmd=ref[0].copy()
                    fb=yield dict(event='tick',phase='local',reference=ref,load=current.load,dt=dt)
                    q,dq=_sample(fb);model.check(q)
                    now=fb.get('stamp')
                    if now is not None and (not np.isfinite(now) or
                            stamp is not None and not 0.<now-stamp<=.100000001):
                        raise RuntimeError('局部标定反馈中断')
                    stamp=now
                    points.append(model.fk(q)[0])
                    if state in ('sampled','done'):hold+=1
                local=measure(points,delta,hold=need)
                common=measure([anchor+shift-delta,*points],delta,hold=need)
                displacement=points[-1]-points[0]
                result=dict(axis=label,axis_index=axis,signed_mm=sign*length,stage=stage,
                    peak_mm=max(local['segment_error_mm'],common['segment_error_mm']),
                    remaining_mm=max(local['end_error_mm'],common['end_error_mm']),
                    reverse_mm=max(local['reverse_mm'],common['reverse_mm']),
                    progress_mm=local['progress_mm'],angle_deg=metrics['angle_deg'],
                    cross_mm=local['peak_cross_mm'],delta_mm=delta.tolist(),actual_mm=displacement.tolist(),
                    basis_mm=(B.T@displacement).tolist(),gain=local['progress_mm']/length,
                    passed=bool(local['passed'] and common['passed'] and metrics['angle_deg']<=profile.tune.angle_deg))
                rows.append(result)
                notify('local_result','local',idx=idx+1,total=20,axis=label,length=length,
                       metrics=result.copy(),stage=stage)
    baseline=rows[:10];trial=rows[10:]
    before=_quality(baseline);after=_quality(trial)
    scale_changed=candidate.tune.translation_scale<current.tune.translation_scale
    good=bool(scale_changed and after<.98*before and all(v['passed'] for v in trial)
              and all(max(r[k] for r in trial)<=max(r[k] for r in baseline)+1.e-8
                      for k in ('remaining_mm','peak_mm','reverse_mm')))
    return dict(accepted=good,profile=asdict(candidate if good else current),candidate=asdict(candidate),
                selected='local_slow' if good else 'baseline',baseline_score=before,trial_score=after,
                verify_before=before,verify_after=after,metrics=rows,baseline=baseline,trial=trial,
                gravity=dict(accepted=False,reason='局部定姿测量不更新重力模型'),identified_joints=[],
                response_before=_response(baseline).tolist(),response_after=_response(trial).tolist(),
                return_error_mm=(points[-1]-anchor).tolist(),scores=dict(baseline=before,local_slow=after),
                verify_old=baseline,verify_new=trial,tip_mm=model.tip.tolist(),normal=B[:,2].tolist(),
                independent_pose=False)
