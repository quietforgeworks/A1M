"""Offline only. Replay rejected synthetic targets. No live job, bus, or controller."""
import json,os,time
from pathlib import Path
import numpy as np
if os.environ.get("R1_SIM_ONLY")!="1" or not __debug__:raise RuntimeError('仅供离线几何测试')
from compare import pair,geo,out
from r1_control.usbc.approach_pose import _branch_seeds

def second_pass(mod,case):
    # Use the same pose and unchanged solver limits. This private module is
    # isolated from the workbench. Supply only additional numerical seeds.
    q,cmd,xyz,R=[np.array(case[k]) for k in ('q','command','xyz','R')]
    extra=_branch_seeds(np.radians(cmd),np.radians(q),xyz)
    def extended(engine,meas,q,xyz,tool,goal,margin,local):
        solved=engine.branches(extra,mod.OBS,tool,goal,goal,margin,False)
        result=[]
        for j in solved[:,:7]:
            if not np.isfinite(j).all():continue
            delta=np.degrees(j)-q
            cost=np.linalg.norm(delta)+.6*np.max(abs(delta))+.35*abs(delta[6])
            result.append((cost,j))
        return result
    original=mod._transit_candidates
    try:
        mod._transit_candidates=extended
        route=mod.plan(q,cmd,xyz,R,geo.profile(),.25,True)
        if route is None:return '无有效位移'
        assert np.isfinite(route.samples).all()
        return '通过原路径检查'
    except mod.Replan as e:
        return str(e)
    finally:
        mod._transit_candidates=original

def trial():
    cases=json.loads((out/'refusals.json').read_text())
    assert len(cases)==100
    _,mod=pair('motion','cartesian','1.0.2')
    rows=[]
    for i,case in enumerate(cases):
        t=time.perf_counter_ns()
        answer=second_pass(mod,case)
        rows.append(dict(index=i,original=case['reason'],alternative=answer,ms=(time.perf_counter_ns()-t)/1e6))
    data=dict(total=162,initial=62,examined=len(rows),extra=sum(r["alternative"]=='通过原路径检查' for r in rows),rows=rows)
    (out/'reach.json').write_text(json.dumps(data,ensure_ascii=False,indent=2))
    print({k:v for k,v in data.items() if k!='rows'})

if __name__=='__main__':trial()
