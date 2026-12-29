"""Compare the two production planners on identical synthetic requests. No devices."""
from pathlib import Path
import sys,os,json,importlib.util
import numpy as np
assert os.environ.get("R1_SIM_ONLY")=="1" and __debug__
from r1_control.usbc import cartesian as candidate,geometry_usb as geo
from r1_control.usbc.registry import ROOT
import test_rt123_flow as flow
import test_rt123_vision as ref

out=ROOT.parents[3]/'验证/流程优化'
assert '1.2.3' in candidate.__file__
spec=importlib.util.spec_from_file_location('r1_control.usbc._motion_base',ROOT/'components/motion/1.1.0/cartesian.py')
baseline=importlib.util.module_from_spec(spec)
sys.modules[spec.name]=baseline
spec.loader.exec_module(baseline)
rng=np.random.default_rng(3629)
def run(module,args):
    try:
        path=module.plan(*args)
        if path is None:return None,'无位移'
        assert np.isfinite(path.samples).all()
        return path,'ok'
    except module.Replan as err:
        return None,str(err)

rows=[]
for q in (flow.SEED,ref.Q,np.array([35.,65.,22.,37.,2.,-2.,9.])):
    cfg=geo.profile(); p,r=geo.tip_pose(q,cfg)
    for j in range(168):
        free=j%4!=3
        offset=(rng.uniform([-15,-12,1],[15,12,15]) if j<96
                else rng.uniform([-280,-150,-70],[280,250,235]))
        cmd=q+np.array([.001,0,0,0,0,0,0]) if j%5==0 else q
        args=q,cmd,p+offset,r,cfg,.25,free
        a,old=run(baseline,args)
        b,new=run(candidate,args)
        group='linear' if not free else 'near' if j<96 else 'boundary'
        row=dict(group=group,old=old,new=new,extra=bool(getattr(b,'extra_ik',False)),goal=(p+offset).tolist())
        if a is not None:
            assert b is not None
            for field in ('samples','goal','duration','lowest_tip'):
                np.testing.assert_array_equal(getattr(a,field),getattr(b,field))
        elif b is not None:
            assert free and row['extra']
            xyz,R=geo.tip_pose(np.degrees(b.goal),cfg)
            row.update(error_mm=float(np.linalg.norm(xyz-args[2])),
                rotation_rad=float(candidate.Rotation.from_matrix(R@r.T).magnitude()))
            assert row['error_mm']<=.04 and row['rotation_rad']<=.0003
            for trace in b.validation_paths():candidate.verify_paper_trace(trace,'回验')
        rows.append(row)
summary={}
for key in ['near','linear','boundary']:
    selected=[r for r in rows if r['group']==key]
    summary[key]=dict(total=len(selected),before=sum(r['old']=='ok' for r in selected),
        after=sum(r['new']=='ok' for r in selected),unchanged_rejection=sum(r['old']==r['new']!='ok' for r in selected))
print(summary)
(out/'可达性.json').write_text(json.dumps(dict(summary=summary,rows=rows),ensure_ascii=False,indent=2))
