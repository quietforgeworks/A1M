"""Differential tests and interleaved timings against the pinned pre-optimization version."""
import os,sys,json,time,hashlib,importlib.util
from pathlib import Path
from collections import defaultdict
import numpy as np
import cv2 as cv
from scipy.spatial.transform import Rotation
if os.environ.get('R1_SIM_ONLY')!='1' or not __debug__:raise RuntimeError('offline mode required')
from r1_control.usbc.registry import ROOT
from r1_control.usbc import geometry_usb as geo
from r1_control.usbc.approach_pose import redundant_seeds
import test_rt123_vision as reference
import test_rt123_flow as flow
cv.setNumThreads(1)
root=ROOT.parents[3]
out=root/'验证/离线优化'
out.mkdir(exist_ok=True)
evidence=root.parent/'R1-7A_20261228_实机恢复复核/证据/录像'
data={}
rng=np.random.default_rng(3629)

def pair(group,module,old):
    result=[]
    for version in (old,'1.1.0'):
        path=ROOT/'components'/group/version/(module+'.py')
        name='r1_control.usbc._'+module+version.replace('.','')
        spec=importlib.util.spec_from_file_location(name,path)
        mod=importlib.util.module_from_spec(spec)
        sys.modules[name]=mod
        spec.loader.exec_module(mod)
        result.append(mod)
    return result

def tick(fn):
    t=time.perf_counter_ns()
    result=fn()
    return (time.perf_counter_ns()-t)/1e6,result

def row(key,records,unit='ms'):
    a,b=np.array(records).T
    data[key]=dict(n=len(a),base=float(np.median(a)),dev=float(np.median(b)),
        base95=float(np.percentile(a,95)),dev95=float(np.percentile(b,95)),
        ratio=float(np.median(a)/np.median(b)),unit=unit)
    print(key,data[key],flush=True)

def both(funcs,reverse):
    r=[tick(f) for f in (funcs[::-1] if reverse else funcs)]
    if reverse:r.reverse()
    return [v[0] for v in r],r[0][1],r[1][1]

def equal(a,b):
    if isinstance(a,np.ndarray):np.testing.assert_array_equal(a,b)
    elif isinstance(a,(tuple,list)):
        assert len(a)==len(b)
        for x,y in zip(a,b):equal(x,y)
    elif hasattr(a,'__dict__'):
        assert vars(a).keys()==vars(b).keys()
        for name in vars(a):equal(getattr(a,name),getattr(b,name))
    else:assert a==b

def vision():
    a,b=pair('vision','grip_pose','1.0.3')
    assert b._pad_kernel() is not None
    for i in range(200):
        g=rng.random((340,280),dtype='f')*(50+(i%3)*80)
        for fine,(x,c) in enumerate(((b._JX,b._JCOL),(b._JX_FINE,b._JCOL_FINE))):
            equal(b._column_evidence(g,x,c,fine),b._reference_columns(g,x,c,fine))
    stamps=json.loads((root/'冻结记录/录像源校验.json').read_text())
    samples=[];checked=0;clips={}
    original=b._column_evidence
    def compare_columns(*args):
        nonlocal checked
        y=original(*args)
        equal(y,b._reference_columns(*args))
        checked+=1
        return y
    for name,start in [('近场失败',31),('早期到位记录',47),('红标试教',6),('三步试教',108)]:
        key=name+'/腕部.mp4'
        with (evidence/key).open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==stamps[key][0]
        cap=cv.VideoCapture(str(evidence/key))
        try:
            assert cap.set(cv.CAP_PROP_POS_FRAMES,start*30)
            for i in range(64):
                ok,im=cap.read()
                assert ok and im.shape==(1080,1920,3)
                b._column_evidence=compare_columns
                equal(a.observe_grip(im),b.observe_grip(im))
                b._column_evidence=original
                t,x,y=both([lambda m=m:m.observe_grip(im) for m in (a,b)],i%2)
                equal(x,y)
                samples.append(t)
            clips[name]=64
        finally:cap.release()
    row('grip',samples)
    data['vision']=dict(checked=checked,stress=400,clips=clips)

def pose():
    mods=pair('position','alignment','1.0.2')
    records=[]
    for j in range(48):
        cfg=geo.profile()
        fit=[m.Fit(dict(cfg)) for m in mods]
        world=fit[0].obj@Rotation.from_euler('zyx',[j*7.5,-5.,7.],degrees=True).as_matrix().T+[-68.,-307.,74.]
        for q in (reference.Q+[0.,0.,0.,4.,0.,0.,-4.],reference.Q):
            qs=[q+np.array([.23,-.08,.01,.03,0.,.04,-.02])*i for i in [2,1,0]]
            faces=reference.full_faces(qs,world)
            seed=geo.Target.observe(q,faces[-1],reference.SHAPE,cfg)
            t,x,y=both([lambda f=f:f.solve(q,faces,seed,poses=qs,shape=reference.SHAPE) for f in fit],j%2)
            equal(x,y);assert fit[0].rms==fit[1].rms
            records.append(t)
    row('pose',records)

def motion():
    mods=pair('motion','cartesian','1.0.2')
    cfg=geo.profile()
    def route(mod,q,cmd,p,r,transit):
        try:
            path=mod.plan(q,cmd,p,r,cfg,.25,transit)
            return None if path is None else (path.samples,path.goal,path.duration,path.lowest_tip)
        except mod.Replan as e:return (type(e).__name__,str(e))
    rec=defaultdict(list)
    rejected=[]
    counts=defaultdict(int)
    for q in (flow.SEED,reference.Q,np.array([35.,65.,22.,37.,2.,-2.,9.])):
        p,r=geo.tip_pose(q,cfg)
        mods[0].geometry_core()
        for m in mods:route(m,q,q,p+[0,0,4],r,True)
        for j in range(168):
            transit=j%4!=3
            mode='near' if j<96 else 'boundary'
            if mode=='boundary':
                delta=rng.uniform([-280,-150,-70],[280,250,235])
            else:delta=rng.uniform([-15,-12,1],[15,12,15])
            goal=p+delta
            cmd=q+np.array([.001,0,0,0,0,0,0]) if j%5==0 else q
            t,x,y=both([lambda m=m:route(m,q,cmd,goal,r,transit) for m in mods],(j//2)%2)
            equal(x,y)
            key=mode if transit else 'linear'
            rec[key].append(t)
            success=x is not None and not isinstance(x[0],str)
            counts[key+'_ok' if success else key+'_refused']+=1
            if not success and transit:
                rejected.append(dict(q=q.tolist(),command=cmd.tolist(),xyz=goal.tolist(),R=r.tolist(),reason=x[1] if x else '无位移'))
    for k,v in rec.items():row(k,v)
    data['plans']=dict(counts)
    (out/'refusals.json').write_text(json.dumps(rejected,ensure_ascii=False))
    print(counts,flush=True)
    # Exact first seed workload, measured separately from path validation.
    rows=[]
    e=mods[0].geometry_core();q=reference.Q;p,r=geo.tip_pose(q,cfg)
    tool=mods[0].tool_frame(cfg)
    for j in range(200):
        target=p+rng.uniform([-12,-12,1],[12,12,12])
        seeds=redundant_seeds(np.radians(q),target)[:11]
        goal=mods[0].transform((target-[0.,0.,26.])*.001,r)
        def solve(k):return e.branches(seeds[:k],mods[0].OBS,tool,goal,goal,np.deg2rad(2.65),False)
        t,x,y=both([lambda:solve(11),lambda:solve(1)],j%2)
        equal(x[:1],y)
        rows.append(t)
    row('seed',rows)

if __name__=='__main__':
    for step in [motion,pose,vision]:
        step()
        (out/'timing.json').write_text(json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False))
