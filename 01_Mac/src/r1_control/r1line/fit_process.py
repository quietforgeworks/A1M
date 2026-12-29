"""Separate numeric worker. No port, camera, or controller is inherited."""
import sys,os,json,time,tempfile,subprocess
from pathlib import Path
from dataclasses import asdict
import numpy as np
from .calibrate import Profile,fit_collected,atomic
from .core import Tune

def solve(folder):
    from . import response
    meta=json.loads((folder/'args.json').read_text())
    data=np.load(folder/'data.npy',allow_pickle=False)
    old=Profile(**meta['old'])
    groups=meta['phase']
    pts=np.asarray(meta['starts'],int)
    records=[];mot=[];rows=[];rests=[];observations=[]
    for index,x in enumerate(data):
        stamp=float(x[0]);pose=int(x[2])-1
        q,v,tau,c,w=x[3:10],x[10:17],x[17:24],x[24:31],x[31:38]
        leg=int(np.searchsorted(pts,index,side='right'))-1
        moving=int(x[1])==groups['sweep']
        if moving:
            records.append((c,q,v,w))
            if meta['torque']:
                mot.append((pose,leg,stamp,q,v,tau,w))
                rows.append((pose,leg,stamp,q,v,tau,c))
        elif int(x[1])==groups.get('measure') and index:
            r=response.record_hold(dict(q=q,dq=v,stamp=stamp,tau=tau),
                (data[index-1,0],data[index-1,10:17]),pose)
            if r is not None:rests.append(r)
        observations.append((stamp,pose,not moving,q,tau,c,w))
    load,fit,tune,axes,drive,details=fit_collected(np.asarray(meta['stationary']),
        meta['half'],records,old,meta['native'],mot,rows,rests,observations,meta['gains'])
    result=[load,fit,asdict(tune),axes,drive,details]
    atomic(folder/'out.json',json.loads(json.dumps(result,allow_nan=False,
        default=lambda a:a.tolist())))

def worker(journal,cancel):
    def fit(old,gains,stationary,half,native,torque):
        with tempfile.TemporaryDirectory(prefix='r1fit-') as name:
            folder=Path(name)
            args=dict(old=asdict(old),gains=gains,stationary=np.asarray(stationary).tolist(),
                      half=np.asarray(half).tolist(),native=native,torque=torque,
                      phase=journal.phase_index,starts=[x['tick'] for x in journal.events if x['kind']=='pose'])
            atomic(folder/'args.json',args)
            np.save(folder/'data.npy',np.concatenate(journal.chunks)[:journal.count],allow_pickle=False)
            env=dict(os.environ,R1_SIM_ONLY='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',
                     VECLIB_MAXIMUM_THREADS='1',MKL_NUM_THREADS='1')
            with (folder/'err').open('w') as err:
                proc=subprocess.Popen([sys.executable,'-B','-m','r1_control.r1line.fit_process',name],
                    env=env,stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=err,close_fds=True)
                limit=time.monotonic()+40
                try:
                    while proc.poll() is None:
                        if cancel():raise InterruptedError('已取消拟合')
                        if time.monotonic()>limit:raise TimeoutError('拟合超时，保留原参数')
                        time.sleep(.02)
                    if proc.returncode:raise RuntimeError('独立拟合失败 '+(folder/'err').read_text()[-220:])
                finally:
                    if proc.poll() is None:proc.kill();proc.wait()
            result=json.loads((folder/'out.json').read_text())
            result[2]=Tune(**result[2])
            return result
    return fit

if __name__=='__main__':
    if os.getenv('R1_SIM_ONLY')!='1':raise SystemExit(2)
    solve(Path(sys.argv[1]))
