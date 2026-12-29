"""Publish a standalone local log viewer. Never read sources outside the frozen index."""
import csv, hashlib, json, math, statistics
from pathlib import Path

here=Path(__file__).resolve().parent
root=here.parents[1]
out=root/'验证/离线优化'
evidence=root.parent/'R1-7A_20261228_实机恢复复核/证据/usbc'
keys={'event','title','reason','time','detail','gap','along','across','xyz','actual','choices','action','controller','version','yaw_deg','tilt_deg','axial_reference','opening','progress','dispatched','count','stage','held','message','source','depth_mm','remaining_mm'}
keep={'run','phase','dispatch','receipt','alignment','interrupted','blocked_insert','seat_confirmed','released','lifted','replan_state','view_rejected','wait_ready','grip_locked','grip_confirmed','unplugged','outside_relocated','grip_shift','hold_for_contact','approach_observe'}
def build():
    with (root/'冻结记录/运行事件简表.csv').open(encoding='utf-8-sig') as file:
        refs=list(csv.DictReader(file))
    runs=[]
    for row in refs:
        p=evidence/(row['run']+'.jsonl')
        if not p.is_file():continue
        raw=p.read_bytes()
        if hashlib.sha256(raw).hexdigest()!=row['source_sha256']:raise ValueError(p.name)
        events=[]
        for i,line in enumerate(raw.splitlines(),1):
            if not line.strip():continue
            x=json.loads(line)
            if x['event'] in keep:
                events.append({k:v for k,v in x.items() if k in keys}|dict(line=i))
        runs.append(dict(id=p.stem,events=events))
    cycles=[json.loads(l) for l in (out/'cycles.jsonl').read_text().splitlines()]
    assert len(cycles)==6 and len({c['trace'] for c in cycles})==1
    assert all(c['releases']==[1,0,1] and c['ops']==['insert','remove','insert'] for c in cycles)
    timing=json.loads((out/'timing.json').read_text())
    for key in ['journey_s','insert_s']:
        a,b=[statistics.median(c[key] for c in cycles if c['build']==name) for name in ['baseline','candidate']]
        timing[key]=dict(n=3,base=a,dev=b,ratio=a/b,unit='s')
    data=dict(logs=runs,total=len(refs),perf=timing,reach=json.loads((out/'reach.json').read_text()),recover=json.loads((out/'recovery.json').read_text()))
    flow=root/'验证/流程优化'
    data['flow']=json.loads((flow/'可达性.json').read_text())['summary']
    data['screen']=json.loads((flow/'历史筛查.json').read_text())
    fusion=root/'验证/融合滤波'
    kf=json.loads((fusion/'数据.json').read_text())
    obs=[json.loads(line) for line in (fusion/'正常插入仿真.jsonl').read_text().splitlines()]
    kf['sim']={k:[r[k][0] for r in obs if r['event']=='kalman_relative' and r['source']=='near_pair'] for k in ('raw','filtered')}
    kf['sim']['unit']='mm'
    data['kalman']=kf
    encoded=json.dumps(data,separators=(',',':'),ensure_ascii=False,allow_nan=False).replace('<','\\u003c').replace('>','\\u003e').replace('&','\\u0026')
    html=(here/'index.html').read_text().replace('/*PAYLOAD*/',encoded).replace('/*FUSION*/',(here.parent/'融合滤波/panel.js').read_text())
    tmp=root/'.诊断.tmp'
    tmp.write_text(html)
    tmp.replace(root/'离线诊断.html')
    print('logs',len(runs),'events',sum(len(r['events']) for r in runs),timing['journey_s'],timing['insert_s'])

if __name__=='__main__':build()
