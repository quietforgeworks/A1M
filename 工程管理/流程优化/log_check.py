"""Read-only screen of historical requests, not a counterfactual execution."""
from pathlib import Path
import os,csv,hashlib,json,collections
import numpy as np
from r1_control.usbc.cartesian import AlignmentHistory
assert os.environ.get('R1_SIM_ONLY')=='1'
root=Path(__file__).resolve().parents[2]
out=root/'验证/流程优化'
hist=root.parent/'R1-7A_20261228_实机恢复复核'/'证据/usbc'
with (root/'冻结记录/运行事件简表.csv').open(encoding='utf-8-sig') as f:
    hashes={x['run']:x['source_sha256'] for x in csv.DictReader(f)}
counts=collections.Counter()
matches=[]
for key,sha in hashes.items():
    file=hist/(key+'.jsonl')
    if not file.exists():continue
    raw=file.read_bytes()
    assert hashlib.sha256(raw).hexdigest()==sha
    counts['logs']+=1
    memory=AlignmentHistory()
    prev=None
    face=None
    stage=''
    numbers=collections.deque(maxlen=8)
    for n,line in enumerate(raw.splitlines(),1):
        r=json.loads(line)
        if r['event']=='observation':face=r
        if r['event']=='phase':stage=r['title']
        if r['event']!='dispatch':continue
        if stage not in ('转腕与对中','下降精对准') or r.get('axial_reference'):
            prev=None
            face=None
            memory.rows.clear()
            numbers.clear()
            continue
        counts['requests']+=1
        if prev is not None and (np.linalg.norm(np.subtract(prev['xyz'],r['xyz']))<.04 and
                np.max(abs(np.subtract(prev['goal'],r['goal'])))<.05 and
                np.max(abs(np.subtract(prev['q'],r['q'])))<.05):
            counts['near_same']+=1
        prev=r
        if not face or not all(k in face for k in ('tip','face','angle')):
            counts['unpaired']+=1
            continue
        # Historical files have no camera generation. Use one epoch per log.
        # Use logged tip/xyz rather than recomputing with an unknown original tool profile.
        item=(np.array(r['q']),np.array(r['goal']),np.array(face['tip']),np.array(r['xyz']),
              (key,np.array(face['face']),float(face['angle'])))
        period=memory.repeated(item)
        if period:
            matches.append(dict(log=key,previous=numbers[-period],line=n,period=period,phase=stage))
        memory.rows.append(item)
        numbers.append(n)
        face=None
counts['matches']=len(matches)
counts['runs']=len({m['log'] for m in matches})
counts['adjacent']=sum(m['period']==1 for m in matches)
print(dict(counts))
(out/'历史筛查.json').write_text(json.dumps(dict(counts=dict(counts),matches=matches),indent=2,ensure_ascii=False))
