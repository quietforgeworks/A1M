"""Read-only calibration evidence, separate from the active control profile.

Collect on the calibration worker. File IO starts only after the trajectory
has finished or been cancelled. Never feed these records back to a motor.
"""
import json
import os
import time
from dataclasses import asdict, is_dataclass
from datetime import datetime
from tempfile import NamedTemporaryFile
import numpy as np
from .calibrate import atomic


def _plain(item):
    if isinstance(item, np.ndarray):
        return item.tolist()
    if isinstance(item, np.generic):
        return item.item()
    if is_dataclass(item):
        return asdict(item)
    raise TypeError(type(item).__name__)


class RunHistory:
    def __init__(self, path, action, source, tool):
        self.start = datetime.now().astimezone().isoformat()
        self.key = datetime.now().strftime('%Y%m%d_%H%M%S_%f')+'_'+action
        self.folder = path.parent/'history'/path.stem
        self.source = source
        self.tool = tool.tolist()
        self.events = []
        self.chunks = []
        self.phase_index = {}
        self.count = 0
        self.last_event = {}
        self.feed = []
        self.columns = ['stamp_s','phase','pose'] + [
            key+str(j) for key in ('q_rad_','dq_rad_s_','tau_nm_','ref_rad_',
                                   'ref_rad_s_','ref_rad_s2_','joint_ns_')
            for j in range(1,8)] + ['feedback_waits','feedback_recovered']

    def observe(self,kind,phase,**fields):
        if kind=='qualification':
            fields=dict(segment=fields['rows'][-1],total=fields['total'])
        self.last_event=dict(tick=self.count,kind=kind,phase=phase,**fields)
        self.events.append(self.last_event)

    def sample(self,fb,ref,phase,pose):
        if self.count%2048==0:
            self.chunks.append(np.empty((2048,len(self.columns)),float))
        slot=self.chunks[-1][self.count%2048]
        slot[0]=fb['stamp']
        slot[1]=self.phase_index.setdefault(phase,len(self.phase_index))
        slot[2]=pose
        slot[3:10]=fb['q']
        slot[10:17]=fb['dq']
        slot[17:24]=fb['tau']
        slot[24:45]=np.asarray(ref).ravel()
        slot[45:52]=fb.get('joint_ns',0)
        slot[52:]=fb.get('feedback_waits',0),fb.get('feedback_recovered',0)
        if fb.get("drive_nm") is not None:
            self.feed.append(np.r_[self.count,fb["drive_nm"]])
        self.count+=1

    def save(self,status):
        self.folder.mkdir(parents=True,exist_ok=True)
        path=self.folder/(self.key+'.json')
        record=dict(schema=1,started=self.start,ended=datetime.now().astimezone().isoformat(),
                    source=self.source,tool_mm=self.tool,ticks=self.count,phase_index=self.phase_index,
                    columns=self.columns,events=self.events,result=status)
        if self.chunks:
            data=np.concatenate(self.chunks)[:self.count]
            raw=path.with_suffix('.npz')
            with NamedTemporaryFile('wb',dir=self.folder,delete=False) as f:
                np.savez_compressed(f,samples=data,drive_tick_nm=np.array(self.feed,float).reshape(-1,8))
            os.replace(f.name,raw)
            record['samples_file']=raw.name
        atomic(path,json.loads(json.dumps(record,default=_plain,allow_nan=False)))
        return str(path)
