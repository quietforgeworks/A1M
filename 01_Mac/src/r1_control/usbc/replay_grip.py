"""Offline visual measurement on 10:11:56 and 10:15:25. Never imports the desktop or motor driver."""
import cv2 as cv,numpy as np,csv,json,time
from pathlib import Path
from .vision import detect,global_face,Face
from .geometry_usb import Target,profile,edge_target,grip_sample
from .alignment import errors
from .geometry_usb import tip_pose
from .outlines import plug,green
cv.setNumThreads(1)
base=Path(__file__).resolve().parents[4]
def run(prefix):
    def path(k):return str(base/'.build'/(prefix+'_'+k))
    v=cv.VideoCapture(path('腕部.mp4'));w=cv.VideoCapture(path('全局.mp4'))
    a=[r for r in map(json.loads,open(path('状态与动作.jsonl'))) if 'feedback' in r]
    cfg=profile();last=0;prior=None
    special={0,30,275,455,715,860,1300,1375,1380,1390,1410,1440,1535,2150} if prefix=='1013' else {260,650,910,1300,1820,1950,2340,2470,2730,2860,3120,3770}
    with (base/(prefix+'_复核.csv')).open('w') as out:
        writer=csv.writer(out)
        writer.writerow(['frame','wrist','pair','plug','u','v','globalX','globalY','along','across','gap','turn','tilt'])
        for row in map(json.loads,open(path('帧时间.jsonl'))):
            i=row['frame'];v.grab();w.grab()
            if i not in special and (not row['real'] or row['wrist']-last<175000000):continue
            ts=row.get('wrist',last);last=ts
            q=np.array(min(a,key=lambda r:abs(r['monotonic_ns']-ts))['feedback']['q'])
            im=v.retrieve()[1];scene=w.retrieve()[1]
            held=plug(im)
            f=detect(im,None,held)
            g=global_face(scene)
            e=edge_target(q,[f],im.shape,cfg) if f else None
            if held is not None:
                cfg['tip_mm'],cfg['tip_side_mm']=grip_sample(held[1],im.shape,cfg)
            err=errors(e,*tip_pose(q,cfg),cfg) if e else np.full(5,np.nan)
            writer.writerow([i,int(f is not None),int(e is not None),int(held is not None),
                            *(held[1].round(1) if held else ['','']),*(g if g is not None else ['','']),*err.round(3)])
            if i in special:
                if held:green(im,held[0])
                if f:green(im,f.rim)
                cv.imwrite(str(base/'.build'/f'{prefix}_out{i}.jpg'),im)
    v.release();w.release()
if __name__=='__main__':
    for key in ['1013','extra']:run(key)
