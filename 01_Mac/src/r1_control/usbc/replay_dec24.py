"""Re-score the December 24 recording. No hardware imports or command writer."""
from types import SimpleNamespace
from pathlib import Path
import json,csv
import numpy as np
import cv2 as cv
from .vision import global_face
from .tracking import Tracker

def run():
    base=Path(__file__).resolve().parents[4]
    data=base/'.build'
    global_video,wrist_video=[cv.VideoCapture(str(data/(key+'.mp4'))) for key in ['全局','腕部']]
    assert global_video.isOpened() and wrist_video.isOpened()
    tracker=Tracker()
    last=None
    with (base/'实录识别.csv').open('w') as file:
        writer=csv.writer(file)
        writer.writerow('frame,scene_x,scene_y,wrist_x,wrist_y,plug_x,plug_y'.split(','))
        camera=SimpleNamespace(pair_now=lambda:a,wrist_now=lambda:b)
        for item in map(json.loads,(data/'帧时间.jsonl').open()):
            global_video.grab();wrist_video.grab()
            if not item['real'] or item['wrist']==last:continue
            last=item['wrist'];i=item['frame']
            a,b=[SimpleNamespace(ns=item[k],seq=i,image=t.retrieve()[1],age=.01) for t,k in [(global_video,'scene'),(wrist_video,'wrist')]]
            s=tracker.step(camera)
            def xy(p):return [None,None] if p is None else np.round(p,1).tolist()
            writer.writerow([i,*xy(s.point),*xy(s.face.center if s.face else None),*xy(s.held[1] if s.held else None)])
            if i in (5,749,1111,1873):
                info=tracker.preview(s)
                cv.imwrite(str(data/f'live{i}.png'),info['wrist'])
                if i==1873:cv.imwrite(str(base/'腕部实录描边.png'),info['wrist'])
    samples=np.genfromtxt(base/'实录识别.csv',delimiter=',',skip_header=1)
    out=[]
    for start,end,x,y in [(0,415,280,356),(550,585,255,348),(594,620,275,361),(720,1067,264,358),(1095,1320,253,347),(1400,1460,274,363),(1495,1635,236,358),(1720,1952,282,301)]:
        clip=samples[(samples[:,0]>=start)&(samples[:,0]<end)]
        seen=clip[np.isfinite(clip[:,1])]
        err=np.linalg.norm(seen[:,1:3]-[x,y],axis=1)
        out.append((start,end-1,x,y,len(clip),len(seen),int(sum(err>6)),np.percentile(err,95) if len(err) else None))
    print(out)
    with (base/'全局静止片段.csv').open('w') as f:
        w=csv.writer(f);w.writerow(['起始帧','末帧','参考X','参考Y','抽取帧','已定位','超过6px','P95偏差px']);w.writerows(out)
    print('total, output, wrong',np.sum(np.array(out)[:,4:7],axis=0))
    print('visible',np.isfinite(samples[:,[1,3,5]]).sum(0))
if __name__=='__main__':
    cv.setNumThreads(1)
    run()
