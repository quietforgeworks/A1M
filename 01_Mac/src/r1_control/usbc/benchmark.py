import cv2 as cv,numpy as np,csv,time,itertools
from .synthetic import render
from .vision import detect,global_face,Face
cv.setNumThreads(1)
out=[]
for i,(view,az,tilt,light,oc) in enumerate(itertools.product(['wrist','scene'],range(0,360,15),[0,25,50],[.45,1.,1.45],['clear','edge','tip','full','empty'])):
    wrist=view=='wrist'
    center=(960+int(340*np.cos(i)),540+int(170*np.sin(i))) if wrist else (310+int(94*np.cos(i)),324+int(37*np.sin(i)))
    scale=[3.,5.,7.][(i//5+i//15+i)%3] if wrist else [.49,.55,.61][(i//5+i//15+i)%3]
    im,pts=render((1080,1920) if wrist else (480,640),center,scale,az,tilt,light,oc,i+301,oc=='empty')
    start=time.perf_counter()
    angle=None
    if wrist:
        prev=None
        if oc in ("tip","full"):
            before,_=render((1080,1920),(center[0]-3,center[1]+2),scale,az,tilt,light,"clear",i+301)
            prev=detect(before)
        start=time.perf_counter()
        f=detect(im,prev)
        p=f.center if f else None
        if f:
            a=pts[2:].mean(0)-pts[:2].mean(0)
            angle=np.degrees(np.arccos(np.clip(abs(a@f.axis)/(np.linalg.norm(a)*np.linalg.norm(f.axis)),0,1)))
    else:p=global_face(im)
    dt=time.perf_counter()-start
    dist=np.linalg.norm(p-center) if p is not None else None
    good=dist is not None and dist<=(5 if wrist else 4) and (angle is None or angle<8)
    out.append([view,az,tilt,light,oc,scale,dist,angle,dt*1000,int(good),int(p is not None)])
with open('../合成识别明细.csv','w') as file:
    w=csv.writer(file);w.writerow('view az tilt light oc scale error_px angle_deg ms correct detected'.split());w.writerows(out)
for v in ['scene','wrist']:
 for oc in ['clear','edge','tip','full','empty']:
    a=[r for r in out if r[0]==v and r[4]==oc];print(v,oc,len(a),sum(r[-2] for r in a),sum(r[-1] for r in a),round(np.mean([r[-3] for r in a]),1))
