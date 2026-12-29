"""Isolated Core ML comparison. Only preview pixels and a timing label leave this module."""
from pathlib import Path
import os,subprocess,threading,time,select
import cv2 as cv
import numpy as np
from ..thread_roles import schedule
ROOT=Path(__file__).resolve().parents[4]/'神经视觉'
_NAMES=('左指','右指','套管顶','套管肩','尖端','左标记','右标记')

def decode(packet):
    raw=np.frombuffer(packet,np.float32)
    if raw.size!=11201 or not np.isfinite(raw).all():raise ValueError('invalid frame')
    h=raw[:-1].reshape(7,40,40)
    p=np.exp(h-h.max((1,2),keepdims=True))
    conf=1./p.sum((1,2))
    rows,cols=np.divmod(h.reshape(7,-1).argmax(1),40)
    pts=[]
    for i,(y,x) in enumerate(zip(rows,cols)):
        if conf[i]<(.30 if i==4 else .27 if i==3 else .22) or min(x,y,39-x,39-y)<2:
            pts.append(None);continue
        patch=p[i,y-2:y+3,x-2:x+3]
        if patch.sum()*conf[i]<.94:pts.append(None);continue
        shift=np.array([patch.sum(0),patch.sum(1)])@np.arange(-2,3)/patch.sum()
        pts.append((np.array([x,y])+shift)*10.+[712.75,298.75])
    for i,j,lo,hi in ((0,1,87,120),(5,6,95,230)):
        if (pts[i] is None or pts[j] is None or pts[i][0]>=pts[j][0]
            or not lo<np.linalg.norm(pts[i]-pts[j])<hi):
            pts[i]=pts[j]=None
    if pts[2] is None or pts[3] is None or not 80.<pts[3][1]-pts[2][1]<150.:
        pts[3]=pts[4]=None
    if pts[4] is not None and not 21.<pts[4][1]-pts[3][1]<44.:pts[4]=None
    return pts,float(raw[-1])

class Shadow:
    def __init__(self):
        self.enabled=True
        self.pending=None;self.result=None;self.failed=False
        self.wake=threading.Event()
    def toggle(self,on):
        self.enabled=on;self.failed=False
        self.pending=self.result=None;self.wake.set()
    def send(self,shot):
        self.send_frame(shot.wrist)
    def send_frame(self,frame):
        if self.enabled and frame is not None and not self.failed:
            self.pending=frame;self.wake.set()
    def run(self,stop):
        schedule('preview')
        process=None
        def close():
            nonlocal process
            if process:
                if process.poll() is None:process.terminate()
                try:process.wait(timeout=.25)
                except subprocess.TimeoutExpired:process.kill();process.wait()
                process.stdin.close();process.stdout.close()
                process=None
        try:
            while not stop.is_set():
                self.wake.wait(.15);self.wake.clear()
                if not self.enabled:
                    close();continue
                frame=self.pending
                if frame is None or self.failed or (self.result and self.result[0] is frame):continue
                try:
                    warm=process is not None
                    if not warm:
                        process=subprocess.Popen([ROOT/'wrist-run',ROOT/'Wrist.mlmodelc'],
                            stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL)
                    start=time.monotonic()
                    tile=frame.image[298:698,712:1112]
                    if tile.shape!=(400,400,3):continue
                    im=cv.resize(cv.cvtColor(tile,cv.COLOR_BGR2GRAY),(160,160),interpolation=cv.INTER_AREA)
                    process.stdin.write(im.tobytes());process.stdin.flush()
                    buf=bytearray()
                    while len(buf)<44804:
                        wait=(.08 if warm else 6.)-(time.monotonic()-start)
                        if wait<=0 or not select.select([process.stdout],[],[],wait)[0]:raise TimeoutError
                        block=os.read(process.stdout.fileno(),44804-len(buf))
                        if not block:raise EOFError
                        buf.extend(block)
                    points,ms=decode(buf)
                    if self.enabled and time.monotonic()-start<.045:
                        self.result=(frame,points,ms)
                except Exception:
                    self.failed=True;self.result=None;close()
        finally:close()
    def paint(self,shot,info):
        hit=self.result
        if not self.enabled or shot.wrist is None:return
        if self.failed:
            info['wristNote']='已回退原识别 · '+info.get('wristNote','')
            return
        if not hit or hit[0] is not shot.wrist or shot.wrist.age>.2:return
        _,points,ms=hit
        count=sum(p is not None for p in points)
        if not count:return
        for key in ('wrist','wristDetail'):
            if key not in info:continue
            image=info[key].copy()
            x,y,w,h=(info['wristDetailBounds'] if key=='wristDetail' else (0,0,1,1))
            if w<=0 or h<=0:continue
            for p in points:
                if p is None:continue
                a,b=(p/[1920,1080]-[x,y])/[w,h]
                if 0<a<1 and 0<b<1:
                    cv.drawMarker(image,(round(a*image.shape[1]),round(b*image.shape[0])),
                                  (255,218,24),cv.MARKER_CROSS,10,2,cv.LINE_AA)
            info[key]=image
        info['wristNote']=f'AI 对照 {count}/7 · {ms:.2f} ms  '+info.get('wristNote','')
