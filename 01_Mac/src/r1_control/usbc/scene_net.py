"""Global heatmap worker. A peak can rank a real socket, never authorize contact."""
from pathlib import Path
from dataclasses import replace
import time,subprocess,os
import select as io_select
import cv2 as cv
import numpy as np
from .vision import housing_valid,slot_moments,skin_on_target
from .global_motion import Observation
ROOT=Path(__file__).resolve().parents[4]/'神经视觉'

def select(im,heat,cues,stamp=None):
    if heat is None or heat.shape!=(68,160) or not np.isfinite(heat).all():return cues
    # Suppress a dark line without the local casing. A second candidate
    # outside the heatmap peak cannot cause a change of identity on its own.
    out=[]
    for c in cues:
        x,y=np.rint(c.xy).astype(int)
        if not (12<=x<=627 and 224<=y<=463):
            out.append(c)
            continue
        i,j=round((y-208)/4),round(x/4)
        score=heat[i-1:i+2,j-1:j+2].max()
        if score>-.35 and c.confidence>=.76 and housing_valid(im,c.xy,require_slot=True):
            out.append(replace(c,confidence=max(.95,c.confidence),source='cnn_pair'))
        else:out.append(c)
    y,x=np.unravel_index(heat.argmax(),heat.shape)
    if not (heat[y,x]>.12 and 4<=x<=155 and 5<=y<=62):return out
    tile=heat[y-1:y+2,x-1:x+2]
    weight=np.exp((tile-tile.max())*1.6)
    d=np.array([weight.sum(0),weight.sum(1)])@np.arange(-1.,2.)/weight.sum()
    xy=np.array([x*4,y*4+208])+4*d
    if any(np.linalg.norm(c.xy-xy)<6 for c in out):return out
    a,b=np.rint(xy).astype(int)
    if skin_on_target(im[b-9:b+13,a-11:a+12]):return out
    fit=slot_moments(cv.cvtColor(im[b-7:b+8,a-7:a+8],cv.COLOR_BGR2GRAY),np.array([7.,7.]))
    if not any(c.confidence>=.945 for c in out):
        if fit is not None and fit[0]>=.16 and fit[1]>=1.35:
            candidate=fit[2]+[a-7,b-7]
            if housing_valid(im,candidate,require_slot=True):
                return [Observation(candidate,.955,source='cnn_slot'),*out]
        if stamp is not None and housing_valid(im,xy):
            from .global_housing import HousingTrack
            hull=HousingTrack().observe(im,xy,None,stamp)
            if hull is not None and hull.score>=.74:
                out.insert(0,Observation(xy,.945,source='cnn_housing'))
    return out

class SceneNet:
    def __init__(self):
        self.proc=None;self.after=0.
    def close(self):
        p=self.proc;self.proc=None
        if p:
            if p.poll() is None:p.terminate()
            try:p.wait(.2)
            except subprocess.TimeoutExpired:p.kill();p.wait()
            p.stdin.close();p.stdout.close()
    def infer(self,image):
        if time.monotonic()<self.after or image.shape!=(480,640,3):return None
        try:
            cold=self.proc is None
            if cold:
                self.proc=subprocess.Popen([ROOT/'scene-run',ROOT/'Scene.mlmodelc'],stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,bufsize=0)
                os.set_blocking(self.proc.stdin.fileno(),False)
            p=self.proc
            data=memoryview(image[208:]).cast('B')
            deadline=time.monotonic()+(4. if cold else .045)
            while data:
                if not io_select.select([],[p.stdin],[],max(0.,deadline-time.monotonic()))[1]:raise TimeoutError
                data=data[os.write(p.stdin.fileno(),data):]
            buf=bytearray()
            while len(buf)<43524:
                if not io_select.select([p.stdout],[],[],max(0.,deadline-time.monotonic()))[0]:raise TimeoutError
                data=os.read(p.stdout.fileno(),43524-len(buf))
                if not data:raise EOFError
                buf.extend(data)
            return np.frombuffer(buf,np.float32)[:-1].reshape(68,160)
        except Exception:
            self.close();self.after=time.monotonic()+2.
            return None
