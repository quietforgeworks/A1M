"""Negative control for this recording. Omit candidates in the workpiece area only."""
from pathlib import Path
import json
import cv2 as cv
import numpy as np
from .vision import global_face,HousingTrack
from .tracking import Consensus
def run():
    base=Path(__file__).resolve().parents[4]
    v=cv.VideoCapture(str(base/'.build/全局.mp4'))
    ref=HousingTrack();tracked=Consensus(3,5)
    raw=locks=count=0
    for item in map(json.loads,(base/'.build/帧时间.jsonl').open()):
        v.grab()
        if not item['real']:continue
        count+=1
        g=v.retrieve()[1];ns=item['scene']
        p=global_face(g,exclude=lambda u,v:216<u<305 and 281<v<380)
        local=ref.measure(g,ns)
        point=tracked.add(local if local is not None else p,ns)
        raw+=int(p is not None)
        if point is not None:
            locks+=1
            if local is None or (p is not None and np.linalg.norm(p-local)<2):ref.lock(g,point,ns)
    print('frames',count,'single detections',raw,'confirmed clutter outputs',locks)
if __name__=='__main__':run()
