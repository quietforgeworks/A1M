"""Replay visual seating evidence on recorded frames without starting any hardware."""
from pathlib import Path
import json,csv
import cv2 as cv
from .vision import Face
from .edge import visible_edge,marks
from .seating import contact,SeatHistory

def check(base,prefix):
    folder=base/'.build'
    v=cv.VideoCapture(str(folder/(prefix+'腕部.mp4')))
    if not v.isOpened():raise FileNotFoundError(prefix)
    history=SeatHistory()
    total=0;found=[]
    for item in map(json.loads,(folder/(prefix+'帧时间.jsonl')).open()):
        i=item['frame']
        v.grab()
        if not item['real']:continue
        image=v.retrieve()[1]
        if image.shape[:2]!=(1080,1920):continue
        crop=cv.cvtColor(image[445:860,630:1240],cv.COLOR_BGR2GRAY)
        dots=marks(crop)+[630,445]
        f=visible_edge(image,dots,None,Face)
        history.add(contact(image,f.edge,item['wrist']) if f else None)
        total+=1
        if history.confirmed():found.append(i)
    v.release()
    return [prefix or '0955',total,len(found),found[0] if found else None,found[-1] if found else None]

if __name__=='__main__':
    base=Path(__file__).resolve().parents[4]
    with (base/'就位判据回放.csv').open('w') as f:
        writer=csv.writer(f);writer.writerow(['片段','真实帧位','满足三帧判据的帧位','首次','末次'])
        for prefix in ['', '1013_', 'extra_', 'final_']:
            result=check(base,prefix)
            writer.writerow(result)
            print(result)
