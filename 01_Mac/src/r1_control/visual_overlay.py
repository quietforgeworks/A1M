"""Display only. The control path and AI always receive original pixels."""
import time,base64
import cv2 as cv
import numpy as np
from wrist import cap,cap_observation,local_patch
from jaw_image import aperture
from perception import small

def jpeg(im):
    return base64.b64encode(cv.imencode(".jpg",im,[cv.IMWRITE_JPEG_QUALITY,80])[1]).decode()

def render(a,b,history,scene_note="",wrist_note="", *, layout=False, park=None):
    info=dict(frames=True,sceneNote=scene_note,wristNote=wrist_note)
    if b:
        w=b.image.copy()
        jaw=aperture(w)
        if jaw:
            x=int(round(jaw["center_px"]))
            cv.line(w,(x,12),(x,195),(245,215,48),1,cv.LINE_AA)
        try:
            try:r=cap_observation(b.image)
            except RuntimeError:
                try:
                    cx,cy,width,height,_=local_patch(b.image)
                    r=dict(uv=[cx,cy],dia=(width+height)/2,stage="position_only")
                except RuntimeError:r=dict(cap(b.image,False),stage="far")
            x,y=np.rint(r["uv"]).astype(int)
            cv.circle(w,(x,y),int(r["dia"]/2+4),(0,220,255),2,cv.LINE_AA)
            cv.drawMarker(w,(x,y),(0,220,255),cv.MARKER_CROSS,10,1)
            note=dict(position_only="电池已定位",far="悬停端帽",offset_open="端帽边缘超出两指",aligned_open="图像对准",between_fingers="指间端帽",
                      partial_reobserve="局部弧线 · 待复核",reobserve="待重新观察")[r["stage"]]
            if jaw:note+=f" · 横向 {r['uv'][0]-jaw['center_px']:+.1f} px"
        except (ValueError,RuntimeError,cv.error):
            note="电池位置待复核" if jaw else "夹指内缘未确认"
        info.update(wrist=jpeg(w),wristNote=note)
    if a:
        ts=time.monotonic()
        display=a.image.copy()
        boxes=dict(occupancy="unknown",plane=0.)
        try:
            s=history.read(a)
            boxes['occupancy']=s.occupancy
            if layout:
                from .battery_layout_overlay import draw_layout
                info["layoutNote"]=draw_layout(display,s,park)
            # Display-only amber outline. Never add it to current targets.
            previous=getattr(history,'display_rim',None)
            if s.box is not None and hasattr(a,'ns'):
                history.display_rim=(a.ns,getattr(a,'generation',None),np.rint(s.box['marker_px']).astype('i'))
            elif previous is not None and getattr(a,'generation',None)==previous[1] and 0<a.ns-previous[0]<350000000:
                cv.polylines(display,[previous[2]],True,(0,175,245),1)
            for k in ("battery","roll","box"):
                obj=getattr(s,k)
                if obj is not None:
                    xy=np.asarray(obj["center"],float)
                    if hasattr(a,"ns"):
                        key="display_xy_"+k
                        prev=getattr(history,key,None)
                        if prev and 0<a.ns-prev[0]<350000000 and np.linalg.norm(xy-prev[1])<=2.:
                            xy=prev[1]
                        setattr(history,key,(a.ns,xy.copy()))
                    boxes[k]=dict(x=float(xy[0]),y=float(xy[1]),height=float(obj["z"]),yaw=float(obj["angle"]))
                    if k=="box":
                        rim=np.rint(obj["marker_px"]).astype("i")
                        inferred=obj.get("marker_inferred")
                        cv.polylines(display,[rim],True,(90,240,150) if inferred is None else (0,175,245),2)
                        if inferred is not None:
                            cv.drawMarker(display,tuple(rim[inferred]),(0,175,245),cv.MARKER_CROSS,9,1)
                    else:
                        x,y,w,h=map(int,obj['rect'])
                        cv.rectangle(display,(x-4,y-(10 if k=='battery' else 4)),(x+w+4,y+h+4),
                                     (0,215,255) if k=="battery" else (255,195,30),2)
            info["visionNote"]="  ".join(msg for val,msg in [
                (not s.battery,"电池未检出"),(not s.box,"桶口待复核"),
                (s.box is not None and s.box.get("marker_inferred") is not None,"桶口 · 三角标与可见桶沿"),
            ] if val)
            info["sceneNote"]=("纯 RGB · 无深度 · #" if a.meta.get("rgb_only") else "全局 RGB-D · #")+str(a.seq)
        except (RuntimeError,ValueError,cv.error) as exc:
            info["visionNote"]="深度或定位未确认"
            info["sceneNote"]=str(exc)
            try:o=small(a.image)
            except (RuntimeError,ValueError,cv.error):o=None
            if o:
                x,y,w,h=o["rect"]
                cv.rectangle(display,(x-4,y-10),(x+w+4,y+h+4),(0,215,255),1)
                info["visionNote"]="电池仅 RGB 候选 · 深度未确认"
        info.update(scene=jpeg(display),sequence=a.seq,coverage=a.meta["valid_fraction"],targets=boxes,visionMs=1000*(time.monotonic()-ts))
    return info

_history=None
def preview(frame,wrist,scene_note,wrist_note,session,layout=False,park=None):
    global _history
    from perception import RimHistory
    if _history is None or _history[0]!=session:_history=(session,RimHistory())
    return render(frame,wrist,_history[1],scene_note,wrist_note,layout=layout,park=park)
