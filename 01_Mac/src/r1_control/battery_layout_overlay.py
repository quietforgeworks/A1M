"""Display-only map of paired battery and bin center placement samples."""
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
import json

import cv2 as cv
import numpy as np

from .camera_calibration import load

MAP = Path(__file__).resolve().parents[3] / "电池摆放核验" / "摆放验证.json"
BATTERY_COLOR = (52,190,255)
BIN_COLOR = (237,231,76)


@lru_cache(maxsize=1)
def _layout():
    with MAP.open(encoding="utf-8") as handle:
        data=json.load(handle)
    if data.get("schema")!=1:
        raise ValueError("摆放图版本无效")
    refs={row["id"]:np.asarray(row["park"]) for row in data["references"]}
    rows=[row for row in data["samples"] if row["status"]=="verified"]
    return refs,rows,data["grid_mm"],load()


def candidate_centers(rows, fixed_pose, *, placement, allowed_refs):
    """Match one nearest counterpart pose. Never union two different bin yaws."""
    is_battery = placement=="battery"
    fixed_key="box_xy" if is_battery else "battery_xy"
    moving_key="battery_xy" if is_battery else "box_xy"
    groups=defaultdict(list)
    for row in rows:
        if row["reference"] not in allowed_refs:
            continue
        angle=float(row["box_yaw_deg"]) if is_battery else None
        key=(row["reference"],*row[fixed_key],angle)
        groups[key].append(row)
    if not groups:
        return []
    observed=np.asarray(fixed_pose["center"],dtype=float)
    choices=[]
    for key, group in groups.items():
        distance=float(np.linalg.norm(np.asarray(key[1:3])-observed))
        if distance>12.:
            continue
        angular=0.
        if is_battery:
            # A rectangular rim is the same pose after rotating 180°.
            angular=abs((key[-1]-float(fixed_pose["angle"])+90.)%180.-90.)
            if angular>8.:
                continue
        choices.append((distance/12.+angular/8.,key,group))
    if not choices:
        return []
    _,_,picked=min(choices,key=lambda item:item[0])
    return sorted({tuple(row[moving_key]) for row in picked})


def draw_centers(canvas, centers, color, grid, projector):
    mask=np.zeros(canvas.shape[:2],dtype=np.uint8)
    # Each sampled center gets its own small cell. Adjacent accepted samples
    # can share an outline, while rejected or untested cells stay unfilled.
    half=grid*.5
    square=np.array([[-half,-half],[half,-half],[half,half],[-half,half]])
    for center in centers:
        polygon=np.array([projector([xx/1000,yy/1000,0.]) for xx,yy in square+center])
        cv.fillConvexPoly(mask,np.rint(polygon).astype(np.int32),255)
    if not np.any(mask):
        return
    overlay=np.full_like(canvas,color)
    mixed=cv.addWeighted(canvas,.86,overlay,.14,0)
    cv.copyTo(mixed,mask,canvas)
    contours=cv.findContours(mask,cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)[0]
    cv.drawContours(canvas,contours,-1,color,2,cv.LINE_AA)
    for xy in centers:
        center=tuple(np.rint(projector([xy[0]/1000,xy[1]/1000,0.])).astype(int))
        cv.drawMarker(canvas,center,color,cv.MARKER_CROSS,8,1,cv.LINE_AA)


def draw_layout(canvas, scene, park=None):
    try:
        refs,rows,grid,cal=_layout()
    except (OSError,ValueError,KeyError):
        return "摆放边界暂不可用"
    if park is not None:
        current=np.asarray(park,dtype=float)
        if current.shape!=(7,) or not np.isfinite(current).all():
            return "摆放边界待本次起姿确认"
        allowed={name for name,pose in refs.items() if np.max(np.abs(current-pose))<=6.}
        if not allowed:
            return "本次起姿与摆放图参考不符"
    else:
        allowed=set(refs)
    pickups=candidate_centers(rows,scene.box,placement="battery",allowed_refs=allowed) if scene.box is not None else []
    drops=candidate_centers(rows,scene.battery,placement="box",allowed_refs=allowed) if scene.battery is not None else []
    project=cal.project_legacy_world_m
    draw_centers(canvas,pickups,BATTERY_COLOR,grid,project)
    draw_centers(canvas,drops,BIN_COLOR,grid,project)
    if not pickups and not drops:
        return "当前位置或桶角未命中已验样点"
    label=f"电池中心 {len(pickups)} 点 · 桶中心 {len(drops)} 点"
    return label if park is not None else label+" · 参考起姿"
