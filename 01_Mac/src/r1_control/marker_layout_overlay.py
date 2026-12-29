"""Marker-only overlays from conditional, single-segment offline previews."""
from functools import lru_cache
from pathlib import Path
import json

import numpy as np

from .battery_layout_overlay import draw_centers
from .camera_calibration import load

MAP=Path(__file__).resolve().parents[3]/"记号笔摆放核验"/"摆放验证.json"


@lru_cache(maxsize=1)
def _layout():
    with MAP.open(encoding="utf-8") as handle:
        result=json.load(handle)
    return result,load()


def _tiles(rows,fixed,which,allowed,yaw=None,accepted=None):
    fixed=np.asarray(fixed,float)
    groups={}
    for row in rows:
        key="paper_xy" if which=="pen" else "pen_xy"
        angle=row["paper_yaw_deg"] if which=="pen" else None
        identity=(row["reference"],*row[key],angle)
        if row["reference"] not in allowed:
            continue
        groups.setdefault(identity,[]).append(row)
    matches=[]
    for key, group in groups.items():
        d=float(np.linalg.norm(np.asarray(key[1:3])-fixed))
        a=0. if yaw is None else abs((yaw-key[-1]+90.)%180.-90.)
        if d<=11. and a<=7.:
            matches.append((d/11.+a/7.,key,group))
    if not matches:
        return []
    group=min(matches,key=lambda item:item[0])[2]
    return sorted({tuple(row[f"{which}_xy"]) for row in group if row["status"] in accepted})


def draw_marker_layout(canvas,paper,rod,park=None):
    try:
        atlas,cal=_layout()
    except (OSError,ValueError,KeyError):
        return "记号笔摆放边界暂不可用"
    if park is None:
        allowed={ref["id"] for ref in atlas["references"]}
    else:
        q=np.asarray(park)
        if q.shape!=(7,) or not np.isfinite(q).all():
            return "记号笔摆放图待实测起姿"
        allowed={ref["id"] for ref in atlas["references"] if np.max(np.abs(q-ref["park"]))<=6.}
    if not allowed:
        return "当前起姿与记号笔预检参考不符"
    # Draw solid proof for completed sequences. Draw observation-only
    # rectangles separately, without suggesting that a paper touch is valid.
    full={"verified","tilted_verified"}
    observation={"observation_verified"}
    rows=atlas["samples"]
    pen_full=paper_full=pen_obs=paper_obs=[]
    if paper is not None:
        corners=1000*np.array([cal.pixel_to_legacy_plane_m(p)[:2] for p in paper["paper_polygon_px"]])
        azimuth=np.degrees(np.arctan2(*((corners[1]-corners[0])[::-1])))
        center=corners.mean(axis=0)
        pen_full=_tiles(rows,center,"pen",allowed,azimuth,full)
        pen_obs=_tiles(rows,center,"pen",allowed,azimuth,observation)
    if rod is not None:
        xy=1000*cal.pixel_to_legacy_plane_m(rod["tip_px"])[:2]
        paper_full=_tiles(rows,xy,"paper",allowed,accepted=full)
        paper_obs=_tiles(rows,xy,"paper",allowed,accepted=observation)
    grid=atlas["grid_mm"]
    project=cal.project_legacy_world_m
    draw_centers(canvas,pen_obs,(121,153,194),grid,project)
    draw_centers(canvas,paper_obs,(178,156,112),grid,project)
    draw_centers(canvas,pen_full,(83,198,255),grid,project)
    draw_centers(canvas,paper_full,(224,218,75),grid,project)
    if not (pen_full or paper_full or pen_obs or paper_obs):
        return "当前笔和纸位置未命中已验样点"
    if not (pen_full or paper_full):
        return f"仅观察和归位 · 笔 {len(pen_obs)} 点 · 纸 {len(paper_obs)} 点"
    return f"完整 · 笔 {len(pen_full)} 点 · 纸 {len(paper_full)} 点"
