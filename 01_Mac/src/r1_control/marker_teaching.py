"""Small calibrated vision templates from the fixed global-camera teaching view."""
from pathlib import Path
from functools import lru_cache

import cv2 as cv
import numpy as np


def match(gray, pattern, center, radius, minimum):
    h, w = pattern.shape
    u, v = np.rint(center).astype(int)
    x, y = max(0, u-w//2-radius), max(0, v-h//2-radius)
    region = gray[y:v+(h+1)//2+radius, x:u+(w+1)//2+radius]
    if min(region.shape) == 0 or region.shape[0] < h or region.shape[1] < w:
        raise ValueError("示教目标超出画面")
    matches = cv.matchTemplate(region, pattern, cv.TM_CCOEFF_NORMED)
    _, score, _, peak = cv.minMaxLoc(matches)
    if score < minimum:
        raise ValueError(f"示教目标被遮挡或外观变化，匹配分数 {score:.2f}")
    return np.array([x+peak[0]+w//2, y+peak[1]+h//2], dtype=float)


def circle_candidates(gray, polygon):
    """Detect each ink ring independently on the current A4 image."""
    vertex = np.rint(polygon).astype(np.int32)
    # A uint8 Gaussian with sigma 3 has finite support well inside 16 pixels.
    # Preserve the real frame border so the cropped result is pixel-identical.
    pad = 16
    x,y = np.maximum(vertex.min(axis=0)-pad,0)
    right,bottom = np.minimum(vertex.max(axis=0)+pad+1, [gray.shape[1],gray.shape[0]])
    gray = gray[y:bottom,x:right]
    mask = np.zeros_like(gray)
    cv.fillConvexPoly(mask, vertex-[x,y], 255)
    mask = cv.erode(mask, np.ones((5, 5), np.uint8))
    background = cv.GaussianBlur(gray, (0, 0), 3.)
    ink = cv.bitwise_and(cv.compare(cv.subtract(background,gray),7,cv.CMP_GT),mask)
    offset_x,offset_y=x,y
    contours, hierarchy = cv.findContours(ink, cv.RETR_CCOMP, cv.CHAIN_APPROX_SIMPLE)
    rings = []
    if hierarchy is not None:
        for i, contour in enumerate(contours):
            if hierarchy[0, i, 3] >= 0 or hierarchy[0, i, 2] < 0:
                continue
            child = contours[hierarchy[0, i, 2]]
            area = cv.contourArea(contour)
            if not 7 < area < 2600 or len(contour) < 5:
                continue
            world_contour = contour + np.array([offset_x,offset_y],dtype=contour.dtype)
            (u,v), (w,h), _ = cv.fitEllipse(world_contour)
            if not (3 <= min(w,h) <= max(w,h) <= 68 and max(w,h) < 2.35*min(w,h)):
                continue
            if cv.contourArea(child) < .12 * area or not .58 <= area/(np.pi*w*h*.25) <= 1.3:
                continue
            x, y, bw, bh = cv.boundingRect(contour)
            rings.append(((u, v), (x+offset_x, y+offset_y, x+bw+offset_x, y+bh+offset_y)))
    return sorted(rings, key=lambda item: item[0][0])


@lru_cache(maxsize=8)
def corner_templates(filename, mtime_ns, size):
    with np.load(filename, allow_pickle=False) as model:
        return model["corners"].astype(float), tuple(model[f"corner_{i}"] for i in range(4))


def single_sheet(frame, profile, *, need_four=True):
    filename = Path(profile["_profile_dir"]) / profile["template_model"]
    gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
    stamp=filename.stat()
    corner_ref, patches = corner_templates(filename,stamp.st_mtime_ns,stamp.st_size)
    seen = []
    indexes = []
    for idx, center in enumerate(corner_ref):
        try:
            seen.append(match(gray, patches[idx], center, 16, .62))
            indexes.append(idx)
        except ValueError:
            continue
    if len(seen) >= 3:
        affine, mask = cv.estimateAffinePartial2D(corner_ref[indexes], np.array(seen),
                                                  method=cv.RANSAC, ransacReprojThreshold=3.)
        if affine is None or np.count_nonzero(mask) < 3:
            raise ValueError("A4 纸角标与示教位置不一致")
        if not .90 <= np.linalg.norm(affine[:, 0]) <= 1.10:
            raise ValueError("A4 尺度超出示教范围")
        polygon = [(affine @ np.r_[corner_ref[i], 1.]).tolist() for i in (0, 1, 3, 2)]
    else:
        polygon = paper_outline(gray, corner_ref)
    rings = circle_candidates(gray, polygon)
    if need_four and len(rings) != 4:
        raise ValueError(f"A4 已独立识别 {len(rings)}/4 个闭合圈")
    groups = [rings[:(len(rings)+1)//2], rings[(len(rings)+1)//2:]]
    ordered = [sorted(group, key=lambda item: item[0][1]) for group in groups]
    result = {k: dict(centers_px=[point for point, _ in group], paper_z_mm=profile[k]["paper_z_mm"])
              for k, group in zip(("left", "right"), ordered)}
    result["paper_polygon_px"] = polygon
    result["circle_boxes_px"] = [box for group in ordered for _, box in group]
    return result


def paper_outline(gray, corner_ref):
    low = np.maximum(0, corner_ref.min(axis=0).astype(int)-32)
    high = np.minimum([640,480],corner_ref.max(axis=0).astype(int)+32)
    u,v = low
    edge = cv.Canny(cv.GaussianBlur(gray[v:high[1],u:high[0]], (5,5), 0), 14, 39)
    edge = cv.morphologyEx(edge, cv.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    contours = cv.findContours(edge, cv.RETR_LIST, cv.CHAIN_APPROX_SIMPLE)[0]
    reference_area = cv.contourArea(corner_ref[[0, 1, 3, 2]].astype(np.float32))
    options = []
    for contour in contours:
        polygon = cv.approxPolyDP(contour, .03*cv.arcLength(contour, True), True)
        area = cv.contourArea(polygon)
        if len(polygon) == 4 and cv.isContourConvex(polygon) and .64*reference_area < area < 1.31*reference_area:
            polygon = polygon[:, 0]+low
            options.append(polygon)
    if not options:
        raise ValueError("当前画面未可靠确认 A4 轮廓")
    return max(options, key=lambda item: cv.contourArea(np.asarray(item,np.float32))).tolist()
