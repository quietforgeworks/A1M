"""Marker preview. Annotations are painted only onto copies of current RGB."""
import base64
import time

import cv2 as cv
import numpy as np

from .camera_calibration import load
from .marker_teaching import single_sheet
from .marker_vision import marker_from_global


class PreviewCache:
    def __init__(self):
        self.global_frame = None
        self.global_key = None
        self.global_result = None


def compose(global_frame, wrist_frame, global_note, wrist_note, profile, wrist_overlay=None, *, show_marker=True, cache=None, show_layout=False, park=None):
    begin = time.monotonic()
    result = dict(frames=True, sceneNote=global_note, wristNote=wrist_note)
    values = {}
    key = (show_marker,show_layout,park if show_layout else None)
    if (global_frame is not None and cache is not None
            and cache.global_frame is global_frame and cache.global_key == key):
        result.update(cache.global_result)
    elif global_frame is not None:
        raw = global_frame.image
        canvas = raw.copy()
        cal = load()
        layout=None
        rod=None
        def detection(pixel, z=0):
            x, y, _ = cal.pixel_to_legacy_plane_m(pixel, z_m=z/1000)*1000
            return dict(x=x, y=y, height=z, yaw=0)
        try:
            layout = single_sheet(raw, profile, need_four=False)
            polygon = np.rint(layout["paper_polygon_px"]).astype(np.int32)
            cv.polylines(canvas, [polygon], True, (255, 215, 62), 2, cv.LINE_AA)
            values["paper"] = detection(polygon.mean(axis=0))
            values["circles"] = []
            for number, (left, top, right, bottom) in enumerate(layout["circle_boxes_px"], 1):
                cv.rectangle(canvas, (left-2, top-2), (right+2, bottom+2), (70, 235, 155), 1, cv.LINE_AA)
                cv.putText(canvas, str(number), (right+4, bottom+1), cv.FONT_HERSHEY_SIMPLEX,
                           .36, (70, 235, 155), 1, cv.LINE_AA)
                values["circles"].append(detection([(left+right)/2, (top+bottom)/2]))
        except ValueError:
            pass
        if show_marker:
            try:
                rod = marker_from_global(raw, profile)
                ends = np.array([rod["tip_px"], rod["rear_px"]])
                rect = np.vstack((ends.min(axis=0)-4, ends.max(axis=0)+4)).astype(int)
                if "marker_polygon_px" in rod:
                    polygon=np.rint(rod["marker_polygon_px"]).astype(np.int32)
                    cv.polylines(canvas,[polygon],True,(60,202,255),2,cv.LINE_AA)
                else:
                    cv.rectangle(canvas, tuple(rect[0]), tuple(rect[1]), (60, 202, 255), 2, cv.LINE_AA)
                values["marker"] = detection(ends.mean(axis=0), profile["marker_axis_z_mm"])
            except ValueError:
                pass
        if show_layout:
            from .marker_layout_overlay import draw_marker_layout
            result["layoutNote"]=draw_marker_layout(canvas,layout,rod,park)
        result.update(sequence=global_frame.seq, scene=encode(canvas), markerTargets=values,
                      sceneNote="记号笔 · A4 · 纸圈")
        if cache is not None:
            cache.global_frame = global_frame
            cache.global_key = key
            cache.global_result = {field:result[field] for field in ("sequence","scene","markerTargets","sceneNote","layoutNote") if field in result}
    if wrist_frame is not None:
        if wrist_overlay is not None and time.monotonic() - wrist_overlay[0] < .25:
            _, canvas, note = wrist_overlay
            result.update(wrist=encode(canvas), wristNote=note)
        else:
            result.update(wrist=encode(wrist_frame.image), wristNote="腕部 · 记号笔 / 纸圈")
    result["visionMs"] = 1000*(time.monotonic()-begin)
    return result


def encode(frame):
    ok, data = cv.imencode(".jpg", frame, [cv.IMWRITE_JPEG_QUALITY, 82])
    if not ok:
        raise ValueError("预览编码失败")
    return base64.b64encode(data).decode()
