"""Global and wrist preview overlays for the paper-ring battery task."""

import cv2 as cv
import numpy as np

from perception import paper_battery

RING_COLOR = (145, 240, 100)
BATTERY_COLOR = (0, 215, 255)


def read_battery(image):
    try:
        return paper_battery(image)
    except (RuntimeError, ValueError, cv.error):
        return None


def paper_targets(rings, battery):
    def point(center, height, yaw):
        return dict(x=float(center[0]), y=float(center[1]), height=float(height), yaw=float(yaw))

    targets = dict(occupancy="unknown", plane=0.)
    if battery is not None:
        targets["battery"] = point(battery["center"], battery["z"], battery["angle"])
    return dict(targets=targets,markerTargets=dict(
        circles=[point(ring["center"], 0., 0.) for ring in rings],
        ringIds=[ring.get("ring_number",index) for index,ring in enumerate(rings,1)]))


def matching_paper_snapshot(frame,snapshot):
    if frame is None or snapshot is None:
        return None
    return snapshot if snapshot[0]==(frame.generation,frame.seq) else None


def draw_paper_targets(image,rings,battery):
    if not rings and battery is None:
        return image
    display = image.copy()
    for index,ring in enumerate(rings,1):
        outline=_pixel_geometry(ring.get("contour"))
        observed=_pixel_geometry(ring.get("observed_px"))
        if outline is None or observed is None:
            continue
        center=tuple(map(int,observed))
        cv.polylines(display,[outline],True,RING_COLOR,1,cv.LINE_AA)
        cv.drawMarker(display,center,RING_COLOR,cv.MARKER_CROSS,8,1,cv.LINE_AA)
        x,y=map(int,outline.min(axis=0))
        cv.putText(display,str(ring.get("ring_number",index)),(x,y-4),
                   cv.FONT_HERSHEY_SIMPLEX,.4,RING_COLOR,1,cv.LINE_AA)
    if battery is not None:
        x, y, w, h = map(int, battery["rect"])
        cv.rectangle(display, (x-4, y-10), (x+w+4, y+h+4), BATTERY_COLOR, 2)
        center = tuple(np.rint(battery["cap"]).astype(int))
        cv.drawMarker(display, center, BATTERY_COLOR, cv.MARKER_CROSS, 9, 1, cv.LINE_AA)
    return display


def _pixel_geometry(value):
    try:
        points = np.asarray(value, dtype=float)
    except (TypeError, ValueError, OverflowError):
        return None
    if points.size and np.isfinite(points).all() and np.max(np.abs(points)) <= 1_000_000:
        return np.rint(points).astype(np.int32)
    return None


def draw_paper_wrist(image, evidence):
    """Draw current, frame-matched observations in wrist image coordinates."""
    if not isinstance(evidence, dict) or not evidence or image.size == 0:
        return image
    height, width = image.shape[:2]
    region = (0, 0, width, height)

    def point(value):
        coord = _pixel_geometry(value)
        if coord is None or coord.shape != (2,):
            return None
        x, y = map(int, coord)
        return (x, y) if 0 <= x < width and 0 <= y < height else None

    def overlaps(left, top, right, bottom):
        return left < width and top < height and right >= 0 and bottom >= 0

    ring = _pixel_geometry(evidence.get("ring_outline"))
    bounds = None
    if ring is not None and ring.ndim == 2 and ring.shape[1] == 2 and len(ring) >= 2:
        left, top = map(int, ring.min(axis=0))
        right, bottom = map(int, ring.max(axis=0))
        if overlaps(left, top, right, bottom):
            bounds = (left, top, right, bottom)
    ring_center = point(evidence.get("ring_center"))
    foot = point(evidence.get("battery_bottom"))
    projected_foot = point(evidence.get("battery_on_paper"))

    battery = _pixel_geometry(evidence.get("battery_rect"))
    if battery is not None and battery.shape == (4,):
        x, y, w, h = map(int, battery)
        battery = (x, y, x+w, y+h) if w > 0 and h > 0 and overlaps(x, y, x+w, y+h) else None
    else:
        battery = None

    if bounds is None and ring_center is None and foot is None and battery is None:
        return image
    display = image.copy()
    shadow = (23, 29, 35)
    if bounds is not None:
        # Close the contour only when the detector witnessed a complete ring.
        closed = evidence.get("ring_outline_closed") is True
        cv.polylines(display, [ring], closed, shadow, 3, cv.LINE_AA)
        cv.polylines(display, [ring], closed, RING_COLOR, 1, cv.LINE_AA)
        left, top, right, bottom = bounds
        length = min(9, max(3, min(right-left, bottom-top)//4))
        for x, sx in ((left-3, 1), (right+3, -1)):
            for y, sy in ((top-3, 1), (bottom+3, -1)):
                for endpoint in ((x+sx*length, y), (x, y+sy*length)):
                    visible, start, end = cv.clipLine(region, (x, y), endpoint)
                    if visible:
                        cv.line(display, start, end, RING_COLOR, 1, cv.LINE_AA)
    if battery is not None:
        x0, y0, x1, y1 = battery
        cv.rectangle(display, (x0, y0), (x1, y1), shadow, 3, cv.LINE_AA)
        cv.rectangle(display, (x0, y0), (x1, y1), BATTERY_COLOR, 1, cv.LINE_AA)
    if ring_center is not None:
        cv.drawMarker(display, ring_center, shadow, cv.MARKER_CROSS, 11, 3, cv.LINE_AA)
        cv.drawMarker(display, ring_center, RING_COLOR, cv.MARKER_CROSS, 11, 1, cv.LINE_AA)
    if foot is not None:
        cv.drawMarker(display, foot, shadow, cv.MARKER_DIAMOND, 9, 3, cv.LINE_AA)
        cv.drawMarker(display, foot, BATTERY_COLOR, cv.MARKER_DIAMOND, 9, 1, cv.LINE_AA)

    number = evidence.get("ring_number")
    numbered = not isinstance(number, bool) and isinstance(number, (int, np.integer)) and 1 <= number <= 6
    if numbered and (bounds is not None or ring_center is not None):
        x, y = (bounds[2], bounds[1]) if bounds is not None else ring_center
        origin = (max(0, min(x+5, width-14)), max(12, min(y+2, height-3)))
        cv.putText(display, str(int(number)), origin, cv.FONT_HERSHEY_SIMPLEX, .42, shadow, 3, cv.LINE_AA)
        cv.putText(display, str(int(number)), origin, cv.FONT_HERSHEY_SIMPLEX, .42, RING_COLOR, 1, cv.LINE_AA)
    if projected_foot is not None and ring_center is not None:
        cv.arrowedLine(display,projected_foot,ring_center,shadow,3,cv.LINE_AA,tipLength=.25)
        cv.arrowedLine(display,projected_foot,ring_center,BATTERY_COLOR,1,cv.LINE_AA,tipLength=.25)
        cv.circle(display,projected_foot,3,BATTERY_COLOR,1,cv.LINE_AA)
    return display
