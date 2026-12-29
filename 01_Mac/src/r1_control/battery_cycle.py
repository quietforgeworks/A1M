"""Stationary, outside-the-bin placement evidence for the continuous battery task."""
import numpy as np


PLACEMENT_SECONDS = 2.


def outside_bin(battery, box):
    angle = np.radians(box["angle"])
    axes = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    offset = (np.asarray(battery["center"]) - box["center"]) @ axes
    # Require the detected article's footprint to be clear of the rim footprint.
    return bool(np.any(np.abs(offset) > np.asarray(box["half"]) + max(battery["size"]) * .5))


class BatteryPlacement:
    def __init__(self, unconfirmed_source=None):
        self.source = None if unconfirmed_source is None else np.array(unconfirmed_source)
        self.previous = None
        self.anchor = None
        self.start_ns = None

    def observe(self, frame, battery, box):
        from scene_fusion import close_scene

        token = frame.generation, frame.seq, frame.ns
        if self.previous is not None and token[:2] == self.previous[:2]:
            return 0.
        continuous = (self.previous is not None and token[0] == self.previous[0]
                      and token[1] > self.previous[1] and 0 < token[2]-self.previous[2] <= 450_000_000)
        self.previous = token
        if not continuous:
            self.anchor = None
        if battery is None or box is None or not outside_bin(battery,box):
            self.anchor = None
            # A visible, classified article inside the bin proves the old
            # outside location is no longer occupied. A missing observation does not.
            if battery is not None and box is not None:
                self.source = None
            return 0.
        xy = np.asarray(battery["center"])
        if self.source is not None and np.linalg.norm(xy-self.source) <= max(battery["size"]):
            self.anchor = None
            return 0.
        if self.anchor is None or not close_scene((battery,box),self.anchor):
            self.anchor = (dict(battery,center=xy.copy()),dict(box,center=np.array(box["center"],copy=True)))
            self.start_ns = frame.ns
        return (frame.ns-self.start_ns)*1e-9
