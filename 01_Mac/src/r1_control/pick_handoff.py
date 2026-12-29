"""Existing wrist measurements associated with live, stationary feedback."""

from collections import deque
from concurrent.futures import ThreadPoolExecutor
import time

import cv2
import numpy as np


def sample(state):
    joints = state["joints"]
    return (time.monotonic_ns(), np.asarray([j["q_rad"] for j in joints]),
            np.asarray([j["q_cmd_deg"] for j in joints]),
            np.asarray([j["stamp_ns"] for j in joints]),
            max(abs(j["dq_rad_s"]) for j in joints))


class WristLookahead:
    def __init__(self, kind, detect, still_speed):
        self.kind = kind
        self.detect = detect
        self.still_speed = still_speed
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="r1-pick-wrist")
        self.states = deque(maxlen=12)
        self.frames = deque(maxlen=8)
        self.seq = -1
        self.pending = None
        self.generation = 0

    def reset(self):
        self.states.clear()
        self.frames.clear()
        self.generation += 1

    def collect(self):
        if self.pending is None or not self.pending[0].done():
            return
        future, generation, frame = self.pending
        self.pending = None
        try:
            detection = future.result()
        except (RuntimeError, ValueError, cv2.error):
            detection = None
        if generation == self.generation:
            self.frames.append((frame, detection))

    def offer(self, frame, state):
        self.collect()
        self.states.append((sample(state), state))
        if frame is not None and frame.seq > self.seq and self.pending is None:
            self.seq = frame.seq
            self.pending = self.executor.submit(self.detect, frame.image), self.generation, frame

    def evidence(self, current, convert):
        self.collect()
        anchor = sample(current)
        result = []
        states = list(self.states) + [(anchor, current)]
        for frame, detected in self.frames:
            received = getattr(frame, "received_ns", None)
            if detected is None or received is None or not 0 <= frame.age <= .42:
                result.clear()
                continue
            start = next((i for i in reversed(range(len(states))) if states[i][0][0] <= frame.ns), None)
            end = next((i for i, (s, _) in enumerate(states) if s[0] >= received), None)
            if start is None or end is None or start >= end:
                continue
            before, a = states[start]
            after, b = states[end]
            bracket = [s for s, _ in states[start:end + 1]]
            if (max(y[0] - x[0] for x, y in zip(bracket, bracket[1:])) > 140_000_000
                    or not np.all(after[3] > before[3])
                    or max(s[4] for s in (*bracket, anchor)) > self.still_speed
                    or any(np.max(np.abs(np.degrees(s[1] - before[1]))) >= .12 for s in bracket)
                    or np.max(np.abs(np.degrees(anchor[1] - after[1]))) >= .19
                    or any(np.max(np.abs(anchor[2] - s[2])) >= .02 for s in bracket)
                    or max(abs(current["gripper"]["opening"] - state["gripper"]["opening"])
                           for state in (a, b)) >= .015):
                continue
            try:
                result.append((b, None, frame, convert(b, frame.image, detected)))
            except (RuntimeError, ValueError, cv2.error):
                result.clear()
        return result[-3:] if len(result) >= 3 else []

    def close(self):
        self.executor.shutdown(wait=False, cancel_futures=True)
