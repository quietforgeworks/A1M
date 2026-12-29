"""Measure a free-space native response without an endpoint tracking contest.

Only calibration and XYZ measurement use this adapter. Neither the ordinary
movement API nor the insertion or gripper controller consumes 'sampled'.
"""
from collections import deque
import numpy as np
from .core import norm, rotation_error


class Measurement:
    def __init__(self, line):
        self.line = line
        self.native = bool(getattr(line,'fixed',False) or getattr(line.model, 'native_follow', False))
        self.brake = None
        self.elapsed = 0.
        self.rest = deque(maxlen=9)
        self.sampled = None

    def step(self, q, dq, dt):
        line = self.line
        if not self.native:
            return line.step(q, dq, dt)
        if self.sampled is not None:
            return 'sampled', self.brake.copy(), self.sampled.copy()
        if self.brake is None:
            state, ref, metrics = line.step(q, dq, dt)
            if ref is not None and state == 'settling':
                # Do not keep integrating endpoint error for several seconds
                # against stiction after delivering the measurement trajectory.
                self.brake = ref.copy()
            return state, ref, metrics
        if not np.isfinite([q,dq]).all():
            raise ValueError('标定反馈异常')
        line.model.check(q)
        self.elapsed += dt
        p, R, _ = line.model.fk(q)
        travel = p - line.p0
        progress = float(travel @ line.d)
        cross = float(norm(travel - progress*line.d))
        line.best_s = max(line.best_s,progress)
        line.reverse = max(line.reverse,line.best_s-progress)
        line.peak = max(line.peak,cross)
        height = float(travel @ line.model.normal)
        line.height_peak = max(line.height_peak,abs(height))
        error = float(norm(line.delta-travel))
        angle = float(np.rad2deg(norm(rotation_error(line.R0,R))))
        metrics = dict(line.last_metrics, progress_mm=progress, cross_mm=cross, peak_mm=line.peak,
                       reverse_mm=line.reverse, dz_mm=height, height_peak_mm=line.height_peak,
                       remaining_mm=error, angle_deg=angle, elapsed_s=line.elapsed+self.elapsed)
        # Finish with bounded deceleration. There are no new tracking targets,
        # pulse commands or changes of direction after the planned reference.
        qref, velocity, acceleration = self.brake
        if np.any(velocity):
            bound = line.tune.amax * dt
            change = np.clip(-velocity,-bound,bound)
            velocity += change
            qref += velocity * dt
            acceleration[:] = change / dt
            line.model.check(qref)
            self.rest.clear()
        else:
            acceleration.fill(0.)
            if max(abs(dq)) < .025:
                self.rest.append(p.copy())
            else:
                self.rest.clear()
            if (len(self.rest) == self.rest.maxlen and self.elapsed >= .12
                    and norm(np.ptp(self.rest,axis=0)) <= .12):
                # A sampled endpoint is not a passed test. Qualification uses
                # the full measured path and the real hold interval below.
                metrics['measured_endpoint'] = True
                metrics['within_target'] = bool(error <= min(.50,.5*line.length)
                                                 and line.peak <= .50 and progress > 0.)
                self.sampled = metrics.copy()
                return 'sampled', self.brake.copy(), metrics
        if self.elapsed > 2.:
            raise RuntimeError('参考轨迹结束后仍有运动，未将振荡或滑动计作停稳样本')
        return 'settling', self.brake.copy(), metrics
