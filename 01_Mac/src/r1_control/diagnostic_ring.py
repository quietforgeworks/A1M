"""Bounded recorder of pre-send feedback and the corresponding command. No control outputs."""
from collections import deque
from itertools import islice
from time import monotonic_ns
class CycleRing:
    def __init__(self):
        self.data=deque(maxlen=2400)
        self.counter=0
        self.errors=0
    def record(self,send_time,snap,commands,mode,phase,pace=(None, 1.),start_time=None):
        try:
            self.counter+=1
            measured=tuple((f.stamp_ns,f.q,f.dq,f.tau,f.voltage,f.temp_driver,f.temp_winding,f.mode,f.error_code) for f in snap.arm)
            sent=tuple((c.q,c.dq,c.tau,c.kp,c.kd,c.mode) for c in commands)
            self.data.append((self.counter,send_time,monotonic_ns(),mode.value,phase.tag if phase else None,
                              phase.status if phase else None,measured,sent,pace,start_time))
        except Exception:
            self.errors+=1
    def recent(self, count):
        """Read a bounded suffix without copying the full diagnostic buffer."""
        try:
            return tuple(islice(reversed(self.data),count))
        except RuntimeError:
            # The controller appended during a read. The next publication
            # provides a new window without blocking the control thread.
            return ()

    def arm_pose_at(self, stamp_ns):
        """Estimate the pose at a host camera timestamp from the bounded log."""
        after=None
        for row in self.recent(48):
            if len(row[6])!=7:
                continue
            sampled_ns=int(row[9]*1_000_000_000) if row[9] is not None else row[2]
            angles=tuple(channel[1] for channel in row[6])
            if sampled_ns>stamp_ns:
                after=sampled_ns,angles
                continue
            if after is not None:
                next_ns,next_angles=after
                span=next_ns-sampled_ns
                if 0<span<=25_000_000 and max(abs(b-a) for a,b in zip(angles,next_angles))<=.04:
                    weight=(stamp_ns-sampled_ns)/span
                    return tuple(a+weight*(b-a) for a,b in zip(angles,next_angles))
                if next_ns-stamp_ns<stamp_ns-sampled_ns:
                    return next_angles if next_ns-stamp_ns<=40_000_000 else None
            return angles if stamp_ns-sampled_ns<=40_000_000 else None
        return after[1] if after is not None and after[0]-stamp_ns<=40_000_000 else None

    def read(self,since,limit):
        rows=list(self.data)
        cutoff = max(1,min(180,limit))
        selected = [row for row in rows if row[0] > since][:cutoff]
        return dict(version=1,errors=self.errors,first=rows[0][0] if rows else None,
                    next_seq=self.counter+1,measurement='stamp_ns q_rad dq_rad_s tau_nm V driver_C winding_C mode fault',
                    command='q_rad dq_rad_s tau_ff_nm kp kd mode',fields='seq send_s after_io_ns mode last_phase_tag status measured cmd',
                    rows=[row[:8] for row in selected],
                    cartesian_timing_fields='seq limiting_axis_zero_based pace_fraction tick_start_s',
                    cartesian_timing=[(row[0], *row[8], row[9]) for row in selected])
