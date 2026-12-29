"""Recover a visual dropout without regripping or replaying the last lift."""
from collections import deque
import numpy as np

def reacquire(job,goal,free):
    from .removal import time,loaded,separation,PullFault
    from .insertion_guard import _stationary
    job.status('正在恢复拔出视野','保持夹紧，重新核对套管、外缘和夹持反馈',.75)
    job.arm.poll()
    _,stopped,r=job.pose()
    origin=job.start
    expected=float((goal-origin.tool)@job.n)
    if not free and not 0.<expected<=15.+1.e-6:raise PullFault('离孔目标无效，保持夹持')
    rows=deque(maxlen=3)
    stamp=time.monotonic_ns()
    while True:
        job.arm.poll()
        state=job.arm.read()
        if job.effort.error or not loaded(state['gripper']):
            raise PullFault('夹持反馈不足，保持当前位置')
        if job.monitor is not None:job.monitor.check(time.monotonic())
        guard=getattr(job,'flow_watch',None)
        if guard is not None:guard.check(job)
        shot=job.tr.next_after(job.d.cam,stamp)
        if (not shot or not shot.live() or shot.cam is not job.d.cam or
                not stamp<shot.wrist.ns<=time.monotonic_ns()):
            rows.clear()
            continue
        stamp=shot.wrist.ns
        grip=job.arm.read()['gripper']
        if not loaded(grip):raise PullFault('夹持负载已改变，保持当前位置')
        if free:
            slip=job.slips.update(shot,grip)
            if slip.status in ('slip','lost'):raise PullFault('检测到明显滑移，保持当前位置')
            if (not shot.held or slip.status not in ('stable','shift')
                or job.exposure_pose(stamp,wait=True) is None):
                rows.clear();continue
            rows.append((stamp,slip))
        else:
            observation=job.reading(shot,wait=True)
            if observation is None:
                rows.clear();continue
            d=separation(origin,observation,job.n)
            if (not np.isfinite(list(d.values())).all() or
                abs(d['face_rise'])>.8 or d['face_move_mm']>2.5 or
                d['transverse_mm']>.85 or abs(d['slip_mm'])>.8 or
                not -.2<=d['travel']<=expected+.2 or
                d['relative_mm']<-.25):
                raise PullFault('充电器随动或夹持位置发生变化，保持当前位置')
            rows.append((stamp,observation.slip))
        if len(rows)<3 or stamp-rows[0][0]>=260_000_000:continue
        if (np.ptp([s.axial_mm for _,s in rows])>.15 or
            np.ptp([s.lateral_mm for _,s in rows])>.12 or
            max(abs(s.rotation_deg) for _,s in rows)>1.1):continue
        if not _stationary(job.arm.read()):continue
        _,p,m=job.pose()
        if np.linalg.norm(p-stopped)>.75 or np.linalg.norm(m-r)>.026:
            raise PullFault('停顿期间末端位置已改变，保持当前夹持')
        offset=goal-p
        remaining=float(offset@job.n)
        if np.linalg.norm(offset-remaining*job.n)>.85:
            raise PullFault('离孔方向变化，保持当前夹持')
        if job.monitor is not None:
            job.monitor.check(time.monotonic())
            buf=job.monitor.buffer
            if len(buf)<6 or max(abs(x[1]) for x in buf[-6:])>=.48:continue
        job.arm.poll()
        job.log('pull_view_restored',remaining_mm=remaining,free=free,stamp=stamp)
        return remaining>.2
