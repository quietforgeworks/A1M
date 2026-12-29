"""Bounded numeric workers per job. Only immutable snapshots cross the pipe."""
import os, time, multiprocessing, subprocess, sys
from concurrent.futures import ProcessPoolExecutor,wait
from dataclasses import replace
from types import SimpleNamespace as S
import numpy as np

def warm():return os.getpid()

def initialize():
    global kin
    os.environ['R1_SIM_ONLY']='1'
    import cv2
    cv2.setNumThreads(1)
    from .auto_pick_native import legacy,load_config,ROOT
    from .kinematics import ArmKinematics
    legacy()
    kin=ArmKinematics.from_config(load_config(ROOT/'config/profile.yaml').get_arm('arm3'))


def prepare_transfer(points, task, floor):
    """Check the unchanged portion of the RGB transfer during the lift."""
    from .cartesian_trajectory import CartesianTrajectory
    from .cartesian_pacing import CheckedPath
    from .legacy_cart_motion import CartesianMotion

    m = CartesianMotion.__new__(CartesianMotion)
    m.kin = kin
    m.arm = S(config=S(workspace_min_z_m=floor), mock=False)
    m.poll = lambda: None
    it = iter(points)
    checked = CheckedPath(kin, lambda _: next(it))
    route=CartesianTrajectory.build(points,points[0],points[0],1.,np.ones(7),
                                    jerk_continuous=task.box.get("paper_ring",False))
    validate = m._path_validator("transfer", "transfer", checked, task, task, 0., None)
    for trace in route.validation_paths():
        m._validate_trajectory(trace, validate)
    return True


def prepare_paper_delivery(task, ring, start, aim):
    from geometry import battery_transfer_candidates
    candidate=next(battery_transfer_candidates(task,ring,start,destination_xy=aim),None)
    if candidate is None:
        return None
    points=np.asarray([candidate.carry(u) for u in np.linspace(0.,1.,81)])
    return points,candidate.details


def prepare_descent(points, task):
    from geometry import verify_segment
    it = iter(points)
    verify_segment(lambda _: next(it), task.opened * 81 + 1.6, task.env, "接近中预检下探",
                   task=task, minimum=0., allow_target=True, count=len(points))
    return True


def calculate_detour(points, offset):
    from .cartesian_trajectory import detour_points
    try:
        return detour_points(points, *offset)
    except (ValueError, RuntimeError, np.linalg.LinAlgError):
        return None

def compute(label,native,points,samples,origin,task,loaded,opening,cloud,rate,peak,
            deadline,thresholds,live,kind,feed,floor,hints,limits):
    from .legacy_cart_motion import CartesianMotion,CheckedPath
    from .protection import limits as current
    current.update(limits)
    m=CartesianMotion.__new__(CartesianMotion)
    m.kin=kin;m.arm=S(config=S(workspace_min_z_m=floor),mock=False)
    m.kind=kind;m.feed=feed;m.hints=hints;m.poll=lambda:None
    notes=[]
    m.log=S(note=lambda event,**data:notes.append((event,data)))
    it=iter(points)
    checked=CheckedPath(kin,lambda _:next(it))
    legs,v=m._plan(label,native,samples.__getitem__,checked,origin,task,task if loaded else None,
                 opening,cloud,rate,peak,deadline,thresholds,live)
    return legs,v,m.hints,notes

def evaluate_detour(points, offset, label, native, task, loaded, opening, cloud,
                    measured, command, peak, thresholds, feed, floor,
                    drop_position, simple_descent):
    from .cartesian_pacing import CannotRoute, CheckedPath
    from .legacy_cart_motion import CartesianMotion

    detour = calculate_detour(points, offset)
    if detour is None:
        return None
    m = CartesianMotion.__new__(CartesianMotion)
    m.kin = kin
    m.feed = feed
    m.paper_drop_position_mm = drop_position
    m.paper_simple_descent = simple_descent
    m.arm = S(config=S(workspace_min_z_m=floor), mock=False)
    m.poll = lambda: None
    it = iter(points)
    checked = CheckedPath(kin, lambda _: next(it))
    try:
        route, criteria = m._continuous_plan(label, native, checked, detour, task,
            task if loaded else None, opening, cloud, measured, command, peak, thresholds)
    except CannotRoute:
        return None
    return route, criteria, detour


def compute_continuous(label, native, points, task, loaded, opening, cloud,
                       measured, command, peak, thresholds, feed, floor, prechecked,
                       has_transition, drop_position, simple_descent):
    from .cartesian_pacing import CheckedPath
    from .legacy_cart_motion import CartesianMotion

    motion = CartesianMotion.__new__(CartesianMotion)
    motion.kin = kin
    motion.feed = feed
    motion.arm = S(config=S(workspace_min_z_m=floor), mock=False)
    motion.poll = lambda: None
    motion.paper_drop_position_mm = drop_position
    motion.paper_simple_descent = simple_descent
    iterator = iter(points)
    checked = CheckedPath(kin, lambda _: next(iterator))
    checked.has_transition = has_transition
    return motion._continuous_plan(label, native, checked, points, task,
                                   task if loaded else None, opening, cloud, measured,
                                   command, peak, thresholds, prechecked=prechecked)


class Planner:
    def __init__(self, *, max_workers=8):
        cores = os.cpu_count() or 2
        if sys.platform == "darwin":
            try:
                cores = int(subprocess.check_output(
                    ["/usr/sbin/sysctl", "-n", "hw.perflevel0.physicalcpu"], stderr=subprocess.DEVNULL
                ))
            except (OSError, ValueError, subprocess.SubprocessError):
                pass
        # Reserve cores for the bus loop, capture and UI. Independent
        # candidates share this pool, with one numeric thread per process.
        self.width = min(max_workers, max(1, cores - 2))
        self.pool=ProcessPoolExecutor(self.width,mp_context=multiprocessing.get_context('spawn'),initializer=initialize)
        for _ in range(self.width):self.pool.submit(warm)
    def groups(self,fn,items,poll,deadline):
        # A bounded queue avoids saturating the servo host. Consume in reference order.
        from collections import deque
        pending=deque()
        it=iter(items)
        try:
            while True:
                while len(pending)<self.width:
                    item=next(it,None)
                    if item is None:break
                    poll()
                    pending.append(self.pool.submit(fn,*item))
                if not pending:return
                f=pending[0]
                while not wait([f],timeout=.025).done:
                    poll()
                    if time.monotonic()>=deadline:return
                poll()
                yield pending.popleft().result()
        finally:
            for f in pending:f.cancel()
    def close(self):
        self.pool.shutdown(wait=False,cancel_futures=True)
    def prefetch_transfer(self, points, task, floor):
        model = replace(task, approach=None, descend=None, lift=None, carry=None, retreat=None, details={})
        return self.pool.submit(prepare_transfer, points, model, floor)
    def prefetch_paper_delivery(self, task, ring, start, aim):
        model=replace(task,approach=None,descend=None,lift=None,carry=None,retreat=None,details={})
        return self.pool.submit(prepare_paper_delivery,model,ring,start,aim)

    def prefetch_descent(self, task):
        model = replace(task, approach=None, descend=None, lift=None, carry=None, retreat=None, details={})
        points = [task.descend(u) for u in np.linspace(0., 1., 81)]
        return self.pool.submit(prepare_descent, points, model)
    def detours(self, motion, points, offsets, label, native, task, load, opening,
                cloud, measured, command, peak, thresholds):
        model = replace(task, approach=None, descend=None, lift=None, carry=None, retreat=None, details={})
        args = ((points, offset, label, native, model, load is not None, opening, cloud,
                 measured, command, peak, thresholds, motion.feed, motion.arm.config.workspace_min_z_m,
                 getattr(motion,"paper_drop_position_mm",None),
                 getattr(motion,"paper_simple_descent",False))
                for offset in offsets)
        return self.groups(evaluate_detour, args, motion.poll, time.monotonic() + 3.)

    def continuous(self, motion, label, native, points, task, loaded, opening, cloud,
                   measured, command, peak, thresholds, *, prechecked=False, has_transition=False):
        from .cartesian_pacing import CannotRoute
        model = replace(task, approach=None, descend=None, lift=None, carry=None,
                        retreat=None, details={})
        future = self.pool.submit(compute_continuous, label, native, points, model,
                                  loaded, opening, cloud, measured, command, peak, thresholds,
                                  motion.feed, motion.arm.config.workspace_min_z_m, prechecked, has_transition,
                                  getattr(motion,"paper_drop_position_mm",None),
                                  getattr(motion,"paper_simple_descent",False))
        end = time.monotonic() + 15.
        try:
            while not wait([future], timeout=.025).done:
                motion.poll()
                if time.monotonic() > end:
                    raise CannotRoute("四环连续路径预演超时，保持当前状态")
            motion.poll()
            return future.result()
        finally:
            future.cancel()

    def solve(self,m,label,native,path,checked,origin,task,load,opening,cloud,rate,peak,deadline,thresholds,live):
        from .protection import limits
        from .cartesian_pacing import CannotRoute
        m.poll()
        # These are exactly the outer candidate fractions consumed by
        # automatic_plan and paced_plan. Unknown samples fail closed.
        samples={u:np.asarray(path(u),float) for u in (.1,.15,.25,.3,.33,.4,.5,.6,.67,.7,.75,.85,1.)}
        model=replace(task,approach=None,descend=None,lift=None,carry=None,retreat=None,details={})
        f=self.pool.submit(compute,label,native,checked.q,samples,origin,model,load is not None,
            opening,cloud,rate,peak,deadline,thresholds,live,m.kind,m.feed,m.arm.config.workspace_min_z_m,
            dict(m.hints),dict(limits))
        end=time.monotonic()+max(30.,deadline)
        while not wait([f],timeout=.035).done:
            m.poll()
            if time.monotonic()>end:raise CannotRoute("计算超时，未下发")
        m.poll()
        legs,v,hints,notes=f.result()
        if not 1<=len(legs)<=3 or not np.array_equal(legs[-1][0],samples[1.]):raise CannotRoute("计算结果与终点不一致")
        m.hints=hints
        for event,data in notes:m.log.note(event,isolated=True,**data)
        return legs,v
