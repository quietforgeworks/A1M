"""Workbench calibration actions. All operations use the desktop's existing gate."""
from collections import deque
from threading import Condition, Thread


ACTIONS = {
    "lineCalibrate": "calibrate",
    "lineVerify": "verify",
    "lineCalibrateVerify": "calibrateVerify",
    "lineRestore": "restore",
}


class StatusWriter:
    """Never encode JSON, wait for stdout or touch a file from a reference tick."""
    def __init__(self, send):
        self._send = send
        self._changed = Condition()
        self._pending = deque(maxlen=48)
        self._closed = False
        self._thread = Thread(target=self._run, name="line-display", daemon=True)

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *exc):
        with self._changed:
            self._closed = True
            self._changed.notify()
        self._thread.join()

    def publish(self, state):
        # The service publishes detached snapshots. Coalesce only redundant
        # in-progress samples, preserving transitions and the final result.
        key = tuple(state.get(k) for k in ("state","phaseKey","pose","axis","completed"))
        with self._changed:
            if self._pending and self._pending[-1][0] == key:
                self._pending.pop()
            self._pending.append((key, state))
            self._changed.notify()

    def _run(self):
        while True:
            with self._changed:
                self._changed.wait_for(lambda: self._closed or self._pending)
                if not self._pending:
                    return
                _, state = self._pending.popleft()
            try:
                self._send(lineStatus=state)
            except (BrokenPipeError, OSError):
                return


class LineActions:
    def __init__(self, factory=None):
        self.factory = factory
        self.virtual = self.live = None
        self.running = None
        self.arm = None
        self.unavailable = None

    def _create(self, simulation):
        if self.factory is not None:
            return self.factory(simulate=simulation)
        from .r1line_service import LineService
        return LineService(simulate=simulation)

    def offline(self):
        if self.virtual is None:
            self.virtual = self._create(True)
        return self.virtual

    def snapshot(self):
        if self.unavailable is not None:
            return dict(state="failed", source="encoder", message=self.unavailable)
        return (self.live if self.live is not None else self.offline()).snapshot()

    def attach(self, arm, cancel):
        if self.live is not None:
            raise RuntimeError("已有运动控制会话")
        self.unavailable = None
        current = None
        try:
            current = self._create(False)
            current.attach(arm, cancel=cancel, simulate=False)
            self.live = current
            self.arm = arm
        except (ValueError,RuntimeError,OSError) as exc:
            # A bad optional profile must never force a bus reconnect.
            if current is not None:
                current.detach()
            self.unavailable = "R1Line 未装载，保留原控制器。"+str(exc)

    def detach(self):
        previous = self.live
        self.live = self.arm = None
        self.unavailable = None
        if previous is not None:
            previous.detach()

    def stop(self):
        active = self.running
        if active is not None:
            active.stop()

    def run(self, host, request, send):
        action = ACTIONS[request["action"]]
        simulation = request.get("simulation", False)
        if type(simulation) is not bool:
            raise ValueError("标定来源无效")
        if simulation:
            if host.arm is not None or self.live is not None:
                raise RuntimeError("当前已连接设备，离线任务未启动")
            service = self.offline()
        else:
            if (self.live is None or host.arm is None or self.arm is not host.arm
                    or host.kind != "manual" or host.block or host.pending_ai or host.ai
                    or host.hold_review or not host.arm.is_connected):
                raise RuntimeError("请在连接并使能后的手动保持状态下标定")
            host.op.usable()
            service = self.live
        self.running = service
        try:
            service.arm_run()
            if host.cancel.is_set() or host.stop.is_set():
                return dict(service.snapshot(),state="cancelled",message="任务已取消")
            with StatusWriter(send) as progress:
                if simulation or action=="restore":
                    result=service.run(action,emit=progress.publish)
                else:
                    from .usbc.calibration_view import Workpoint
                    workpoint=Workpoint(host)
                    try:
                        result=service.run(action,emit=progress.publish,workpoint=workpoint)
                    finally:
                        workpoint.close()
            return result
        finally:
            self.running = None
