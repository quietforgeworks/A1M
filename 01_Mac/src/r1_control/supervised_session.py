"""Isolated single-operator integration candidate. No listener or device discovery.

The caller must own the controller exclusively. This adapter does not claim
device-level Stop acknowledgement, nor does it reconnect or re-arm.
"""
from __future__ import annotations

from threading import Event, Lock

from .controller import ControlMode


class SupervisedSession:
    def __init__(self, controller):
        self._arm = controller
        self._lock = Lock()
        self._owner = None
        self._stopped = Event()

    def bind(self, owner: object) -> None:
        if owner is None:
            raise ValueError("operator required")
        with self._lock:
            if self._stopped.is_set() or self._owner is not None:
                raise RuntimeError("session already owned or stopped")
            self._owner = owner

    def _require_owner(self, owner: object) -> None:
        if self._stopped.is_set() or self._owner is None or owner is not self._owner:
            raise RuntimeError("active session ownership required")

    def enter_cartesian(self, owner: object) -> dict:
        with self._lock:
            self._require_owner(owner)
            if self._arm.mode != ControlMode.IDLE:
                raise RuntimeError("explicit Cartesian activation from IDLE only")
            return self._arm.set_mode(ControlMode.CARTESIAN)

    def target(self, owner: object, xyz_m, rpy_rad=None) -> dict:
        with self._lock:
            self._require_owner(owner)
            return self._arm.set_cartesian_target(xyz_m, rpy_rad)

    def stop(self, reason: str = "operator Stop") -> dict:
        # Do not queue Stop behind target planning or owner checks. In the
        # native backend hard=True requests epoch invalidation before its lock.
        self._stopped.set()
        self._arm.estop(reason, hard=True)
        return {"outcome": "STOP_REQUESTED", "device_stop_confirmed": False}
