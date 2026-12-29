"""Cartesian command API and one-cycle motion calculation for the arm host.

The host owns feedback, locking, mode transitions, the clock, and hardware.
This component shares the host state; it never starts its own writer.
"""
from __future__ import annotations

import math
import time
from collections.abc import Sequence
import numpy as np
import pinocchio as pin
from .cartesian_friction import apply_alignment_friction, apply_cartesian_friction, settling, pid_trim
from .kinematics import gripper_frame_rotation


def pace_cartesian_axes(previous,proposed,measured,cycle_step):
    """Bound growth of command lead in the native loop, preserving IK direction."""
    from .protection import limits
    lead=np.degrees(previous-measured)
    step=proposed-previous
    delta=np.degrees(step)
    cycle=abs(math.degrees(cycle_step))
    fraction=1.
    axis=None
    for i,(err,inc) in enumerate(zip(lead,delta,strict=True)):
        bound=limits["j2" if i==1 else "tracking"]
        edge=bound*bound/(bound+cycle)
        if abs(err+inc)<=max(abs(err),edge):continue
        allowed=max(0.,(math.copysign(edge,err+inc)-err)/inc)
        if allowed<fraction:fraction,axis=allowed,i
    return previous+fraction*step,axis


class CartesianControl:
    """Mixin for a single arm. The concrete host supplies _cartesian_mode."""

    def start_cartesian_trajectory(self, route):
        """Commit a path already checked by the automatic Cartesian task."""
        with self._lock:
            if getattr(self,'_rt',None) and (self._rt.starting or self._rt.startup_aborted):
                raise RuntimeError("自动回限尚未完成或已暂停")
            if self._mode != self._cartesian_mode or self._cartesian_trajectory is not None:
                raise RuntimeError("Cartesian trajectory requires an idle Cartesian executor")
            snapshot = self._mode_entry_feedback_locked()
            measured = np.array([joint.q for joint in snapshot.arm])
            if (np.max(np.abs(route.start - self._q_cmd)) > 1e-10 or
                    np.max(np.abs(measured - route.measured_start)) >= math.radians(.075)):
                return False
            target = self.kin.fk(route.goal)
            from .rev123_path import RobotunePath
            runtime=getattr(self,"_rt",None)
            if isinstance(route,RobotunePath) or runtime is not None:
                if not isinstance(route,RobotunePath) or self._vel_teleop_active:
                    raise RuntimeError("rev488 仅接受已校验的 Robotune 轨迹")
                self._cart_pos=target.position.copy()
                self._cart_rot=target.rotation.copy()
                self._cart_vel[:]=0.
                self._auto_pacing=True
                self._branch_ref=None
                if runtime is not None:runtime.protected=route.protect
            else:
                self.set_cartesian_target(target.position, target.rpy, automatic=True)
            self._cartesian_trajectory = route
            return True

    def trim_paper_descent(self, route, trim, goal, target):
        """Install an already checked suffix before its blend starts."""
        from .cartesian_trajectory import PAPER_DESCENT_MAX_UPDATES

        with self._lock:
            if (self._mode != self._cartesian_mode
                    or self._cartesian_trajectory is not route
                    or len(route.landing_trims)>=PAPER_DESCENT_MAX_UPDATES or route.elapsed >= trim[0]):
                return False
            route.goal=goal
            route.landing_trims+= (trim,)
            self._cart_pos=target.position.copy()
            self._cart_rot=target.rotation.copy()
            return True

    def cancel_cartesian_trajectory(self):
        with self._lock:
            if self._cartesian_trajectory is None:
                return
            self._cartesian_trajectory = None
            target = self.kin.fk(self._q_cmd)
            self._cart_pos = target.position.copy()
            self._cart_rot = target.rotation.copy()

    def set_cartesian_target(
        self,
        xyz_m: Sequence[float],
        rpy_rad: Sequence[float] | None = None,
        *, branch_ref=None, automatic=False,
    ) -> dict:
        if getattr(self,"_rt",None) is not None:
            from .rev123_path import manual_route
            return manual_route(self,xyz_m,rpy_rad,branch_ref)
        with self._lock:
            self._require_connected_locked()
            if self._mode != self._cartesian_mode:
                raise RuntimeError(
                    f"{self.name}: switch to CARTESIAN mode explicitly before moving pose"
                )
            if branch_ref is not None:
                branch_ref=np.asarray(branch_ref,float).copy()
                if branch_ref.shape!=(7,) or not np.isfinite(branch_ref).all() or rpy_rad is None:
                    raise ValueError("构型参考不完整")
                self._check_arm_range(branch_ref)
                fk=self.kin.fk(branch_ref)
                if (np.linalg.norm(fk.position-np.asarray(xyz_m))>1e-7 or
                    self.kin.orientation_error_rad(fk.rotation,self.kin.rpy_to_matrix(rpy_rad))>1e-6):
                    raise ValueError("构型参考与末端目标不一致")
            self.cancel_cartesian_trajectory()
            self._auto_pacing=automatic
            self._branch_ref=branch_ref
            self._cart_pos = np.asarray(xyz_m, dtype=float)
            if rpy_rad is not None:
                self._cart_rot = self.kin.rpy_to_matrix(rpy_rad)
            self._cart_vel[:] = 0.0
            self._vel_teleop_active = False
            self._was_translating = False
            self._was_rotating = False
            return self.state_dict()

    def jog_cartesian_delta(
        self,
        dxyz_m: Sequence[float] = (0.0, 0.0, 0.0),
        drpy_rad: Sequence[float] = (0.0, 0.0, 0.0),
        *,
        frame: str = "base",
    ) -> dict:
        if frame not in ("base", "tcp", "gripper"):
            raise ValueError(f"Unsupported frame '{frame}' (expected 'base', 'tcp', or 'gripper')")
        with self._lock:
            self._require_connected_locked()
            if self._mode != self._cartesian_mode:
                return self.state_dict()
            self.cancel_cartesian_trajectory()
            self._auto_pacing=False
            self._branch_ref = None
            dv = np.asarray(dxyz_m, dtype=float)
            dr = np.asarray(drpy_rad, dtype=float)
            if frame == "base":
                self._cart_pos = self._cart_pos + dv
                if np.linalg.norm(dr) > 0.0:
                    self._cart_rot = pin.exp3(dr) @ self._cart_rot
            elif frame == "tcp":
                self._cart_pos = self._cart_pos + self._cart_rot @ dv
                if np.linalg.norm(dr) > 0.0:
                    self._cart_rot = self._cart_rot @ pin.exp3(dr)
            else:  # frame == "gripper"
                r_grip = gripper_frame_rotation(self._cart_rot)
                self._cart_pos = self._cart_pos + r_grip @ dv
                if np.linalg.norm(dr) > 0.0:
                    self._cart_rot = pin.exp3(r_grip @ dr) @ self._cart_rot
            self._cart_vel[:] = 0.0
            self._vel_teleop_active = False
            self._was_translating = False
            self._was_rotating = False
            if getattr(self,"_rt",None) is not None:
                return self.set_cartesian_target(self._cart_pos.copy(), pin.rpy.matrixToRpy(self._cart_rot))
            return self.state_dict()

    def set_cartesian_velocity(self, twist: Sequence[float]) -> bool:
        """Continuous keyboard Cartesian velocity [vx, vy, vz, wx, wy, wz].

        Never auto-enables FOC: ignored unless already in CARTESIAN mode.
        """
        if len(twist) != 6 or not np.isfinite(twist).all():
            raise ValueError("twist must have 6 values [vx, vy, vz, wx, wy, wz]")
        with self._lock:
            if self._bus is None or not self._bus.is_open():
                return False
            if self._mode != self._cartesian_mode:
                return False
            if getattr(self,"_rt",None) and (self._rt.starting or self._rt.startup_aborted):return False
            self.cancel_cartesian_trajectory()
            self._cart_vel = self._rotate_operator_twist(np.asarray(twist, dtype=float))
            self._cart_vel_stamp = time.monotonic()
            self._auto_pacing=False
            self._branch_ref = None
            self._vel_teleop_active = True
            return True

    def preview_ik(
        self,
        xyz_m: Sequence[float],
        rpy_rad: Sequence[float] | None = None,
    ) -> dict:
        with self._lock:
            q_seed = (
                np.array([fb.q for fb in self._snapshot.arm], dtype=float)
                if self._snapshot is not None
                else np.zeros(7, dtype=float)
            )
        rot = None if rpy_rad is None else self.kin.rpy_to_matrix(rpy_rad)
        res = self.kin.solve_ik(q_seed, xyz_m, rot)
        return {
            "converged": res.converged,
            "q_rad": res.q.tolist(),
            "q_deg": [math.degrees(v) for v in res.q],
            "position_error_mm": res.position_error_m * 1000.0,
            "orientation_error_deg": res.orientation_error_deg,
            "iterations": res.iterations,
            "predicted_xyz_m": res.fk.position.tolist(),
            "predicted_rpy_deg": [math.degrees(v) for v in res.fk.rpy],
        }

    def _step_cartesian(self, q_meas, snap, dt, now, max_step, tau_ff):
        """Run under the existing host lock. tau_ff is the host's in-place vector."""
        if self._cartesian_trajectory is not None:
            route = self._cartesian_trajectory
            advance_dt = min(dt, 1. / self.config.rate_hz)
            previous = self._q_cmd
            cap=self.config.max_joint_speed_rad_s*self._speed_scale
            from .rev123_path import RobotunePath
            if isinstance(route,RobotunePath):
                if self._kp_ramp_elapsed < self.config.soft_start_s:return None
                ref,axis,fraction=route.next_sample(previous,q_meas,advance_dt,cap,pace_cartesian_axes)
                if not route.check_entry(ref[0],q_meas,now):
                    self._q_cmd=q_meas.copy()
                    self.cancel_cartesian_trajectory()
                    self._cartesian_pace=(None,0.)
                    return None
                self._q_cmd=ref[0].copy()
            else:
                self._q_cmd, axis, fraction = route.advance(
                    previous,q_meas,advance_dt,cap*advance_dt,pace_cartesian_axes)
            self._cartesian_pace = (axis, fraction)
            self._j2_blocked = axis == 1 and self._q_cmd[1] == previous[1]
            if route.elapsed >= route.duration and not settling(route,advance_dt):
                self._cartesian_trajectory = None
            elif (getattr(route, "free_alignment", False)
                  and self.config.cartesian_alignment_friction
                  and self._gravity_enabled and self._gravity_scale == 1.0
                  and self._kp_ramp_elapsed >= self.config.soft_start_s
                  and snap.all_arm_ready and not self._stream_blocked and axis is None):
                base=tau_ff.copy()
                apply_alignment_friction(
                    tau_ff, previous, self._q_cmd, q_meas,
                    self.kin.model.effortLimit, dt, self.config.arm_kp, route=route,
                )
                return pid_trim(route,snap,q_meas,self._q_cmd,advance_dt,base,tau_ff,self.config.arm_kp,self.config.arm_kd,self.kin.model.effortLimit)
        else:
            # Auto-zero continuous velocity if client stopped streaming (deadman watchdog).
            if now - self._cart_vel_stamp > self._cart_vel_timeout_s:
                self._cart_vel[:] = 0.0

            # Singularity & limit awareness: only dampen right at real singularities
            # (for R1-7A, healthy workspace min_sv is ~0.04..0.13; true singularity is <0.02).
            min_sv = self.kin.min_singular_value(self._q_cmd)
            self._min_sv = min_sv
            sing_scale = (
                float(np.clip(min_sv / 0.02, 0.35, 1.0)) if min_sv < 0.02 else 1.0
            )
            adaptive_damping = self.kin.default_damping + (
                0.07 * (1.0 - sing_scale) if min_sv < 0.02 else 0.0
            )

            fk_cmd = self.kin.fk(self._q_cmd)
            v_lin = self._cart_vel[:3] * self._speed_scale * sing_scale
            v_ang = self._cart_vel[3:] * self._speed_scale * sing_scale
            v_norm = float(np.linalg.norm(v_lin))
            w_norm = float(np.linalg.norm(v_ang))
            has_v = v_norm > 1e-6
            has_w = w_norm > 1e-6
            jogging = has_v or has_w

            # In continuous velocity teleop, re-anchor immediately on falling edges
            # so releasing the stick/keys leaves zero residual position/orientation windup.
            if self._vel_teleop_active:
                if not has_v and self._was_translating:
                    self._cart_pos = fk_cmd.position.copy()
                if not has_w and self._was_rotating:
                    self._cart_rot = fk_cmd.rotation.copy()
                if not jogging:
                    self._cart_pos = fk_cmd.position.copy()
                    self._cart_rot = fk_cmd.rotation.copy()
                    self._vel_teleop_active = False
                    self._workspace_clamped = False
                    self._floor_clamped = False
            self._was_translating = has_v
            self._was_rotating = has_w

            self._floor_clamped = False
            if jogging:
                # Cancel opposing windup immediately when operator reverses direction.
                if has_v:
                    v_dir = v_lin / v_norm
                    pos_lag = self._cart_pos - fk_cmd.position
                    proj_v = float(np.dot(pos_lag, v_dir))
                    if proj_v < 0.0:
                        self._cart_pos = self._cart_pos - proj_v * v_dir
                if has_w:
                    w_dir = v_ang / w_norm
                    rot_lag = pin.log3(self._cart_rot @ fk_cmd.rotation.T)
                    proj_w = float(np.dot(rot_lag, w_dir))
                    if proj_w < 0.0:
                        self._cart_rot = (
                            pin.exp3(rot_lag - proj_w * w_dir) @ fk_cmd.rotation
                        )

                next_pos = self._cart_pos + v_lin * dt
                if next_pos[2] < self.config.workspace_min_z_m:
                    next_pos[2] = self.config.workspace_min_z_m
                    self._floor_clamped = True
                # Gentle base-column keep-out (r >= 0.14m when z < 0.22m): prevents
                # folding the arm inside its own base pillar while always allowing escape.
                if next_pos[2] < 0.22:
                    r_now = math.hypot(
                        float(self._cart_pos[0]), float(self._cart_pos[1])
                    )
                    r_next = math.hypot(float(next_pos[0]), float(next_pos[1]))
                    if r_next < 0.14 and r_next < r_now and r_next > 1e-6:
                        keep_r = max(r_now, 0.14) if r_now >= 0.14 else r_now
                        next_pos[0] *= keep_r / r_next
                        next_pos[1] *= keep_r / r_next
                self._cart_pos = next_pos
                if has_w:
                    self._cart_rot = pin.exp3(v_ang * dt) @ self._cart_rot

            self._j2_blocked=False
            # Only run Pink IK when actively moving or tracking an explicit pose goal;
            # keeps the arm rock-still when idle.
            pos_err = float(np.linalg.norm(self._cart_pos - fk_cmd.position))
            rot_err = self.kin.orientation_error_rad(self._cart_rot, fk_cmd.rotation)
            if jogging or pos_err > 5e-4 or rot_err > math.radians(0.25):
                ori_cost = self.kin.default_orientation_cost
                # When >= 2 joints are pinned near limits during pure linear jog,
                # temporarily relax orientation stiffness & bleed stale rotation lag
                # so the arm can always unfold and escape cleanly.
                if (
                    self._vel_teleop_active
                    and has_v
                    and not has_w
                    and len(self.kin.near_limits(self._q_cmd, warn_deg=2.0)) >= 2
                ):
                    ori_cost = min(ori_cost, 0.025)
                    rot_lag = pin.log3(self._cart_rot @ fk_cmd.rotation.T)
                    self._cart_rot = pin.exp3(rot_lag * 0.90) @ fk_cmd.rotation

                previous_cmd=self._q_cmd
                if self._branch_ref is not None and not self._vel_teleop_active:
                    from .cartesian_pacing import branch_step
                    self._q_cmd=branch_step(self.kin,self._q_cmd,self._cart_pos,self._cart_rot,
                                            dt,adaptive_damping,max_step,self._branch_ref)
                else:
                    q_ik = self.kin.solve_ik_step(
                        self._q_cmd,
                        self._cart_pos,
                        self._cart_rot,
                        dt=dt,
                        orientation_cost=ori_cost,
                        damping=adaptive_damping,
                    )
                    delta = q_ik - self._q_cmd
                    self._q_cmd = self._q_cmd + np.clip(delta, -max_step, max_step)

                if self._auto_pacing:
                    proposed=self._q_cmd
                    self._q_cmd,axis=pace_cartesian_axes(previous_cmd,proposed,q_meas,max_step)
                    fraction = float(np.linalg.norm(self._q_cmd - previous_cmd) /
                                     max(1e-12, np.linalg.norm(proposed - previous_cmd)))
                    self._cartesian_pace = (axis, fraction if axis is not None else 1.)
                    self._j2_blocked=bool(axis==1 and self._q_cmd[1]==previous_cmd[1])

                if (self.config.cartesian_friction_trial and not self._auto_pacing
                    and self._gravity_enabled and self._gravity_scale == 1.0
                    and snap.all_arm_ready and not self._stream_blocked):
                    apply_cartesian_friction(
                        tau_ff, previous_cmd, self._q_cmd, q_meas,
                        self.kin.model.effortLimit, dt,
                    )

            # Velocity teleop leash: keep BOTH position (<= 5 cm) and orientation
            # (<= 15 deg) bounded around fk_cmd so hitting a joint limit never causes
            # target windup or deadlocks. Explicit absolute pose goals stay unleached.
            if self._vel_teleop_active:
                fk_after = self.kin.fk(self._q_cmd)
                clamped = False
                diff = self._cart_pos - fk_after.position
                dist = float(np.linalg.norm(diff))
                if dist > 0.05:
                    self._cart_pos = fk_after.position + 0.05 * (diff / dist)
                    clamped = True
                rvec = pin.log3(self._cart_rot @ fk_after.rotation.T)
                rang = float(np.linalg.norm(rvec))
                max_rot_leash = math.radians(15.0)
                if rang > max_rot_leash:
                    self._cart_rot = (
                        pin.exp3(rvec * (max_rot_leash / rang)) @ fk_after.rotation
                    )
                    clamped = True
                self._workspace_clamped = clamped
            else:
                self._workspace_clamped = False
