"""Robotune 0.3.0 for the single-writer R1-7A workbench.

Only the original native bus writes the eight motors. All Robotune arm commands
are calculated in the vendored C++ ArmController::tick, including during holds.
"""
from __future__ import annotations
from functools import lru_cache
import hashlib
import math
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
import yaml

from . import _robotune_rt
from .config import repo_root, load_config
from .bus.base import MotorCommand

BACKEND = 'robotune_rev488'
VERSION = 'R10.4.1'
# The SDK gravity ramp is independent of the 500 ms stiffness ramp.
# Selected with the 26 Dec startup replay; no gain or effort increase.
GRAVITY_RAMP_S=.020
REVISION = 'round4-best / 488'
SHA = '281bd59c578afaf33e94e1b2fa367325bdf5f9322186e6a62f2dbcd11388bd51'
MODEL_SHA = 'ee22fc350f8187c3d635950434468fbba2862b676566695f1dec63ca90b7f0d2'
CAL_SHA = '1d6912f98ce67aa95035da16e0de3fe762575ea040b9a0e06ba4b1aa9ee25394'
URDF_SHA = 'da096739e4fa7d66f9caa5494b5cfea2bd671a2d66583cca2bb8a46f9e9bb729'
HZ = 100.
DT = 1. / HZ
EMPTY = np.empty(0, dtype=float)

def checked(path, expected):
    data = Path(path).read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f'{Path(path).name} 与本版核验文件不一致，已阻止启动')
    return data

def configuration(arm, *, frequency=HZ):
    root = repo_root()
    cfg = root/'config'
    if (arm.name != 'arm3' or arm.side != 'right' or not arm.gripper.enabled
            or arm.gripper.motor_id != 7 or arm.gripper.gear_ratio != 25.
            or arm.baudrate != 6000000 or arm.payload.mass_kg != .67
            or tuple(arm.payload.com_link7_m) != (0.,-.09,0.)
            or not arm.gravity_comp_enabled or arm.gravity_comp_scale != 1.
            or arm.cartesian_friction_trial or arm.cartesian_alignment_friction
            or arm.rate_hz != HZ or arm.base_yaw_deg != 90.
            or arm.tcp_offset_xyz_m != (0.,-.12,0.) or arm.tcp_offset_rpy_rad != (0.,0.,0.)):
        raise ValueError('rev488 要求右臂、既有工具和共享夹爪配置，禁用旧补偿叠加')
    checked(arm.calibration,CAL_SHA)
    checked(root/'legacy_engine/assets/r1_right.urdf',URDF_SHA)
    rig = ET.fromstring(checked(arm.urdf,URDF_SHA))
    model = yaml.safe_load(checked(cfg/'model670.yaml',MODEL_SHA))
    # The user chose the wider R8.9 J6 range. No other joint or effort limit changes.
    for idx,(axis,link) in enumerate(zip(model['joints'],rig.findall('joint'),strict=True),1):
        if axis['name'] != link.get('name') or link.get('name') != f'J{idx}':
            raise ValueError('关节顺序不一致')
        for key,tag,attr in [('origin_xyz','origin','xyz'),('origin_rpy','origin','rpy'),('axis','axis','xyz')]:
            if not np.allclose(axis[key],np.fromstring(link.find(tag).get(attr),sep=' '),rtol=0,atol=1e-10):
                raise ValueError(f'J{idx} 坐标不一致')
        for key in ('lower','upper','effort','velocity'):
            val = float(link.find('limit').get(key))
            if idx == 6 and key in ('lower','upper'):
                if abs(val)!=.785 or abs(axis[key])!=.524:raise ValueError('J6 范围异常')
                axis[key] = val
            if val != axis[key]:raise ValueError(f'J{idx} {key} 不一致')
    best = yaml.safe_load(checked(cfg/'best-params-rev488.yaml',SHA))['robots']['unitree_r1_7a']
    doc = dict(best, model='model670.yaml',dof=7,robot='unitree_r1_7a',
        gripper={'backend':'none'},arm={'driver':'workbench-memory-only'},
        tcp={'xyz':list(arm.tcp_offset_xyz_m),'rpy':list(arm.tcp_offset_rpy_rad)},
        ik={'rest_q':list(arm.ik.posture_ref_rad),'nullspace_gain':0.,
            'path_tol_pos':.000020,'path_tol_rot':.00020},
        sim={'armature':[.02,.02,.008,.008,.008,.004,.004]})
    doc['control'] = dict(best['control'],rate_hz=frequency,feedback_fault_s=.12,
        limit_margin=max(.02,math.radians(arm.joint_limit_margin_deg)),
        velocity_fault=min(1.5,arm.max_joint_speed_rad_s),temp_fault_c=arm.max_temperature_c,
        gravity_ramp_s=GRAVITY_RAMP_S,enable_ramp_s=max(.5,arm.soft_start_s))
    return (yaml.safe_dump(doc), yaml.safe_dump(model), str(cfg)), best

def make_core(arm=None, *, frequency=HZ):
    if arm is None:arm=load_config(repo_root()/'config/profile.yaml').get_arm('arm3')
    args,best=configuration(arm,frequency=frequency)
    engine=_robotune_rt.Core(*args)
    effective=engine.params()
    for section in best.values():
        for key,value in section.items():
            if not np.array_equal(effective.get(key),value):
                raise RuntimeError(f'Robotune 参数读取不一致 {key}')
    if not np.array_equal([effective['lo'][5],effective['hi'][5]],[-.785,.785]):
        raise RuntimeError('Robotune J6 范围不一致')
    return engine

@lru_cache(1)
def geometry_core():
    """Dedicated immutable planner; never share the live integrator with planning."""
    return make_core()

class GuideEntry:
    """No stored spring energy at handover. Never chase an outward movement."""
    def __init__(self,q,params):
        self.anchor=np.array(q,float,copy=True)
        self.lo=np.asarray(params['lo'])
        self.hi=np.asarray(params['hi'])
        self.damping=np.asarray(params['kd_max'])
    def apply(self,q,cmd):
        # Only the original Teach wall, at rest inside the physical reserve.
        # The neutral point ratchets inward. At 40 mrad the full native wall
        # applies, including on the first tick. Never change gravity or limits.
        for i in range(7):
            if cmd[i,3]<=0:
                self.anchor[i]=q[i]
                continue
            wall=cmd[i,0]
            sign=1. if wall>q[i] else -1.
            if (self.anchor[i]-wall)*sign>=0:continue
            room=(q[i]-self.lo[i] if sign>0 else self.hi[i]-q[i])
            initial=room+(self.anchor[i]-q[i])*sign
            if initial<=.04:continue
            self.anchor[i]=q[i]+sign*max(0.,sign*(self.anchor[i]-q[i]))
            blend=min(1.,max(0.,(initial-room)/(initial-.04)))
            cmd[i,0]=self.anchor[i]+blend*(wall-self.anchor[i])
            cmd[i,4]=max(cmd[i,4],self.damping[i])
        return cmd

class Rev123Host:
    def __init__(self, arm):
        self.core=make_core(arm)
        self.params=self.core.params()
        geometry_core()
        self.reference=np.zeros((3,7))
        self.feedback=np.zeros((7,10))
        self.protected=False
        self.output=None
        self.twisting=False
        self.last_reference=None
        self.last_tick=None
        self.blocked=0
        self.start_duration=0.
        self.start_plan=None
        self.start_z=None
        self.start_min=self.start_max=self.start_samples=0
        self.record_enable=False
        self.enable_trace=None
        self.allow_departure=False
        self.startup_aborted=False

    @property
    def starting(self):
        return self.core.recovering()

    def read_feedback(self,arm,snap):
        clk=arm._bus.feedback_clock_ns()
        for i,f in enumerate(snap.arm):
            if not f.ready:raise RuntimeError(f'J{i+1} 无反馈')
            self.feedback[i]=(f.q,f.dq,f.tau,(clk-f.stamp_ns)*1e-9,f.mode,
                         f.timeout,f.error_code,f.temp_winding,f.temp_driver,f.voltage)

    def start(self,arm,snap,plan):
        self.read_feedback(arm,snap)
        g=snap.gripper
        if (arm.mode.value!='idle' or arm._gripper_active or not snap.gripper_ready
            or not g or not g.ready or g.mode or g.error_code or arm._gripper_fault
            or arm._stream_blocked or arm._fault_reason or arm._stale_channels
            or not 0<=arm._bus.feedback_clock_ns()-g.stamp_ns<=120_000_000
            or abs(arm.state_dict()['gripper']['opening']-plan.aperture)>.01
            or np.max(abs(self.feedback[:,0]-plan.initial))>=math.radians(.075)):
            raise RuntimeError("回限规划后现场反馈变化，未使能")
        # SDK soft limits are physical joint coordinates. The wrapper no
        # longer changes lo_/hi_ to include wrist calibration or IK reserves.
        self.start_duration,goal=self.core.enable_native(self.feedback)
        from .rev123_startup import actual_plan,EnableTrace
        from .startup_motion import check_native
        self.start_plan=actual_plan(self.feedback[:,0],goal,plan.aperture)
        self.start_z=float(arm.kin.fk(self.start_plan.initial).position[2])
        self.start_min=self.start_max=0.
        self.start_samples=0
        try:
            self.enable_trace=EnableTrace(self.start_z,(j.stamp_ns for j in snap.arm))
        except Exception:
            self.enable_trace=None
        self.record_enable=True
        self.allow_departure=True
        try:
            check_native(self.start_plan)
            arm._mode_entry_feedback_locked()
        except BaseException:
            self.core.hold_checked(self.feedback[:,0])
            self.record_enable=False
            raise
        self.protected=True
        self.startup_aborted=False

    def abort_start(self,arm):
        with arm._lock:
            if arm.mode.value!='cartesian' or arm._stop_unconfirmed or arm._fault_reason:return
            snap=arm._mode_entry_feedback_locked()
            q=np.array([j.q for j in snap.arm])
            self.core.hold_checked(q)
            self.startup_aborted=True
            self.record_enable=False
            self.protected=True
            arm._q_cmd=q.copy()
            fk=arm.kin.fk(q)
            arm._cart_pos=fk.position.copy();arm._cart_rot=fk.rotation.copy()


    def enter(self,q,previous,target):
        # Re-anchoring after a stop never runs a recovery movement. Do not
        # jump the existing stiffness ramp back to 100% on repeated holds.
        cold=previous in ('idle','disconnected','settling')
        self.guide_entry=GuideEntry(q,self.params) if target=='guide' else None
        self.core.reset(q,cold or previous=='guide',cold,target=='guide')
        self.start_duration=0.;self.start_plan=None;self.startup_aborted=False
        self.record_enable=False
        self.enable_trace=None
        self.allow_departure=False
        self.twisting=False
        self.reference.fill(0.)
        self.reference[0]=q
        self.last_reference=None
        self.last_tick=None
        self.blocked=0
        if cold:self.protected=False

    def cycle(self,arm,snap,dt,now,guide=False):
        from .cartesian_control import pace_cartesian_axes
        if (not arm._gravity_enabled or arm._gravity_scale!=1. or arm._stream_blocked
                or not snap.all_arm_ready or len(snap.arm)!=7):
            raise RuntimeError('Robotune 姿态或驱动配置失效')
        self.read_feedback(arm,snap)
        measured=self.feedback[:,0]
        recording=self.record_enable and arm._fk is not None
        if recording:
            z=1000.*(float(arm._fk.position[2])-self.start_z)
            self.start_min=min(self.start_min,z)
            self.start_max=max(self.start_max,z)
            self.start_samples+=1
        recovering=self.starting
        if recovering:
            if arm._cartesian_trajectory is not None or guide or arm._vel_teleop_active:
                raise RuntimeError("回限期间出现冲突目标")
            plan=self.start_plan
            # Stop on motion away from the approved segment, not just on
            # timeouts. Never automatically restart a cancelled recovery.
            low=np.minimum(plan.goal,plan.initial)-math.radians(.65)
            high=np.maximum(plan.goal,plan.initial)+math.radians(.65)
            if plan.axes and (np.any(measured<low) or np.any(measured>high)):
                self.abort_start(arm)
        h=min(float(dt),DT)
        if h<=0 or not math.isfinite(h):raise RuntimeError('控制周期无效')
        moving=False
        route=arm._cartesian_trajectory
        twist=EMPTY
        self.reference.fill(0.)
        self.reference[0]=arm._q_cmd
        arm._j2_blocked=False
        if guide:
            self.reference[0]=measured
        elif route is not None:
            if arm._kp_ramp_elapsed >= arm.config.soft_start_s:
                ref,axis,fraction=route.next_sample(arm._q_cmd,measured,h,
                    arm.config.max_joint_speed_rad_s*arm._speed_scale,pace_cartesian_axes)
                if not route.check_entry(ref[0],measured,now):
                    # Latch a measured hold within this cycle. Only the task
                    # may re-evaluate the interrupted entry; never play its tail.
                    ref=np.zeros((3,7));ref[0]=measured
                    route.done=True
                    target=arm.kin.fk(measured)
                    arm._cart_pos=target.position.copy();arm._cart_rot=target.rotation.copy()
                    axis=None;fraction=0.
                self.reference[:]=ref
                arm._cartesian_pace=(axis,fraction)
                arm._j2_blocked=axis==1 and fraction==0.
                moving=not route.done
                if route.done:
                    self.allow_departure=False
                    arm._cartesian_trajectory=None
                    self.protected=route.protect
            else:
                moving=True
        elif arm._vel_teleop_active:
            if now-arm._cart_vel_stamp>.2:arm._cart_vel[:]=0.
            twist=arm._cart_vel*arm._speed_scale
            if measured.shape!=(7,) or not np.isfinite(twist).all():raise ValueError('速度无效')
        # Use the native reference velocity, no second gravity/lead/PID layer.
        protect=self.protected or bool(route is not None and route.protect)
        cmd=self.core.step(self.feedback,self.reference,now,h,moving,protect,twist)
        # R1Line uses this same native step, never a second core invocation.
        # Add the gravity difference from nominal only, before the existing
        # compliance pass. Keep gravity, gains and feed-forward ceilings native.
        payload=getattr(arm,'_line_load',None)
        if payload is not None and not guide and not recovering:
            ceiling=np.asarray(self.params['tau_ff_max'])
            cmd[:,2]=np.clip(cmd[:,2]+self.params['gravity_ratio']*payload.extra(measured),
                             -ceiling,ceiling)
        if guide and getattr(self,'guide_entry',None) is not None:
            # Teach is passive: no positive velocity feedback or extra gravity
            # gain. Retain the SDK wall, torque ceilings and overspeed damping.
            ceiling=self.params['tau_ff_max']
            cmd[:,2]=np.clip(self.core.gravity(measured),-ceiling,ceiling)
            cmd[:,4]=np.maximum(cmd[:,4],self.params['kd_max'])
            self.guide_entry.apply(measured,cmd)
        if route is not None and route.compliance is not None and moving:
            cmd=route.transverse_compliance(self.core,cmd,measured,now,h)
        if len(twist) or guide or recovering:
            self.reference[:]=self.core.state()[:3]
            if recovering:
                fk=arm.kin.fk(self.reference[0])
                arm._cart_pos=fk.position.copy();arm._cart_rot=fk.rotation.copy()
            if len(twist):
                fk=arm.kin.fk(self.reference[0])
                if fk.position[2]<arm.config.workspace_min_z_m:raise ValueError('工作平面保护')
                arm._cart_pos=fk.position.copy();arm._cart_rot=fk.rotation.copy()
                if not np.any(twist) and np.max(abs(self.reference[1]))<1e-8:
                    arm._vel_teleop_active=False
        arm._q_cmd=self.reference[0].copy()
        arm._min_sv=arm.kin.min_singular_value(measured)
        if recording and self.enable_trace is not None:
            self.enable_trace.add(now,z,self.feedback,snap.arm,cmd)
        self.output=cmd
        self.last_tick=now
        return [MotorCommand(q=q,dq=v,tau=tau,kp=kp,kd=kd,mode=1,timeout=True)
                for q,v,tau,kp,kd in cmd.tolist()]
