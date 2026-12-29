"""Display-only latest sample. No device, lease, state change, or controller lock."""
import time,math
from .model_preview import Overview,MeasuredArm
from .estimation import EncoderTrack,options

class PoseFeed:
    def __init__(self):
        self.encoder=EncoderTrack()
        self.view=Overview()
        self.owner=None
        self.stamps=None
        self.wrist_stamp=None
        self.wrist_q=None

    def read(self,host):
        controller=host.arm
        cam=host.cam
        if controller is None or cam is None:
            if self.owner is not None:self.__init__()
            return None
        # The native adapter replaces the entire BusSnapshot each tick.
        # Retain one reference. Do not call state_dict, snapshot or any FK on the arm.
        snap=controller._snapshot
        shot=host.usb.latest
        if (snap is None or not snap.all_arm_ready or len(snap.arm)!=7 or
            not snap.gripper_ready or snap.gripper is None or shot is None or shot.cam is not cam
            or controller._stale_channels or controller._stop_unconfirmed):return None
        epoch=getattr(host,'model_epoch',0)
        generation=getattr(shot.wrist,'generation',None)
        if generation is None and self.owner is not None:generation=self.owner[2]
        key=(id(controller),id(cam),generation,epoch)
        if self.owner!=key:
            self.owner=key;self.view.clear();self.stamps=None
            self.encoder.reset()
            self.wrist_stamp=self.wrist_q=None
        stamps=tuple(x.stamp_ns for x in snap.arm)
        if min(stamps)<=0 or max(stamps)-min(stamps)>45_000_000:return None
        if self.stamps and any(a<=b for a,b in zip(stamps,self.stamps)):return None
        q=tuple(math.degrees(x.q) for x in snap.arm)
        g=controller.config.gripper
        value=(snap.gripper.q-controller._gripper_wrap_offset-g.closed_rad)/(g.open_rad-g.closed_rad)
        if not math.isfinite(value) or not all(map(math.isfinite,q)):return None
        if options().arm:
            dps=[math.degrees(getattr(x,'dq',0.)) for x in snap.arm]
            smooth=self.encoder.push(stamps,q,dps)
            if smooth is None:return None
            q=tuple(smooth)
        grip=min(1.,max(0.,value))
        part=(4 if host.usb.pull_locked else 2 if host.usb.occupied else
              1 if host.active_action=='usbInsert' or host.next_action=='usbInsert' else
              3 if host.next_action=='usbRemove' else 0)
        manual=bool(host.kind in ('manual','guide') and host.active_action in (None,'','beginGuide')
                    and controller._gripper_active and not host.block and grip<.375)
        now=time.monotonic_ns()
        jaw=snap.gripper
        loaded=bool(controller._gripper_active and getattr(jaw,'mode',None)==1
                    and not getattr(jaw,'error_code',0) and not getattr(controller,'_gripper_fault',False)
                    and .009<grip<.18 and getattr(jaw,'tau',0.)<-.12)
        arm=MeasuredArm(now,q,grip,part,manual,host.active_action=='usbInsert',loaded)
        trace=getattr(host,'display_effort',None)
        if shot.wrist is not None and self.wrist_stamp!=shot.wrist.ns:
            self.wrist_stamp=shot.wrist.ns
            self.wrist_q=None
        if shot.wrist is not None and trace is not None and self.wrist_q is None:
            self.wrist_q=trace.pose_at(shot.wrist.ns)
        world=host.usb.world_sample
        if getattr(world,'display_epoch',epoch)!=epoch:world=None
        fields=self.view.fields(shot,world,arm,follow=True,wrist_q=self.wrist_q)
        if (host.arm is not controller or host.cam is not cam or not fields.get('modelPose')
                or getattr(host,'model_epoch',0)!=epoch):return None
        self.stamps=stamps
        return dict(poseTick=now,**fields)
