"""Render-side view selection for a shared physical estimate. No actuator API."""
from dataclasses import dataclass,replace
import math
import time
import numpy as np
from .world_model import normalized,geometry
from .geometry_usb import profile
from .scene_guidance import coarse_world

def finite_row(values):
    v=np.array(values,float)
    if not np.all(np.isfinite(v)):raise ValueError('nonfinite assembly')
    return np.round(v,6).tolist()

def near_row(s,opening):
    B=s.target.basis
    local=B.T@(s.tip-s.target.center)
    plug=B.T@s.plug
    fingers=B.T@s.axes
    # The actual x=137, z=0 pad witness is constructed in world_model
    # before the half-turn symmetry below erases the hand sign.
    pad=B.T@(s.pad-s.target.center)
    if plug[0,0]<0:plug[:,:2]*=-1.
    if fingers[0,0]<0:fingers[:,:2]*=-1.
    if (not -10.<=local[2]<=55. or np.linalg.norm(local[:2])>32. or plug[2,2]<.80
        or np.max(abs(pad))>100.):return None
    src=('手动估计' if s.target.source=='guide' else '拔出估计' if s.extracting else '外缘估计' if s.target.source=='housing' else
         '套管估计' if s.estimated else '孔缘配准' if s.target.source=='rim' else '标记配准')
    grip=float((s.pad-s.tip)@s.plug[:,2])
    gap=local[2]
    # When the nose has disappeared, an offset from the print datum
    # isn't an independent measurement of contact between the two parts.
    # Keep the full pose for rendering and diagnostics.
    mid=local[:2]-.5*min(gap,0.)*plug[:2,2]/plug[2,2]
    radius=float(np.linalg.norm(mid))
    if s.estimated and gap<0:
        label=f'轴向估计 {-gap:.2f} mm   ·   金属端遮挡'
    elif gap<0:
        label=f'轴心估计 {radius:.2f} mm   ·   估计插深 {-gap:.2f} mm'
    else:
        label=f'平面估计 {radius:.2f} mm   ·   间距 {gap:.2f} mm'
    row=finite_row([*local,*plug.T.flat,grip,float(s.estimated),*pad,*fingers.T.flat,opening])
    # Signed nose error in the socket frame, not the filtered drawing or
    # the centre of the still-visible shank.
    label=f"X {local[0]:+.2f}   Y {local[1]:+.2f}   Z {local[2]:+.2f} mm"
    info=dict(modelPose=row,modelSource=src,modelLive=not s.estimated,modelNote=label,
              modelPadCentered=True)
    marks=getattr(s,'marker_vectors',None)
    if np.shape(marks)==(4,3):
        drawing=marks@B[:,:2]
        if np.isfinite(drawing).all() and np.max(abs(drawing))<22.:
            info['modelMarks']=finite_row(drawing.ravel())
    return info

def guided_row(sample,observation,opening):
    """Opt-in reconstruction of one independently calibrated guide grip.
    The midpoint of the inserted length and the tip are distinct points.
    Never modify the source sample or re-use this view in the controller.
    """
    if (sample is None or observation is None or observation.stamp_ns!=sample.stamp or
        not 0.<observation.weight<=1. or not 0.<observation.depth_mm<=9.):return None
    B=sample.target.basis
    direction=B.T@sample.plug[:,2]
    if direction[2]<=.98:return None
    end=np.asarray(observation.local_mm,float)
    if not np.isfinite(end).all():return None
    end[:2]+=.5*end[2]*direction[:2]/direction[2]
    target=replace(sample.target,center=sample.tip-B@end)
    item=near_row(replace(sample,target=target,estimated=True),opening)
    if item is not None:
        item.update(modelSource='示教标定估计',modelLive=False,
              modelNote=f'套管跟踪   ·   估计插深 {observation.depth_mm:.2f} mm',
              guideMidpointMM=finite_row(observation.lateral_mm))
    return item

@dataclass(frozen=True)
class MeasuredArm:
    stamp:int
    q:tuple
    opening:float
    part:int
    manual_view:bool=False
    aligning:bool=False
    grip_loaded:bool=False

def global_target(shot,cfg):
    s=getattr(shot,'scene',None)
    h=getattr(shot,'forecast',None)
    if not (s and h and h.stamp_ns==s.ns and 0<=s.age<.30):return None
    if not (np.isfinite([h.confidence,h.uncertainty_px]).all() and
            h.confidence>.24 and h.uncertainty_px<=22.):return None
    outline=h.source=='housing' and getattr(h,'housing_ns',None)==h.stamp_ns
    point=h.xy if h.observed or outline else h.predict_ahead(0.)
    if point is None:return None
    center=coarse_world(point,cfg)
    if not np.isfinite(center).all() or np.linalg.norm(center[:2])>700:return None
    axis=None
    if h.axis_px is not None and h.axis_confidence>.58 and np.isfinite(h.axis_px).all():
        axis=normalized(coarse_world(point+h.axis_px*5,cfg)-center)
    return center,axis,2 if h.observed else 4 if outline else 1

def peripheral_hint(shot,arm,origin,r,cfg):
    """Display-only table intersection for a slit with current edge marks."""
    import wrist
    from .wrist_lens import rays
    w=shot.wrist;f=getattr(shot,'face',None)
    if (not w or not f or not getattr(f,'recenter_only',False) or not f.slot
        or getattr(f,'measured_marks',0)<3 or not 0<=w.age<.24
        or abs(arm.stamp-w.ns)>285_000_000 or getattr(shot,'contact_occluded',False)):return None
    tool=np.eye(4);tool[:3,:3]=r;tool[:3,3]=origin+143.3*r[:,0]
    C=tool@wrist.A;K=wrist.K.copy();K[:2]*=w.image.shape[1]/640
    uv=np.asarray(f.center,float)
    if uv.shape!=(2,) or not np.isfinite(uv).all():return None
    points=np.vstack((uv,f.corners)) if np.shape(getattr(f,'corners',None))==(4,2) else uv[None,:]
    xy=rays(points,K,wrist.D,search=True)
    if xy is None:return None
    dirs=np.c_[xy,np.ones(len(xy))]@C[:3,:3].T
    if dirs[0,2]>=-.18:return None
    scale=(cfg['face_z_mm']-C[2,3])/dirs[0,2]
    if not 30.<scale<620.:return None
    center=C[:3,3]+scale*dirs[0]
    if np.linalg.norm(center[:2])>660.:return None
    axis=None
    if len(dirs)==5 and max(dirs[:,2])<-.18:
        pts=dirs[1:]*(cfg['face_z_mm']-C[2,3])/dirs[1:,2:]
        line=pts[2:].mean(0)-pts[:2].mean(0)
        if 16.<np.linalg.norm(line)<58.:axis=normalized(line)
    return center,axis,1

class Overview:
    def __init__(self):
        self.data=None
        self.cfg=profile()
        self.key=None;self.clear()
    def clear(self):
        from .display_grasp import DisplayGrasp
        self.grasp=DisplayGrasp()
        self.near=False;self.last=None;self.prev=None;self.transition=None
        self.manual=None;self.held_offset=None;self.pending_center=None;self.last_center_stamp=0
        from .world_model import WorldTrack
        self.preview_track=WorldTrack()
        from .display_pose import DisplayPose
        self.display=DisplayPose()
        self.saved=None
        self.saved_tick=None
        self.saved_part=None
        self.saved_opening=None
        self.grip_key=None
        self.jaw_stamp=0
        self.jaw_side=None
        self.jaw_valid=False
    def links(self,degrees):
        import model as m
        from transfer import OBS
        # The preview owns separate Pinocchio data. Never update the shared
        # FK workspace used by an active planning or feedback call.
        if self.data is None:self.data=m.model.createData()
        q=np.deg2rad(degrees)+OBS
        if q.shape!=(7,) or not np.isfinite(q).all():raise ValueError('joint feedback')
        m.pin.forwardKinematics(m.model,self.data,q)
        link=m.pin.updateFramePlacement(m.model,self.data,m.L7)
        r=link.rotation@m.RFG
        origin=link.translation*1000.+link.rotation@m.T0+np.array([0.,0.,26.])
        joints=np.array([self.data.oMi[i].translation for i in range(1,8)])*1000.+[0,0,26]
        wrist=origin+120.*r[:,0]
        return np.vstack([joints,wrist]),origin,r,q

    def wrist_target(self,shot,arm,origin,r,hint):
        # Render-only reconstruction on the preview's private FK workspace.
        import wrist
        from .plane import planar_pose,near_plane
        from .geometry_usb import Target
        from .world_model import pose_of
        w=shot.wrist;f=getattr(shot,'face',None)
        if (not w or not f or not 0<=w.age<.24 or abs(arm.stamp-w.ns)>285_000_000
            or getattr(f,'recenter_only',False) or getattr(shot,'contact_occluded',False)
            or getattr(shot.seat,'obstructed',False)):return None
        tool=np.eye(4);tool[:3,:3]=r;tool[:3,3]=origin+143.3*r[:,0]
        C=tool@wrist.A;K=wrist.K.copy();K[:2]*=3.
        marks=getattr(f,'measured_marks',0)
        target=None
        if marks==4 and f.slot:
            points=planar_pose(C,K,wrist.D,f,self.cfg)
            if points is not None:target=Target(points,True)
        if target is None and marks>=2 and f.edge is not None and r[2,0]<-.965:
            points=near_plane(C,K,wrist.D,np.asarray(f.edge,float),self.cfg,np.array([0.,0.,1.]))
            if points is not None:target=Target(points,False)
        if target is None:return None
        pose=pose_of(target,w.ns)
        if pose is None:return None
        both=False
        if hint is not None and hint[2]==2:
            gap=np.linalg.norm(hint[0][:2]-pose.center[:2])
            if gap<12.:
                both=True
                # Agreement is useful provenance. A coarse global offset
                # must not bias a wrist measurement in the assembly view.
        tracked=self.preview_track.push(pose)
        return (tracked,both) if tracked else None

    def overview(self,shot,s,arm,opening,part,*,follow=False,wrist_q=None):
        degrees=s.q if s else arm.q
        pts,origin,r,q=self.links(degrees)
        offsets=[self.cfg[k] for k in ('tip_mm','tip_side_mm','tip_cross_mm')]
        tip=s.tip if s and part in (1,4) else origin+r@offsets
        orientation=s.plug if s and part in (1,4) else geometry(tip,r,self.cfg)[0]
        normal=np.array([0.,0.,1.])
        long=np.array([1.,0.,0.])
        center=np.zeros(3)
        state=0
        tag=None
        if s is not None:
            center=s.target.center;normal=s.target.normal;long=s.target.long
            state=4 if s.target.source in ('housing','outline') else 3
        else:
            aligning=bool(arm and arm.aligning)
            hint=None if aligning else global_target(shot,self.cfg)
            if aligning and wrist_q is not None and shot.wrist is not None:
                paired=replace(arm,stamp=shot.wrist.ns,q=tuple(wrist_q))
                _,wrist_origin,wrist_rotation,_=self.links(paired.q)
                seen=self.wrist_target(shot,paired,wrist_origin,wrist_rotation,None)
            else:
                seen=None if aligning else self.wrist_target(shot,arm,origin,r,hint)
            sleeve=getattr(shot,'sleeve',None)
            if (part==0 and shot.wrist and 0<=shot.wrist.age<.24 and sleeve is not None
                and sleeve.shoulder_observed and sleeve.confidence>=.65 and opening<.18
                and getattr(sleeve,'jaw_confidence',0.)>=.67 and not getattr(shot,'contact_occluded',False)):
                from .grasp_reference import landmarks,predict
                features=landmarks(sleeve)
                hand=predict(features,shot.wrist.ns) if features is not None else None
                if hand is not None:tip=origin+r@hand.xyz
                part=1
            if seen:
                pose,both=seen
                center,long,normal=pose.center,pose.long,pose.normal
                state=3
                tag='双摄估计' if both else '腕部估计'
            elif not aligning:
                edge=peripheral_hint(shot,arm,origin,r,self.cfg)
                recent=getattr(shot,'forecast',None)
                if hint is None and recent is not None and getattr(recent,'source',None)=='last':
                    scene=getattr(shot,'scene',None)
                    if (scene and 0<=scene.age<.3 and recent.stamp_ns==scene.ns
                        and 0<=scene.ns-recent.measured_ns<1_500_000_000):
                        last=coarse_world(recent.xy,self.cfg)
                        if np.isfinite(last).all() and np.linalg.norm(last[:2])<660.:
                            hint=(last,None,1);tag='全局末次位置'
                if edge is not None and (hint is None or hint[2]==1):
                    hint=edge;tag='腕部边缘估计'
                elif edge is not None and hint[1] is None and np.linalg.norm(edge[0]-hint[0])<45.:
                    hint=(hint[0],edge[1],hint[2]);tag='双摄估计'
            if not seen and hint is not None:
                center,axis,state=hint
                if axis is not None:long=axis
        if state:
            if self.prev is not None:
                old,ux=self.prev
                # USB-C is invariant to a half turn. Do not jump between
                # opposite choices when moving from a wrist to a scene cue.
                if ux@long<0:long=-long
                if state!=3 and s is None:
                    if hint[1] is None:long=ux
                    elif long@ux>.78:long=normalized(.65*ux+.35*long)
                    gap=np.linalg.norm(center-old)
                    stamp=getattr(getattr(shot,'scene',None),'ns',0) or getattr(shot.wrist,'ns',0)
                    pending=self.pending_center
                    self.pending_center=None
                    if gap<1.8:center=old+.23*(center-old)
                    elif gap<42.:center=old+.62*(center-old)
                    elif 0<=stamp-self.last_center_stamp<300_000_000:
                        # One distant innovation cannot teleport the displayed housing.
                        if not (pending and 0<stamp-pending[0]<220_000_000
                                and np.linalg.norm(center-pending[1])<16.):
                            self.pending_center=(stamp,center.copy())
                            center=old.copy();long=ux.copy();state=1;tag='位置复核'
            if self.pending_center is None:
                self.last_center_stamp=getattr(getattr(shot,'scene',None),'ns',0) or getattr(shot.wrist,'ns',0)
            self.prev=(center.copy(),long.copy())
        else:self.prev=None;self.pending_center=None
        if follow and s is None and self.grasp.offset is not None and part in (1,4):
            tip=origin+r@self.grasp.offset
            orientation=r@self.grasp.basis
        estimated=tag is not None
        tag=tag or ['无目标','短时预测','全局估计','腕部配准','外缘估计'][state]
        values=finite_row([*pts.flat,*tip,*center,*long,*normal,state,part,opening,*q,*orientation.T.flat])
        return dict(modelPose=values,modelLive=state==3 and not estimated,modelSource=tag,
                    modelNote=('等待同步定位' if arm and arm.aligning else '全局视图')
                    if not state else f'距端面约 {np.linalg.norm(tip-center):.0f} mm')

    def at_encoder(self,s,arm):
        # Transport ONLY the displayed rigid assembly, keeping the optical
        # target and exposure stamp untouched. Never write back world_sample.
        _,old,rot,_=self.links(s.q)
        _,origin,r,_=self.links(arm.q)
        change=r@rot.T
        tip=origin+change@(s.tip-old)
        return replace(s,q=np.array(arm.q),hand=r,tip=tip,plug=change@s.plug,
                       pad=origin+change@(s.pad-old),axes=change@s.axes,
                       distance=float(np.linalg.norm(tip-s.target.center)))

    def fields(self,shot,s,arm,*,follow=False,wrist_q=None):
        reference=dict(modelLive=False,modelSource='参考',modelNote='',modelWristCloseup=False,
                       modelWristHeld=False,modelWristAgeMS=0.,modelWristStampNS=0)
        w=shot.wrist
        generation=getattr(w,'generation',None)
        if w is None and self.key is not None:generation=self.key[1]
        key=(id(shot.cam),generation)
        if key!=self.key:self.clear();self.key=key
        if shot.cam is None:
            self.clear()
            return reference
        if not w or not (s and (s.camera,s.generation)==key and 0<=w.age<.25 and
                         0<=w.ns-s.stamp<=210_000_000):s=None
        if arm is not None and not 0<=time.monotonic_ns()-arm.stamp<580_000_000:arm=None
        opening=arm.opening if arm else 0.
        part=arm.part if arm else 0
        # Cache the synchronized, measured grip in the physical jaw frame.
        # Avoid treating the aperture shadow as a new tip during a dropout.
        if part!=1 or opening>=.18:self.held_offset=None
        elif s is not None and s.held and not s.estimated and not s.extracting:
            _,origin,r,_=self.links(s.q)
            offset=r.T@(s.tip-origin)
            if 140.<offset[0]<160. and abs(offset[1])<5. and abs(offset[2])<9.:
                self.held_offset=(s.stamp,opening,offset)
        if s is None and arm and getattr(arm,'manual_view',False) and w:
            if self.manual is None:
                from .manual_model import GuideView
                self.manual=GuideView()
            s=self.manual.sample(shot,arm,self)
            if s is not None:part=1
        else:self.manual=None
        if (s is None and arm and getattr(arm,'manual_view',False) and not arm.aligning and part==1 and w
            and (not self.near or self.last is None or w.ns-self.last>=500_000_000)
            and abs(arm.stamp-w.ns)<220_000_000):
            from .world_model import WorkspaceSample
            from .geometry_usb import grip_sample
            _,origin,r,_=self.links(arm.q)
            held=getattr(shot,'held',None)
            if held is not None and not getattr(held,'compact',False):
                seat=getattr(shot,'seat',None)
                ambiguous=bool(seat and (seat.hidden or seat.entering or seat.obstructed or
                    (seat.visible_metal_px is None and (seat.dark_run_px or 0)>=30)))
                prior=self.held_offset
                if prior and 0<=w.ns-prior[0]<1_500_000_000 and abs(opening-prior[1])<.008:
                    measured=prior[2]
                elif ambiguous:
                    measured=None
                else:measured=grip_sample(held[1],w.image.shape,self.cfg)
                seen=self.wrist_target(shot,arm,origin,r,global_target(shot,self.cfg))
                if measured is not None and seen:
                    pose,_=seen
                    cfg=dict(self.cfg,tip_mm=measured[0],tip_side_mm=measured[1])
                    if len(measured)==3:cfg['tip_cross_mm']=float(measured[2])
                    tip=origin+r@np.array([measured[0],measured[1],cfg['tip_cross_mm']])
                    distance=float(np.linalg.norm(tip-pose.center))
                    if distance<=46.:
                        plug,pad,hand=geometry(tip,r,cfg)
                        s=WorkspaceSample(*key,w.ns,np.asarray(arm.q),pose,tip,r,plug,pad,hand,distance,True,True,False)
        # The optical clock advances only on a real wrist exposure. A
        # renderer or a faster encoder tick must not refresh that clock.
        tick=arm.stamp if arm is not None else time.monotonic_ns()
        if self.saved is not None and ((part in (2,3) and part!=self.saved_part)
                or (self.saved_part in (2,4) and part!=self.saved_part)
                or (arm and abs(self.saved_opening-opening)>.06)):
            self.clear()
        if s is not None and getattr(s,'display_lock',None)!=self.grip_key:
            self.clear()
            self.grip_key=getattr(s,'display_lock',None)
        if s is not None:
            s=self.display.observe(s)
            if self.display.relocated:
                self.near=False
                self.saved=self.saved_tick=self.last=self.transition=None
        missing=s is None
        if missing and self.near and self.saved is not None and part!=3:
            # The display retains the last target for 0.5 s at most. The
            # fingers still follow current encoders at the render rate.
            age=tick-self.saved_tick
            if w is not None:age=max(age,w.ns-self.saved.stamp)
            if (0<=age<500_000_000 and (w is None or 0<=w.age<.5)
                    and (arm is not None or (w and w.ns>=self.saved.stamp))):
                s=self.saved
        if s is not None and not missing:
            if self.saved is None or s.stamp>self.saved.stamp:
                self.saved_tick=tick
            self.saved=s
            self.saved_part=part
            self.saved_opening=opening
        synchronized=False
        if follow and arm is not None:
            if (opening>=.18 or part in (2,3) or (part==0 and not arm.manual_view)
                or (self.grasp.width is not None and abs(opening-self.grasp.width)>.018)):
                if self.grasp.offset is not None:
                    from .display_grasp import DisplayGrasp
                    self.grasp=DisplayGrasp()
            if s:
                if part in (1,4) and opening<.18:
                    _,origin,r,_=self.links(s.q)
                    if not missing:self.grasp.observe(s,origin,r,opening)
                # The active physical lock is already the actual rigid
                # transform for this exposure. A previous display grip must
                # not override it. Use a single time for both render modes.
                locked=getattr(s,'display_lock',None) is not None
                synchronized=bool(locked and not missing and arm.aligning and w
                    and s.stamp==w.ns and s.distance<=55.)
                if not synchronized:s=self.at_encoder(s,arm)
                if part in (1,4) and not locked:
                    _,origin,r,_=self.links(arm.q)
                    s=self.grasp.apply(s,origin,r)
            elif arm.manual_view and self.grasp.offset is not None:part=1
        item=None
        held=False
        age_ms=0.
        registered=False
        side_mm=None
        if (s and not missing and w and s.stamp==w.ns and arm
                and getattr(arm,'grip_loaded',False) and part in (1,4)
                and s.display_lock and abs(opening-s.display_lock[1])<.005):
            from .display_pose import jaw_side,place_in_jaws
            if s.stamp>self.jaw_stamp:
                side=jaw_side(s.display_sleeve,self.cfg)
                self.jaw_valid=side is not None
                if side is not None:
                    dt=(s.stamp-self.jaw_stamp)*1.e-9
                    if (self.jaw_side is None or dt>.15 or abs(side-self.jaw_side)>.30):
                        self.jaw_side=side
                    else:
                        self.jaw_side+=(side-self.jaw_side)*(1.-math.exp(-dt/.060))
                self.jaw_stamp=s.stamp
            if self.jaw_valid and self.jaw_stamp==s.stamp:
                placed=place_in_jaws(s,self.jaw_side)
                if placed is not s:
                    s=placed
                    registered=True
                    side_mm=self.jaw_side
        if s:
            self.last=s.stamp
            if s.extracting:part=4
            elif not part:part=1
            aligning=bool(arm and arm.aligning and part==1)
            if not self.near and s.distance<=(45. if aligning else 32.):self.near=True
            if self.near and s.distance>(52. if aligning else 46.):self.near=False
            if part!=3 and (self.near or (not missing and s.distance<=55.)):
                item=near_row(s,opening)
                if part==2:
                    # The jaws are approaching an already occupied port. The
                    # end is hidden, so its nominal extent is display-only.
                    seated=replace(s,tip=s.target.center-s.target.normal*self.cfg['seat_depth_mm'],
                                   plug=s.target.basis,estimated=True)
                    item=near_row(seated,opening)
                    if item:item.update(modelSource='已插线估计',modelLive=False,
                        modelNote=f'夹取点间距 {s.distance:.1f} mm')
                if item:
                    age_ms=max(0.,(tick-self.saved_tick)*1.e-6 if self.saved_tick is not None else 0.,
                               (w.ns-s.stamp)*1.e-6+max(0.,w.age)*1.e3 if w else 0.)
                    held=bool(missing or not w or w.ns-s.stamp>100_000_000 or age_ms>235.
                              or (w.ns>s.stamp and getattr(shot,'face',None) is None))
                    if held:
                        item.update(modelLive=False,modelSource='短时遮挡',modelNote='失测 · 保留上次端面估计')
                    self.transition=item
        else:
            self.near=False
            self.saved=self.saved_tick=self.transition=None
        if s is None and arm is None:return reference
        world=self.overview(shot,s,arm,opening,part,follow=follow,wrist_q=wrist_q)
        if held:
            world.update(modelLive=False,modelSource='短时遮挡',modelNote='失测 · 保留上次端面估计')
        for packet in (world,item):
            if packet is None:continue
            packet.update(modelGripRegistered=registered,modelExposureMatched=synchronized)
            if registered:packet['modelGripSideMM']=round(side_mm,5)
            elif part in (1,4) and not held:
                packet['modelNote']+='   夹指未配准'
        active=bool(item and self.near)
        fields=dict(item if active else world)
        if active:
            fields.update({'modelWorld'+k[5:]:v for k,v in world.items()})
        elif item:
            fields.update({'modelClose'+k[5:]:v for k,v in item.items()})
        fields.update(modelWristCloseup=active,modelWristHeld=held,
                      modelWristAgeMS=round(age_ms,3),modelWristStampNS=int(s.stamp) if item else 0)
        return fields

