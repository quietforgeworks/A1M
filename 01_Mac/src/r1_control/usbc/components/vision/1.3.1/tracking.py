"""Independent latest-frame tracks. No measurement is produced for a missing frame."""
from dataclasses import dataclass, replace
from copy import copy
from .estimation import ImageTracks,options
from collections import deque
from threading import Condition,Lock
from concurrent.futures import ThreadPoolExecutor,wait
import cv2 as cv
import numpy as np
from .vision import detect,global_face,HousingTrack,housing_valid,skin_on_target
from .outlines import green
from .grip_pose import observe_grip
from .seating import contact
from .occupied_global import locate_plugged_global
from .global_motion import GlobalMotion,Observation,Forecast,detect_candidates

def projected_outline(face):
    # Preview only: the projected axis is valid only after both current marks
    # have matched the position and spacing of a predicted pair.
    if face is None or face.rim is not None or not face.inferred or face.edge is None:return None
    H=cv.getPerspectiveTransform(np.float32([[0,0],[78,0],[0,132],[78,132]]),np.float32(face.corners))
    ring=cv.ellipse2Poly((39,66),(7,17),0,0,360,15).astype(np.float32)
    return cv.perspectiveTransform(ring[None],H)[0]

def dashed(image,points):
    if points is None:return
    points=np.rint(points).astype(np.int32)
    for a,b in zip(points[::2],points[1::2]):
        cv.line(image,tuple(a),tuple(b),(0,192,255),1,cv.LINE_AA)

def detail(view,source,center,size,width,contours=(),marks=None,estimated=None):
    # All enhancement is confined to the preview copy.
    h,w=source.shape[:2]
    if min(h,w)<size or min(view.shape[:2])<width+24:return
    x,y=np.clip(np.rint(center).astype(int)-size//2,0,[w-size,h-size])
    crop=source[y:y+size,x:x+size].copy()
    lum=cv.cvtColor(crop,cv.COLOR_BGR2YCrCb)
    l=lum[:,:,0]
    l[:]=cv.addWeighted(l,.55,cv.createCLAHE(1.7,(4,4)).apply(l),.45,0)
    zoom=cv.resize(cv.cvtColor(lum,cv.COLOR_YCrCb2BGR),(width,width),interpolation=cv.INTER_CUBIC)
    for c in contours:
        if c is not None:green(zoom,(np.asarray(c)-[x,y])*(width/size),1)
    if estimated is not None:dashed(zoom,(estimated-[x,y])*(width/size))
    if marks is not None:
        for uv in marks:
            cv.circle(zoom,tuple(np.rint((uv-[x,y])*(width/size)).astype(int)),5,(255,230,52),2,cv.LINE_AA)
    view[-width-14:-10,-width-14:-10]=(239,245,249)
    view[-width-12:-12,-width-12:-12]=zoom

def draw_forecast(out,hint,scale):
    """Green is measured. Cyan is the path, amber is a prediction only."""
    def xy(p):return tuple(np.rint(np.array(p)*scale).astype(int))
    center=xy(hint.xy)
    outline=getattr(hint,'housing_outline',None)
    if (outline is not None and getattr(hint,'housing_ns',None)==hint.stamp_ns
            and np.isfinite(outline).all() and len(outline)>=3):
        cv.polylines(out,[np.rint(np.asarray(outline)*scale).astype('i')],True,
                     (255,207,73) if hint.observed else (0,193,255),scale,cv.LINE_AA)
    if len(hint.history)>=2:
        line=np.rint(np.asarray(hint.history)*scale).astype(np.int32)
        cv.polylines(out,[line],False,(220,195,41),scale,cv.LINE_AA)
    future=hint.predict_ahead(.20)
    if future is not None and np.linalg.norm(hint.xy-future)>3:
        cv.arrowedLine(out,center,xy(future),(0,180,250),2*scale,cv.LINE_AA,tipLength=.28)
    if hint.observed:
        cv.circle(out,center,13*scale,(39,234,61),scale,cv.LINE_AA)
        if hint.axis_px is not None and hint.axis_confidence>=.60:
            v=hint.axis_px
            for k in (-1,1):
                cv.line(out,xy(hint.xy+9*k*v),xy(hint.xy+15*k*v),(37,255,65),2*scale,cv.LINE_AA)
    else:
        radius=round(np.clip(10+hint.uncertainty_px,15,49))*scale
        color=(0,184,255) if future is not None else (119,157,189)
        for angle in range(0,360,36):
            cv.ellipse(out,center,(radius,radius),0,angle,angle+20,color,2*scale,cv.LINE_AA)
        cv.drawMarker(out,center,color,cv.MARKER_CROSS,10*scale,scale,cv.LINE_AA)
        origin=(int(np.clip(center[0]+9*scale,4*scale,out.shape[1]-94*scale)),
                int(np.clip(center[1]-9*scale,17*scale,out.shape[0]-6*scale)))
        label=('EST ' if future is not None else 'LAST ')+f'{hint.age_s:.1f}s'
        cv.putText(out,label,origin,cv.FONT_HERSHEY_SIMPLEX,.39*scale,(23,29,35),3*scale,cv.LINE_AA)
        cv.putText(out,label,origin,cv.FONT_HERSHEY_SIMPLEX,.39*scale,color,scale,cv.LINE_AA)

@dataclass
class Snapshot:
    cam:object
    scene:object
    wrist:object
    point:object
    face:object
    held:object
    seat:object=None
    sleeve:object=None
    occupied:bool=False
    forecast:Forecast|None=None
    contact_occluded:bool=False
    estimates:dict|None=None
    def live(self):
        return self.wrist is not None and 0<=self.wrist.age<.38

class Consensus:
    def __init__(self,n,radius):
        self.window=deque(maxlen=n);self.radius=radius
    def add(self,p,stamp):
        if self.window and stamp<=self.window[-1][0]:return None
        if p is None:
            self.window.clear()
            return None
        if self.window and (stamp-self.window[-1][0]>400000000 or
                            np.linalg.norm(self.window[-1][1]-p)>self.radius):
            self.window.clear()
        if not self.window or self.window[-1][0]<stamp:self.window.append((stamp,p))
        if len(self.window)<self.window.maxlen:return None
        pts=np.array([p for _,p in self.window])
        if np.max(np.ptp(pts,axis=0))>self.radius:return None
        return np.median(pts,axis=0)

def _scene_candidates(image,occupied):
    """Only immutable image evidence leaves the worker. No track updates here."""
    if occupied:
        # Never translate a bare port into occupied evidence.
        cue=locate_plugged_global(image)
        return [] if cue is None else [Observation(cue,.99,source="plugged")]
    return [cue for cue in detect_candidates(image,legacy=global_face)
            if supported_port(image,cue)]

def supported_port(image,cue):
    # A cable crossing white paper can produce a dark slit and a false
    # housing below it. Require a real slot in a very dark candidate.
    if cue.source!='port':return True
    x,y=np.rint(cue.xy).astype(int)
    if not (11<=x<629 and 9<=y<468):return False
    face=np.median(image[y-4:y+5,x-6:x+7])
    wall=np.median(image[y+7:y+13,x-5:x+6])
    if face<150 and wall-face>48:
        return housing_valid(image,cue.xy,require_slot=True)
    return True

def _wrist_evidence(image,prediction,occupied,locked):
    held,sleeve=observe_grip(image)
    if occupied and not locked:
        from .occupied import _plugged_proposal
        from .post_safety import inspect_post,hand_on_post
        f=_plugged_proposal(image,prediction)
        if f is not None and not inspect_post(image,f):
            if hand_on_post(image,f):return None,held,sleeve,True
            f=None
    else:
        f=detect(image,prediction,held,sleeve=sleeve)
        if (f is not None and f.edge is None and f.slot and f.rim is not None
            and f.measured_marks==4 and not f.inferred and not f.recenter_only):
            # A full measured face already contains the near pair. Preserve
            # those two current marks for the same-frame sleeve measurement.
            from .observed_motion import chord
            if chord(f) is not None:
                ends=np.asarray(f.corners,float).reshape(2,2,2)
                pair=ends[np.argmax(ends[:,:,1].mean(axis=1))]
                f.edge=pair[pair[:,0].argsort()].copy()
                f.edge_from_full_face=True
        if (occupied and locked and sleeve is not None and
            sleeve.shoulder_observed and sleeve.confidence>=.65 and
            (f is None or f.edge is None)):
            # Once clamped, a measured short pair can remain visible.
            from .occupied import locked_pair
            pair=locked_pair(image,sleeve)
            if pair is not None:f=pair
    if f is not None:
        x,y=np.rint(f.center).astype(int)
        if skin_on_target(image[max(y-18,0):y+19,max(x-25,0):x+26]):
            return None,held,sleeve,True
    return f,held,sleeve

class Tracker:
    def __init__(self,*,parallel=True,wrist_radius_px=40.):
        self.image_tracks=ImageTracks() if options().images else None
        self._step_lock=Lock()
        self.camera_map=None
        self.calibrating=False
        from .wrist_mount import Registration
        self.mount=Registration()
        from .finger_lock import FingerLock
        self.pad_lock=FingerLock()
        self._worker=ThreadPoolExecutor(max_workers=1,thread_name_prefix='usb-scene') if parallel else None
        self.neural_enabled=False
        self.wrist_net=None
        self._cnn_future=None
        self._cnn=None
        self._cnn_worker=None
        self.latest=None
        self.section_preview=None
        self.symmetry_preview=None
        from .model_preview import Overview
        self.overview=Overview()
        self.model_epoch=self._preview_epoch=0
        from .preview_crop import WorkArea
        self.work_area=WorkArea()
        self.world_sample=None
        self.body_preview=None
        self.measured_arm=None
        from .preferences import PreviewOptions
        self.preview_options=PreviewOptions()
        self.changed=Condition()
        self.prediction=None
        self._image_pair=None
        from .observed_motion import ObservationTrack
        self.observation_track=ObservationTrack()
        self._occupied=False
        self._pull_locked=False
        self._task_epoch=self._seen_epoch=0
        self.global_motion=GlobalMotion()
        from .fixture_view import FixtureView
        self.fixture_view=FixtureView()
        self.housing=HousingTrack()
        self.wrist_track=Consensus(2,wrist_radius_px)

    def install_camera_profiles(self,profiles,*,calibrating=False):
        from .camera_map import CameraMap
        mapping=CameraMap(profiles) if profiles and not calibrating else None
        with self._step_lock,self.changed:
            self.camera_map=mapping
            self.calibrating=calibrating
            self.latest=self.prediction=self._image_pair=self.world_sample=None
            self._task_epoch+=1
            self.pad_lock.clear()
            self.overview.clear()
            self.changed.notify_all()
    @property
    def occupied(self):
        return self._occupied
    @occupied.setter
    def occupied(self,value):
        with self.changed:
            if bool(value)!=self._occupied:
                self._occupied=bool(value)
                self._task_epoch+=1
                self.latest=self.prediction=None
                self.changed.notify_all()

    @property
    def pull_locked(self):
        return self._pull_locked

    @pull_locked.setter
    def pull_locked(self,value):
        with self.changed:
            if bool(value)!=self._pull_locked:
                self._pull_locked=bool(value)
                if self._occupied:
                    self._task_epoch+=1
                    self.latest=self.prediction=None
                    self.changed.notify_all()

    def close(self):
        """Release the optional worker after observation stops."""
        with self._step_lock:
            if self._cnn_worker is not None:
                self._cnn_worker.shutdown(wait=True)
                self._cnn.close()
                self._cnn_worker=None
            if self._worker is not None:
                self._worker.shutdown(wait=True)
                self._worker=None

    def next_after(self,cam,stamp):
        def fresh():
            s=self.latest
            return s is not None and s.cam is cam and s.live() and s.wrist.ns>stamp
        with self.changed:
            if self.changed.wait_for(fresh,.04):return self.latest
        return None

    def step(self,cam):
        # A busy caller already owns one pair. Never queue captures or let an
        # overlapping poll commit an older pair after the newer snapshot.
        if not self._step_lock.acquire(blocking=False):return None
        try:return self._step(cam)
        finally:self._step_lock.release()

    def _step(self,cam):
        with self.changed:
            epoch=self._task_epoch
            locked=self._pull_locked
            occupied=self._occupied
            prior=self.latest
        a,b=cam.pair_now(),cam.wrist_now()
        if self._seen_epoch!=epoch or (prior is not None and prior.cam is not cam):
            self._seen_epoch=epoch
            self._image_pair=None
            self.observation_track.reset()
            self.global_motion.reset()
            from .fixture_view import FixtureView
            self.fixture_view=FixtureView()
            self.housing=HousingTrack()
            self.wrist_track.window.clear()
            self.prediction=None
            prior=None
        if prior and prior.wrist is not None and b is not prior.wrist:
            if (b is None or getattr(b,"generation",0)!=getattr(prior.wrist,"generation",0)
                or b.ns-prior.wrist.ns>400_000_000):
                self.wrist_track.window.clear()
                self._image_pair=None
                self.observation_track.reset()
                self.prediction=None
            elif b.ns<=prior.wrist.ns:
                b=prior.wrist if prior.live() else None
        if prior and prior.scene is not None and a is not prior.scene:
            if (a is None or getattr(a,'generation',0)!=getattr(prior.scene,'generation',0)
                or a.ns-prior.scene.ns>400_000_000):
                self.global_motion.reset()
                self.housing=HousingTrack()
            elif a.ns<=prior.scene.ns:
                a=prior.scene if prior.scene.age<.22 else None
        if prior and a is prior.scene and b is prior.wrist:return None
        p=f=held=sleeve=forecast=None
        scene_live=a is not None and 0<=a.age<.30
        new_scene=scene_live and (prior is None or a is not prior.scene)
        new_wrist=b is not None and (prior is None or b is not prior.wrist)
        if new_wrist:
            active=self.mount.active
            b=self.mount.frame(cam,b)
            if active!=self.mount.active:
                self.prediction=self._image_pair=self.world_sample=None
                self.observation_track.reset()
                self.wrist_track.window.clear()
                self.overview.clear()
                self.pad_lock.clear()
        if self.calibrating:
            # Publish the original full colour buffers. A printed grid must
            # never initialise an insertion target or a gripped cable.
            with self.changed:
                if epoch!=self._task_epoch:return None
                self.latest=Snapshot(cam,a,b,None,None,None,occupied=occupied)
                self.changed.notify_all()
                return self.latest
        if self.camera_map is not None:
            if new_wrist:b=self.camera_map.apply("wrist",b,self.mount)
            if new_scene:a=self.camera_map.apply("scene",a)
        prediction=self.prediction
        local=False
        if (prediction is None and new_wrist and not occupied and self._image_pair is not None
            and prior is not None and prior.wrist is not None and prior.face is not None
            and not getattr(prior,'contact_occluded',False)
            and 0<b.ns-prior.wrist.ns<95_000_000 and 0<=b.age<.20):
            when,anchor=self._image_pair
            if (0<b.ns-when<=190_000_000 and anchor is not None and
                getattr(prior.face,'edge',None) is not None and
                np.max(np.linalg.norm(prior.face.edge-anchor.edge,axis=1))<8.):
                # A short-lived crop prior only. Both current marks are
                # remeasured by tracked_edge. A failed crop falls back to
                # the original full pass, without a synthetic prior.
                prediction=copy(prior.face)
                prediction.crop_only=True
                local=True
        contact_occluded=False
        future=None
        pending=None
        prior_forecast=prior.forecast if prior is not None else None
        needs_scene_help=(prior_forecast is None or not prior_forecast.observed
                          or prior_forecast.source.startswith('cnn_'))
        if new_scene and self.neural_enabled and not occupied and needs_scene_help:
            if self._cnn_worker is None:
                from .scene_net import SceneNet
                self._cnn=SceneNet()
                self._cnn_worker=ThreadPoolExecutor(max_workers=1,thread_name_prefix='scene-cnn')
            if self._cnn_future is None or self._cnn_future.done():
                pending=self._cnn_future=self._cnn_worker.submit(self._cnn.infer,a.image)
        if new_scene:
            if new_wrist and self._worker is not None:
                future=self._worker.submit(_scene_candidates,a.image,occupied)
            else:
                sightings=_scene_candidates(a.image,occupied)
        elif scene_live:
            p,forecast=prior.point,prior.forecast
        elif a is not None:
            self.global_motion.reset()
        if new_wrist:
            try:
                observation=_wrist_evidence(b.image,prediction,occupied,locked)
                f,held,sleeve=observation[:3]
                contact_occluded=len(observation)==4 and observation[3]
            except BaseException:
                # An exception must not leave a second image queued on retry.
                if future is not None:wait((future,))
                raise
        elif b is not None:
            f,held,sleeve=prior.face,prior.held,getattr(prior,"sleeve",None)
            contact_occluded=getattr(prior,'contact_occluded',False)
        if future is not None:sightings=future.result()
        if pending is not None and self.neural_enabled and not pending.done() and not any(
            s.confidence>=.945 for s in sightings):
            wait((pending,),timeout=.006)
        if pending is not None and pending.done() and self.neural_enabled:
            from .scene_net import select
            try:sightings=select(a.image,pending.result(),sightings,a.ns)
            except (ValueError,TypeError,ArithmeticError,cv.error):pass
        if self._task_epoch!=epoch:return None
        # All temporal state still has a single writer and exposure order.
        if new_scene:
            if not occupied:
                sightings=self.fixture_view.refine(a.image,sightings,a.ns)
            p,forecast=self.global_motion.update(a.ns,sightings,a.image)
        if new_wrist:
            if not occupied and not contact_occluded:
                sleeve=self.pad_lock.measure(cam,b,sleeve)
                if held is None and self.neural_enabled and self.wrist_net is not None:
                    self.wrist_net.send_frame(b)
                    from .joint_grip import refine
                    try:
                        found=refine(b,sleeve,self.wrist_net.result,prior.wrist if prior else None)
                        if found is not None:held,sleeve=found
                    except (TypeError,IndexError,ValueError,ArithmeticError,cv.error):pass
            else:self.pad_lock.clear()
            f=self.observation_track.accept(f,b.ns,self.prediction)
            if not local:
                self._image_pair=((b.ns,f) if (not occupied and f is not None and
                    getattr(f,'edge',None) is not None and getattr(f,'measured_marks',0)>=2
                    and not getattr(f,'recenter_only',False) and getattr(f,'radius',1.)<.50
                    and not getattr(f,'terminal_only',False)
                    and getattr(f,'housing',None) is None) else None)
            point=self.wrist_track.add(None if f is None else f.center,b.ns)
            if (point is None and not getattr(f,'terminal_only',False)
                and (self.prediction is None or getattr(f,"recenter_only",False))):f=None
        seat=prior.seat if prior and b is prior.wrist else (
            contact(b.image,f.edge,b.ns,sleeve=sleeve) if f is not None and f.edge is not None and not getattr(f,"recenter_only",False) else None)
        result=Snapshot(cam,a,b,p,f,held,seat,sleeve,occupied,forecast,contact_occluded)
        if self.image_tracks is not None:
            result.estimates=self.image_tracks.observe(result,(epoch,self.model_epoch,self.mount.active))
        with self.changed:
            # A controller handoff during inference invalidates the result.
            if epoch!=self._task_epoch:return None
            self.latest=result
            self.changed.notify_all()
            return self.latest
    def preview(self,s,*,include_model=True,full_wrist=False):
        prefs=self.preview_options
        # Only annotated copies are translated. Raw detections/frames remain
        # the sole inputs to contact, release, slip and identity checks.
        overlay=getattr(s,"estimates",None) or {}
        sg,wr,gp=(overlay.get(k) for k in ("scene","wrist","grip"))
        info=dict(frames=True,sceneNote="等待全局新帧",wristNote="等待腕部新帧")
        try:
            if include_model:
                epoch=self.model_epoch
                if self._preview_epoch!=epoch:
                    self.overview.clear()
                    self._preview_epoch=epoch
                world=self.world_sample
                if getattr(world,'display_epoch',epoch)!=epoch:world=None
                fields=self.overview.fields(s,world,self.measured_arm)
                if self.model_epoch==epoch:info.update(fields)
        except (ArithmeticError,ValueError,TypeError,AttributeError,KeyError,IndexError,RuntimeError):
            info.update(modelLive=False,modelNote="等待新姿态",modelSource="参考")
        if s.scene is not None:
            native=getattr(s.scene,"native_color",None)
            source=s.scene.image if native is None else native
            scale=source.shape[1]//640
            out=source.copy()
            center=s.point if sg is None else sg.value
            if sg is not None and not sg.measured:
                cv.circle(out,tuple(np.rint(sg.value*scale).astype(int)),12*scale,(0,184,255),scale,cv.LINE_AA)
            elif not overlay.get("scene_rejected") and s.point is not None and 5<=s.point[0]<635 and 4<=s.point[1]<476:
                raw_u,raw_v=np.rint(s.point).astype(int)
                u,v=np.rint(center).astype(int)
                roi=cv.cvtColor(s.scene.image[raw_v-4:raw_v+5,raw_u-5:raw_u+6],cv.COLOR_BGR2GRAY)
                cs=cv.findContours(np.uint8(roi.astype(float)<np.median(roi)-16),cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)[0]
                if s.occupied:
                    cv.circle(out,(int(u*scale),int(v*scale)),10*scale,(244,207,35),scale,cv.LINE_AA)
                elif cs:
                    c=min(cs,key=lambda c:np.linalg.norm(np.mean(c.reshape(-1,2),0)-[5,4]))
                    cv.drawContours(out,[(cv.convexHull(c)+np.array([u-5,v-4],np.int32))*scale],0,(45,255,43),scale,cv.LINE_AA)
                if prefs.detail:detail(out,source,np.array(center)*scale,58*scale,132*scale)
            scene_label=("全局粗定位" if s.point is not None else "搜索充电器")
            if s.occupied:scene_label="带线充电器 · 粗定位" if s.point is not None else "搜索带线充电器"
            # Overlay and caption must agree about freshness for this image.
            if overlay.get("scene_rejected"):
                scene_label="目标跳变 · 等待重捕获"
            elif sg is not None and not sg.measured:
                scene_label="短时暂留 · 非实测"
            elif s.forecast is not None and s.scene.age<.30:
                hint=s.forecast
                if sg is not None and hint.observed and isinstance(hint,Forecast):
                    hint=replace(hint,xy=sg.value)
                if prefs.forecast:
                    draw_forecast(out,hint,scale)
                if hint.observed:
                    scene_label=("带线" if s.occupied else "")+f"实测 · {np.linalg.norm(hint.velocity):.0f} px/s"
                elif (hint.source=='housing' and getattr(hint,'housing_ns',None)==hint.stamp_ns):
                    scene_label=f"外壳跟踪 · 遮挡 {hint.age_s:.2f} s"
                elif hint.predict_ahead(0.) is not None:
                    scene_label=f"遮挡估计 · {hint.age_s:.2f} s"
                else:
                    scene_label=f"末次位置 · {hint.age_s:.1f} s · 待重捕获"
            info.update(scene=out,sequence=s.scene.seq,sceneNote=("高清 · " if native is not None else "")+scene_label)
        if s.wrist is not None:
            f=None if overlay.get("wrist_rejected") else s.face
            out=s.wrist.image.copy()
            if wr is not None:
                if not wr.measured:
                    f=None
                    cv.circle(out,tuple(np.rint(wr.value).astype(int)),16,(0,184,255),2,cv.LINE_AA)
                elif f is not None:
                    offset=wr.value-np.asarray(f.center)
                    f=copy(f)
                    for attr in ("center","corners","edge","rim","outline_px","post_top"):
                        value=getattr(f,attr,None)
                        if value is not None and np.shape(value)[-1:]==(2,):
                            setattr(f,attr,np.asarray(value)+offset)
            estimated=projected_outline(f)
            dashed(out,estimated)
            if f is not None:green(out,f.rim)
            grip=s.held
            arm=self.measured_arm
            key=(id(s.cam),self.model_epoch,getattr(s.wrist,"generation",0),self._task_epoch)
            if (not arm or not getattr(arm,'grip_loaded',False) or
                getattr(self,'_lip_key',None)!=key or abs(arm.opening-getattr(self,'_lip_width',0.))>.012):
                self._lip_lock=None
            if arm and getattr(arm,'grip_loaded',False) and self._lip_lock is None and (
                    getattr(grip,'confidence',0.)>=.78 and not getattr(grip,'foreshortened',True)):
                self._lip_key,self._lip_width,self._lip_lock=key,arm.opening,grip
            if self._lip_lock is not None:grip=self._lip_lock
            if overlay.get("grip_rejected"):
                grip=None
            elif gp is not None and not gp.measured:
                grip=None
                cv.circle(out,tuple(np.rint(gp.value).astype(int)),11,(0,184,255),2,cv.LINE_AA)
            elif gp is not None and grip is not None and grip is s.held:
                grip=(np.asarray(grip[0])+gp.value-np.asarray(grip[1]),gp.value)
            if grip is not None:green(out,grip[0])
            label="看见插口" if f and f.rim is not None else "黄虚线 · 孔位推算" if estimated is not None else "端面推算" if f else "搜索插口"
            if getattr(f,'plugged',False):
                label="已插线头 · 套管与端面"
                a,b=np.rint([f.center,f.post_top]).astype(int)
                cv.line(out,tuple(a),tuple(b),(220,210,20),2,cv.LINE_AA)
                for pt in f.corners[list(getattr(f,'post_indices',(0,1,2,3)))]:
                    cv.circle(out,tuple(np.rint(pt).astype(int)),6,(255,230,52),2,cv.LINE_AA)
            if f is not None and getattr(f,'outline_px',None) is not None:
                if prefs.forecast:dashed(out,f.outline_px)
                label="外缘定位 · 取景参考"
            if f is not None and f.recenter_only:label="边缘候选 · 待移正复测"
            if s.seat is not None and s.seat.flush:label="套管贴近端面 · 待核实行程"
            if prefs.sections and getattr(self,'body_preview',None) is not None:
                from .body_shape import paint
                paint(out,s,self.body_preview)
            center=self.work_area.detail_center(s,(self.model_epoch,self._task_epoch))
            info.update(self.work_area.crop(s,out,include_detail=not full_wrist))
            view=out if full_wrist else cv.resize(out,(960,540),interpolation=cv.INTER_AREA)
            if prefs.detail and center is not None:
                detail(view,s.wrist.image,center,274,524 if full_wrist else 262,
                    (f.rim if f else None,grip[0] if grip is not None else None),
                    f.edge if f else None,estimated)
            section=getattr(self,'section_preview',None)
            if (prefs.sections and section is not None and not s.occupied and
                    0<=s.wrist.ns-section[0]<150_000_000 and s.wrist.age<.25):
                stamp,(port,plug),mode,source=section[:4]
                # Show the model on its own grid, never paste stale projected
                # positions over the live fingers or treat them as input.
                panel=np.empty((188,180,3),dtype=np.uint8);panel[:]=(48,38,25)
                mid=.5*(port.min(0)+port.max(0))
                scale=min(2.75,125./max(10.,np.ptp(port,axis=0).max()))
                for points,color in ((port,(110,222,85)),(plug,(50,172,255))):
                    curve=np.rint((points-mid)*scale+[90.,96.]).astype(np.int32)
                    cv.polylines(panel,[curve],True,color,2,cv.LINE_AA)
                cv.putText(panel,"RIM   /   PLUG",(16,19),cv.FONT_HERSHEY_SIMPLEX,.54,(240,240,240),1,cv.LINE_AA)
                text="EDGE" if source=='housing' else "MODEL"
                if len(section)>4:
                    clearance,gap=section[4]
                    text+=f' Z {gap:+.2f}mm'
                    cv.putText(panel,f'MIN {clearance:+.2f}mm',(12,157),cv.FONT_HERSHEY_SIMPLEX,.43,
                               (60,160,255) if clearance<0 else (120,230,100),1,cv.LINE_AA)
                cv.putText(panel,text,(10,179),cv.FONT_HERSHEY_SIMPLEX,.43,(228,212,184),1,cv.LINE_AA)
                if full_wrist:
                    view[-404:-28,28:388]=cv.resize(panel,(360,376),interpolation=cv.INTER_LINEAR)
                else:
                    view[-202:-14,14:194]=panel
                label=("外壳跟踪" if source=='housing' else "孔缘定位" if source=='rim' else "标记定位")+" · 绿孔口 橙插头"
                if mode in ('immersed','near_seat'):label="金属没入 · 套管跟踪"
            elif s.held is not None:
                from .pickup_start import evidence
                _,reason=evidence(s,self.overview.cfg)
                label+=" · "+reason
            sym=getattr(self,'symmetry_preview',None)
            if (prefs.measurements and sym is not None and not s.occupied and f is not None and
                s.wrist.age<.20 and 0<=s.wrist.ns-sym[0]<100_000_000):
                _,l,r,offset=sym
                cv.putText(view,f'L {l:.1f}  R {r:.1f} px   d {offset:+.3f}',(19,35),
                           cv.FONT_HERSHEY_SIMPLEX,.65,(12,21,28),4,cv.LINE_AA)
                cv.putText(view,f'L {l:.1f}  R {r:.1f} px   d {offset:+.3f}',(19,35),
                           cv.FONT_HERSHEY_SIMPLEX,.65,(75,230,255),1,cv.LINE_AA)
            if (s.seat is not None and s.seat.obstructed) or getattr(s,'contact_occluded',False):
                label="操作区遮挡 · 视野恢复后继续"
            if self.work_area.retained:label+=" · 取景中心暂留"
            if overlay.get("wrist_rejected") or overlay.get("grip_rejected"):
                label="测量跳变 · 等待重捕获"
            if any(x is not None and not x.measured for x in (wr,gp)):
                label+=" · 黄圈暂留，非实测"
            info.update(wrist=view,wristNote=("夹持锁定 · "+label if self._lip_lock is not None else label))
        return info
