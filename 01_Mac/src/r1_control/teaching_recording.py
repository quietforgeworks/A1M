"""Concurrent, bounded capture of teaching video and controller receipts."""
from datetime import datetime
import json
from numbers import Integral
from pathlib import Path
from queue import Empty, Full, Queue
from tempfile import TemporaryDirectory
from threading import Event, Lock, Thread
from zipfile import ZipFile, ZIP_DEFLATED
import time

import cv2 as cv


def json_default(value):
    return value.tolist() if hasattr(value, "tolist") else str(value)


class TeachingRecording:
    def __init__(self, desktop, notify, *, fps=30, autostart=True):
        self.desktop, self.notify = Path(desktop), notify
        self.fps = fps
        self.frames = Queue(maxsize=20)
        self.messages = Queue(maxsize=2000)
        # Triggered snapshots are independent of paired video admission.
        # The camera publishes a new immutable array for each exposure.
        self.triggers = Queue(maxsize=4)
        self._trigger_gate = Lock()
        self._trigger_count = 0
        self._trigger_unreported = 0
        self._video_available = False
        self.stopped = Event()
        self.last_wrist_ns = None
        self.dropped = 0
        self.started = datetime.now().astimezone()
        self.worker = Thread(target=self._write, name="marker-teaching-recorder", daemon=False)
        if autostart:self.start()

    def start(self):
        self.worker.start()

    def capture(self, scene, wrist):
        if self.stopped.is_set():
            return
        if scene is None or wrist is None or abs(scene.ns-wrist.ns) > 150_000_000:
            return
        if self.last_wrist_ns is not None and wrist.ns <= self.last_wrist_ns:
            return
        # A backlog must not spend vision-loop time copying another 7 MB.
        if self.frames.full():
            self.dropped += 1
            return
        try:
            self.frames.put_nowait((scene.ns, wrist.ns, scene.image.copy(), wrist.image.copy()))
            self.last_wrist_ns = wrist.ns
        except Full:
            self.dropped += 1

    def event(self, event):
        if not self.stopped.is_set():
            try:
                self.messages.put_nowait({"time_ns":time.time_ns(),"monotonic_ns":time.monotonic_ns(),**event})
            except Full:
                self.dropped += 1

    def wrist_trigger(self, record, wrist):
        """Hand the exact decision frame to the recorder, without encoding or copying."""
        if (self.stopped.is_set() or record.get('event')!='usb_job'
                or record.get('stage')!='withdraw_view_lost'):
            return
        fields=record['data']
        stamp=fields.get('stamp')
        actual=getattr(wrist,'ns',None)
        image=getattr(wrist,'image',None)
        reason=None
        if wrist is None:reason='no_wrist'
        elif not isinstance(stamp,Integral) or isinstance(stamp,bool) or stamp<=0:reason='invalid_stamp'
        elif not isinstance(actual,Integral) or actual!=stamp:reason='stamp_mismatch'
        elif fields.get('sequence') is not None and fields['sequence']!=getattr(wrist,'seq',None):
            reason='sequence_mismatch'
        elif fields.get('generation') is not None and fields['generation']!=getattr(wrist,'generation',None):
            reason='generation_mismatch'
        elif getattr(image,'shape',None)!=(1080,1920,3) or getattr(image,'dtype',None)!='uint8':
            reason='invalid_image'
        # Serialize only admission with stop. The worker performs all image
        # operations outside this short section, and neither queue waits.
        with self._trigger_gate:
            if self.stopped.is_set():return
            self._trigger_count+=1
            meta=dict(index=self._trigger_count,requested_ns=stamp,observed_ns=actual,
                      source='tracker_wrist_bgr',status='missing',reason=reason)
            item=dict(record,time_ns=time.time_ns(),monotonic_ns=time.monotonic_ns(),trigger_wrist=meta)
            if reason is None:
                try:
                    self.triggers.put_nowait((item,image))
                    return
                except Full:
                    meta['reason']='trigger_queue_full'
            try:self.messages.put_nowait(item)
            except Full:
                self._trigger_unreported+=1
                self.dropped+=1

    @staticmethod
    def _save_trigger(directory,item,image):
        meta=item['trigger_wrist']
        path=directory/f"触发腕帧_{meta['index']:04d}_{meta['requested_ns']}.png"
        try:
            ok,png=cv.imencode('.png',image,[cv.IMWRITE_PNG_COMPRESSION,1])
            if not ok:raise ValueError('PNG')
            path.write_bytes(memoryview(png))
        except (OSError,ValueError,cv.error):
            meta['reason']='image_write_failed'
        else:
            meta.update(status='saved',reason=None,file=path.name,width=1920,height=1080)

    def stop(self):
        with self._trigger_gate:
            self.stopped.set()

    def _write(self):
        try:
            with TemporaryDirectory(prefix="r1-teaching-") as directory:
                self._collect(Path(directory))
                output = self._publish(Path(directory))
        except Exception as error:
            self.notify("error", str(error))
        else:
            self.notify("done", str(output))

    def _collect(self, directory):
        encoders = [
            cv.VideoWriter(str(directory/name), cv.VideoWriter_fourcc(*"mp4v"), self.fps, size)
            for name,size in (("全局.mp4",(640,480)), ("腕部.mp4",(1920,1080)))
        ]
        names = ("scene", "wrist")
        count = 0
        start = time.monotonic_ns()
        first_wrist = None
        last_images = None
        exposures = 0
        saved = 0
        def line(handle, item):
            row=json.dumps(item, ensure_ascii=False, default=json_default)+"\n"
            handle.write(row)
            if 'trigger_wrist' in item:
                with (directory/"触发腕帧.jsonl").open('a',encoding='utf-8') as index:
                    index.write(row)
        try:
            if not all(writer.isOpened() for writer in encoders):
                raise RuntimeError("无法初始化两路视频编码器")
            with (directory/"状态与动作.jsonl").open("w", encoding="utf-8") as events, (
                    directory/"帧时间.jsonl").open("w",encoding="utf-8") as timeline:
                from .rev123 import VERSION, BACKEND
                line(events,dict(event="recording_format",version=VERSION,controller=BACKEND,
                    wrist_time="presentation_timestamp_on_host_uptime",motor_columns=["q_rad","dq_rad_s","tau_ff_nm","kp","kd"],
                    fps=self.fps,scene_size=[640,480],wrist_size=[1920,1080]))
                while (not self.stopped.is_set() or not self.frames.empty()
                        or not self.messages.empty() or not self.triggers.empty()):
                    try:
                        item,image=self.triggers.get_nowait()
                    except Empty:
                        pass
                    else:
                        self._save_trigger(directory,item,image)
                        del image
                        saved+=int(item['trigger_wrist']['status']=='saved')
                        line(events,item)
                    while True:
                        try:
                            line(events, self.messages.get_nowait())
                        except Empty:
                            break
                    try:
                        delay=0 if self.stopped.is_set() or not self.triggers.empty() else .06
                        scene_ts, wrist_ts, scene, wrist = self.frames.get(timeout=delay)
                    except Empty:
                        continue
                    # Match MP4 frame zero to the first exposure even if
                    # compressor startup and camera delivery are asynchronous.
                    if first_wrist is None:
                        first_wrist = wrist_ts
                    exposures += 1
                    target = max(count, round((wrist_ts-first_wrist)*self.fps/1e9))
                    while count <= target:
                        real = count == target
                        if real:
                            last_images = [scene,wrist]
                        for writer, frame in zip(encoders,last_images):
                            writer.write(frame)
                        timestamps = dict(zip(names, (scene_ts, wrist_ts))) if real else {}
                        line(timeline, dict(frame=count, real=real, **timestamps))
                        count += 1
                line(events, dict(event="recording_end", frames=count, dropped=self.dropped,
                                  first_wrist_ns=first_wrist,real_frames=exposures,
                                  repeated_frames=count-exposures,
                                  trigger_saved=saved,trigger_missing=self._trigger_count-saved,
                                  trigger_unreported=self._trigger_unreported,
                                  start_wall=self.started.isoformat(), start_monotonic_ns=start))
        finally:
            for writer in encoders:
                writer.release()
        if not count and not self._trigger_count:
            raise RuntimeError("录制期间未取得两路有效相机帧")
        self._video_available=bool(count)

    def _publish(self, directory):
        stem = self.started.strftime("%Y-%m-%d")+"_教学参考"
        suffix = 1
        while True:
            name = stem if suffix == 1 else f"{stem}_{suffix}"
            target = self.desktop/(name+".zip")
            if not target.exists():
                break
            suffix += 1
        # Complete the archive before making its final name visible.
        with TemporaryDirectory(prefix=".r1-teaching-", dir=self.desktop) as staging:
            archive = Path(staging)/target.name
            with ZipFile(archive, "w", compression=ZIP_DEFLATED) as output:
                for file in sorted(directory.iterdir()):
                    if file.suffix=='.mp4' and not self._video_available:continue
                    output.write(file, arcname=f"{name}/{file.name}")
            with ZipFile(archive) as checked:
                if checked.testzip() is not None:
                    raise RuntimeError("教学参考压缩包校验失败")
            import os
            os.link(archive, target)
        return target
