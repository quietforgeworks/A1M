"""Latest-only local USB cameras; the same source feeds Web and MCP."""
from pathlib import Path
from threading import Condition,Thread
import os
import struct
import subprocess
import time

ROOT=Path(__file__).resolve().parents[2]

_TIMED_FRAME = 0x8000_0000


def read_camera_packet(stream):
    """Read legacy JPEG or the opt-in wrist packet with a host timestamp."""
    header=stream.read(8)
    if not header:
        return None
    if len(header)!=8:
        raise ValueError("相机帧头不完整")
    length,mark=struct.unpack(">II",header)
    if not 3<=length<=5_000_000:
        raise ValueError("相机帧尺寸错误")
    captured_ns=None
    if mark&_TIMED_FRAME:
        timestamp=stream.read(8)
        if len(timestamp)!=8:
            raise ValueError("腕部相机时间戳不完整")
        captured_ns=struct.unpack(">Q",timestamp)[0]
    data=stream.read(length)
    if len(data)!=length:
        return None
    if not (data.startswith(b"\xff\xd8\xff") and data.endswith(b"\xff\xd9")):
        raise ValueError("相机未返回 JPEG")
    return data,captured_ns


class UsbWebCamera:
    mock=False
    depth_supported=False
    exists=True
    reader_stall_s=3.0
    demand_idle_s=7.0
    watcher_poll_s=.25
    retry_s=1.5

    def __init__(self,name,role,helper,label,device):
        self.name,self.role,self.helper,self.label,self.device=name,role,helper,label,device
        self.cv=Condition()
        self.worker=None
        self.proc=None
        self.frame=None
        self.demand=0.
        self.last_fail=0.
        self.error=None
        self.epoch=0

    def get_frame(self,timeout_s=2.5):
        frame=self.get_timed_frame(timeout_s)
        return frame[0] if frame else None

    def get_timed_frame(self,timeout_s=2.5):
        start=time.monotonic()
        with self.cv:
            self.demand=start
            epoch=self.epoch
            end=start+timeout_s
            while epoch==self.epoch and time.monotonic()<end:
                now=time.monotonic()
                if self.frame and self.frame[0]>start and now-self.frame[0]<.5:
                    return self.frame[1],self.frame[2]
                retry_at=self.last_fail+self.retry_s if self.last_fail else 0.
                if self.worker is None and now>=retry_at:
                    self.worker=Thread(target=self._read,args=(epoch,),daemon=True)
                    self.worker.start()
                interval=max(0.,end-now)
                if self.worker is None:
                    interval=min(interval,max(0.,retry_at-now))
                self.cv.wait(interval)
        return None

    def capture_command(self):
        command=[str(self.helper)]
        if self.role=="wrist" and Path(self.helper).name=="R1WristCamera":
            command.append("--timed-stream")
        return command

    def _read(self,generation):
        p=None; diagnostics=bytearray(); drain=None
        try:
            with self.cv:
                if generation!=self.epoch:return
                command=self.capture_command()
                self.proc=p=subprocess.Popen(command,stdin=subprocess.DEVNULL,
                    stdout=subprocess.PIPE,stderr=subprocess.PIPE,bufsize=0)
            # Drain diagnostics concurrently: a full stderr pipe blocks the JPEG producer.
            def consume():
                try:
                    with p.stderr as errors:
                        for chunk in iter(lambda:errors.read(4096),b""):
                            diagnostics.extend(chunk)
                            del diagnostics[:-1024]
                except (OSError,ValueError):pass
            drain=Thread(target=consume,daemon=True)
            drain.start()
            opened_at=time.monotonic()
            last_valid_frame_at=opened_at
            def reap():
                while p.poll() is None:
                    time.sleep(self.watcher_poll_s)
                    with self.cv:
                        now=time.monotonic()
                        expired=(generation!=self.epoch or now-self.demand>self.demand_idle_s)
                        stalled=not expired and now-last_valid_frame_at>self.reader_stall_s
                        if stalled and self.proc is p:
                            self.error="腕部相机未返回完整新帧，正在恢复"
                            self.frame=None
                            self.cv.notify_all()
                    if expired or stalled:
                        # The reader may be blocked in BufferedReader.read(); stopping
                        # the child, not a shared service, unblocks this wrist stream.
                        try:
                            p.terminate()
                            p.wait(timeout=.5)
                        except subprocess.TimeoutExpired:
                            try:p.kill()
                            except ProcessLookupError:pass
                        except ProcessLookupError: pass
                        return
            Thread(target=reap,daemon=True).start()
            import io
            with io.BufferedReader(p.stdout) as stream:
                while True:
                    packet=read_camera_packet(stream)
                    if packet is None:break
                    data,captured_ns=packet
                    received_ns=time.monotonic_ns()
                    if captured_ns is not None and not 0<=received_ns-captured_ns<400_000_000:
                        continue
                    with self.cv:
                        if generation!=self.epoch:break
                        last_valid_frame_at=received_ns*1e-9
                        self.frame=(last_valid_frame_at,data,captured_ns)
                        self.error=None
                        self.cv.notify_all()
        except (OSError,ValueError) as e:
            with self.cv:
                if generation==self.epoch:self.error=str(e)
        finally:
            if p:
                if p.poll() is None:
                    try:p.terminate()
                    except ProcessLookupError:pass
                try:p.wait(timeout=2.5)
                except subprocess.TimeoutExpired:
                    p.kill();p.wait()
                if drain is not None:drain.join(.25)
                error=bytes(diagnostics).decode(errors="replace").strip()
                with self.cv:
                    if error and generation==self.epoch:self.error=error.splitlines()[-1]
            with self.cv:
                self.proc=self.worker=self.frame=None
                self.last_fail=time.monotonic() if self.error else 0.
                self.cv.notify_all()

    def mjpeg_generator(self):
        with self.cv:g=self.epoch
        while g==self.epoch:
            b=self.get_frame()
            if b:yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n"+b+b"\r\n"
            time.sleep(.08 if b else .5)

    def close(self):
        with self.cv:
            self.epoch+=1
            self.frame=None
            self.demand=0.
            self.cv.notify_all()
            p=self.proc
        if p and p.poll() is None:
            try:p.terminate()
            except ProcessLookupError:pass

    def info(self):
        with self.cv:
            return dict(name=self.name,role=self.role,label=self.label,device=self.device,exists=True,
                active=bool(self.frame and time.monotonic()-self.frame[0]<.55),mock=False,
                error=self.error,depth_supported=False,depth_exists=False)

def defaults():
    if os.uname().sysname!="Darwin" or not (ROOT/"astra_bridge.py").exists():
        return {}
    return {
        "scene":UsbWebCamera("scene","scene",ROOT/"astra_bridge.py","Orbbec ASTRA S · USB","2bc5:0402"),
        "arm3":UsbWebCamera("arm3","wrist",ROOT/"R1WristCamera","HJ 腕部相机 · USB","0c45:636b"),
    }
