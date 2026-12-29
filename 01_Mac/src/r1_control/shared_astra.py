"""Single RGB-D worker with demand leases; never competes with desktop."""
import json,os,subprocess,sys,tempfile,time
from pathlib import Path
from threading import RLock,Thread
ROOT=Path(__file__).resolve().parents[2]
ASTRA = Path(os.environ.get("R1_ASTRA_TOOLS", str(ROOT / "相机运行时" / "ASTRA_S")))
PY = os.environ.get("R1_ASTRA_PYTHON", sys.executable)
class SharedAstra:
    name="scene";role="scene";label="Orbbec ASTRA S · 共享 USB";device="2bc5:0402"
    exists=True;mock=False;depth_supported=False
    reader_stall_s=4.0;watch_poll_s=.2;retry_s=1.5
    def __init__(self,rgb_only=False):
        self.rgb_only=True
        self.lock=RLock();self.owner=None;self.eye=None;self.demand=0.;self.retry=0.;self.epoch=0
    def acquire(self):
        with self.lock:
            self.demand=time.monotonic()
            if self.owner is not None:return self.eye if self.owner.poll() is None else None
            if self.demand<self.retry:return None
            temp=tempfile.TemporaryDirectory(prefix="r1-shared-rgbd-")
            self.eye=eye=Path(temp.name)/"eye"
            try:p=self.owner=subprocess.Popen([PY,"-I",str(ROOT/"scene_capture.py"),str(eye)],
                env=dict(os.environ,R1_LOOP="1",R1_SCENE_MODE="rgb",R1_REPRO_ASTRA_TOOLS=str(ASTRA)),stdin=subprocess.DEVNULL)
            except OSError:
                temp.cleanup();self.eye=None;self.retry=time.monotonic()+2;return None
            Thread(target=self._watch,args=(p,eye,temp),daemon=True).start()
            return eye
    def _watch(self,p,eye,temp):
        last_valid=time.monotonic();stalled=False
        try:
            while p.poll() is None:
                time.sleep(self.watch_poll_s)
                with self.lock: active=self.owner is p and time.monotonic()-self.demand<9
                now=time.monotonic()
                if active and self._read(eye):
                    last_valid=now
                stalled=active and now-last_valid>self.reader_stall_s
                if not active or stalled:
                    self._end(p,eye)
                    try:p.wait(timeout=6)
                    except subprocess.TimeoutExpired:
                        p.terminate()
                        try:p.wait(timeout=4)
                        except subprocess.TimeoutExpired:p.kill();p.wait()
                    break
        finally:
            with self.lock:
                if self.owner is p:
                    self.owner=self.eye=None
                    if stalled or p.returncode:self.retry=time.monotonic()+self.retry_s
            temp.cleanup()
    @staticmethod
    def _end(p,eye):
        if p.poll() is not None:return
        try:
            if eye and eye.exists():(eye/"end").touch()
            else:p.terminate()
        except FileNotFoundError:
            if p.poll() is None:
                try:p.terminate()
                except ProcessLookupError:pass
        except ProcessLookupError:pass
    @staticmethod
    def _read(eye,after=0):
        try:
            m=json.loads((eye/"now.json").read_text());ns=m["received"]
            if ns>after and 0<=time.monotonic_ns()-ns<350_000_000:
                b=(eye/("%06d.jpg"%m["seq"])).read_bytes()
                if b.startswith(b"\xff\xd8\xff") and b.endswith(b"\xff\xd9"):return b
        except (OSError,ValueError,KeyError,TypeError):pass
    def get_frame(self,timeout_s=2.5):
        after=time.monotonic_ns();end=time.monotonic()+timeout_s
        while time.monotonic()<end:
            p=self.acquire()
            if p:
                b=self._read(p,after)
                if b:return b
            time.sleep(.04)
    def mjpeg_generator(self):
        g=self.epoch
        while g==self.epoch:
            b=self.get_frame()
            if b:yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n"+b+b"\r\n"
            time.sleep(.065 if b else .5)
    def info(self):
        with self.lock:p=self.eye
        return dict(name=self.name,role=self.role,label=self.label,device=self.device,exists=True,
            active=bool(p and self._read(p)),mock=False,error=None,depth_supported=False,depth_exists=False)
    def close(self):
        with self.lock:
            self.epoch+=1;self.demand=0.
            p,eye=self.owner,self.eye
        if p:
            self._end(p,eye)
            try:p.wait(timeout=6)
            except subprocess.TimeoutExpired:
                p.terminate()
                try:p.wait(timeout=3)
                except subprocess.TimeoutExpired:p.kill();p.wait()
