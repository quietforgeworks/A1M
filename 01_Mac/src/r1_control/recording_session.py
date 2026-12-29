"""Single-owner recording lifecycle. No hardware, UI or encoder dependencies."""
from threading import RLock

class RecordingSession:
    def __init__(self):
        self._lock=RLock()
        self.current=None
        self._status='idle'
        self._message=''
        self._epoch=0

    def _notify(self,emit,status,message=''):
        self._status=status
        self._message=message
        try:emit(recordingStatus=status,recordingMessage=message)
        except (BrokenPipeError,OSError):pass

    def start(self,factory,desktop,emit,*,ready):
        with self._lock:
            if self.current is not None:
                self._notify(emit,self._status,self._message)
                return
            if not ready:
                self._notify(emit,'error','请先连接双摄')
                return
            self._epoch+=1
            token=self._epoch
            def completed(status,message):
                with self._lock:
                    if token!=self._epoch or self.current is None:return
                    self.current=None
                    self._notify(emit,status,message)
            try:
                tape=factory(desktop,completed,autostart=False)
                self.current=tape
                self._notify(emit,'recording')
                # The worker can now fail immediately without being published
                # over a newer recording, even if start() completes inline.
                tape.start()
            except Exception as exc:
                self.current=None
                self._notify(emit,'error',str(exc))

    def stop(self,emit):
        with self._lock:
            tape=self.current
            if tape is None or self._status=='saving':
                self._notify(emit,self._status,self._message)
                return
            self._notify(emit,'saving')
            if self.current is not tape:return
            try:tape.stop()
            except Exception as exc:
                self._notify(emit,'error',str(exc))

