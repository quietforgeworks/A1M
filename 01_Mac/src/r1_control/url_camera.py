"""An operator-configured HTTP JPEG camera shared by Studio and MCP."""
import os
import time
from urllib.parse import urlsplit
import httpx

class SnapshotCamera:
    role="wrist"
    mock=False
    depth_supported=False
    def __init__(self,name,url,role):
        u=urlsplit(url)
        if u.scheme not in ("http","https") or not u.hostname or u.username or u.password or u.fragment:
            raise ValueError("相机必须是可访问的 HTTP(S) JPEG 快照地址")
        self.name=name
        self.device=f"url:{u.hostname}"
        self.label="HTTP RGB"
        self.role=role
        self._url=url
        self._error=None
        self._last=0.
        self.exists=True
        self._generation=0
    def get_frame(self,timeout_s=2.):
        try:
            with httpx.Client(timeout=max(.2,min(timeout_s,4)),follow_redirects=False,trust_env=False) as c:
                with c.stream("GET",self._url,headers={"Cache-Control":"no-cache, no-store"}) as r:
                    r.raise_for_status()
                    if r.headers.get("content-type","").split(";")[0].lower()!="image/jpeg":
                        raise ValueError("URL 没有返回 JPEG 快照")
                    chunks=bytearray()
                    for b in r.iter_bytes():
                        if len(chunks)+len(b)>2_000_000:raise ValueError("JPEG 超过大小限制")
                        chunks.extend(b)
                    if not chunks.startswith(b"\xff\xd8\xff") or not chunks.endswith(b"\xff\xd9"):
                        raise ValueError("JPEG 数据不完整")
            self._last=time.monotonic()
            self._error=None
            return bytes(chunks)
        except (httpx.HTTPError,ValueError) as e:
            self._error=str(e) if isinstance(e,ValueError) else "相机快照读取失败"
            return None
    def mjpeg_generator(self):
        epoch=self._generation
        while self._generation==epoch:
            frame=self.get_frame()
            if frame:
                yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n"+frame+b"\r\n"
            time.sleep(.20 if frame else .75)
    def close(self):
        self._generation+=1
    def info(self):
        return dict(name=self.name,device=self.device,label=self.label,role=self.role,exists=True,
                    active=time.monotonic()-self._last<2,mock=False,error=self._error,
                    depth_supported=False,depth_exists=False)
