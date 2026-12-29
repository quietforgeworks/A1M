"""One image, one answer, no robot clients or tools."""
import asyncio
import base64
import binascii
import ipaddress
import os
from urllib.parse import urlsplit
import httpx
from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

class Observation(BaseModel):
    prompt: str = Field(min_length=1,max_length=2000)
    image: str = Field(max_length=2_800_000)

def model_config():
    raw=os.getenv("R1_OBSERVE_VLM_BASE_URL","").strip().rstrip("/")
    model=os.getenv("R1_OBSERVE_VLM_MODEL","").strip()
    if not raw or not model:raise ValueError("未配置只读视觉模型地址与模型 ID")
    u=urlsplit(raw)
    if (u.scheme not in ("https","http") or not u.hostname or u.username
        or u.password or u.query or u.fragment or not u.path.endswith("/v1")):
        raise ValueError("模型地址应为 HTTPS /v1 或本机 HTTP /v1")
    if u.scheme=="http":
        try: local=ipaddress.ip_address(u.hostname).is_loopback
        except ValueError:local=u.hostname=="localhost"
        if not local:raise ValueError("非本机模型需要 HTTPS")
    return raw,model,os.getenv("R1_OBSERVE_VLM_API_KEY","").strip()

def ask(obs):
    addr,model,key=model_config()
    header,sep,data=obs.image.partition(",")
    if not sep or header not in ("data:image/jpeg;base64","data:image/png;base64"):
        raise ValueError("只接收 JPEG 或 PNG 快照")
    try: raw=base64.b64decode(data,validate=True)
    except (ValueError,binascii.Error):raise ValueError("无效的快照编码") from None
    sig=b"\xff\xd8\xff" if header.startswith("data:image/jpeg") else b"\x89PNG\r\n\x1a\n"
    if len(raw)>2_000_000 or not raw.startswith(sig):raise ValueError("快照格式错误或超过 2 MB")
    body=dict(model=model,max_tokens=450,messages=[
        {"role":"system","content":"Describe only the image and answer the user's question. You cannot control hardware."},
        {"role":"user","content":[{"type":"text","text":obs.prompt},{"type":"image_url","image_url":{"url":obs.image}}]},
    ])
    headers={"Authorization":"Bearer "+key} if key else {}
    with httpx.Client(timeout=httpx.Timeout(55,connect=6),follow_redirects=False,trust_env=False) as client:
        res=client.post(addr+"/chat/completions",json=body,headers=headers)
        res.raise_for_status()
        response=res.json()
    try: answer=response["choices"][0]["message"]["content"]
    except (IndexError,KeyError,TypeError):raise ValueError("模型没有返回 Chat Completions 文本") from None
    if not isinstance(answer,str) or not answer.strip():raise ValueError("模型没有返回可显示的内容")
    return {"model":model,"text":answer[:6000]}

router = APIRouter()

@router.get("/api/vlm/observe/config")
async def observation_config():
    try:
        _, model, _ = model_config()
        return {"configured": True, "model": model}
    except ValueError:
        return {"configured": False, "model": None}

@router.post("/api/vlm/observe")
async def observe_once(req: Observation, request: Request):
    import ipaddress
    from urllib.parse import urlsplit
    try:
        host = request.url.hostname or ""
        hostname_local = host == "localhost" or ipaddress.ip_address(host).is_loopback
        client_local = request.client is not None and ipaddress.ip_address(request.client.host).is_loopback
        origin = request.headers.get("origin")
        origin_matches = (not origin or
            urlsplit(origin).netloc == request.url.netloc and urlsplit(origin).scheme == request.url.scheme)
    except ValueError:
        hostname_local = client_local = origin_matches = False
    if not (hostname_local and client_local and origin_matches):
        raise HTTPException(status_code=403, detail="视觉推理只允许同源本机页面调用")
    try:
        return await asyncio.to_thread(ask, req)
    except httpx.HTTPStatusError as exc:
        raise HTTPException(status_code=502, detail=f"模型返回 HTTP {exc.response.status_code}") from None
    except httpx.HTTPError:
        raise HTTPException(status_code=502, detail="模型连接失败或超时") from None
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from None

