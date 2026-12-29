"""Display-only worker. At most one pair in flight, no queue of old frames."""

import base64
from concurrent.futures import ThreadPoolExecutor
import json

FIELDS = ("scene", "wrist", "wristDetail")


class Encoded(str):
    """Generated internally from Base64's JSON-safe ASCII alphabet."""


def encode(image, jpeg):
    return Encoded(base64.b64encode(jpeg(image)).decode("ascii"))


def compress(info, worker, jpeg):
    # All overlays are complete before submission. The larger wrist image runs
    # on the existing preview thread while the global image runs concurrently.
    pending = None
    if "scene" in info and "wrist" in info:
        pending = worker.submit(encode, info["scene"], jpeg)
    try:
        for key in ("wrist", "wristDetail"):
            if key in info:
                info[key] = encode(info[key], jpeg)
        if pending is None and "scene" in info:
            info["scene"] = encode(info["scene"], jpeg)
    finally:
        if pending is not None:
            info["scene"] = pending.result()


def packet(record):
    # Encode ordinary metadata with the strict JSON encoder. Only internally
    # generated Base64 fields may bypass the second full string escape pass.
    blobs = {k: record[k] for k in FIELDS if type(record.get(k)) is Encoded}
    metadata = {k: v for k, v in record.items() if k not in blobs} if blobs else record
    line = json.dumps(metadata, allow_nan=False, ensure_ascii=False, default=lambda a: a.tolist())
    if not blobs:
        return line
    images = ",".join(f'"{k}":"{v}"' for k, v in blobs.items())
    return line[:-1] + ("," if metadata else "") + images + "}"


def pool():
    return ThreadPoolExecutor(max_workers=1, thread_name_prefix="usb-preview-scene")
