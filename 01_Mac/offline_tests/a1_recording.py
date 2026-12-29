"""Find exact archived input by the frozen A1 digest, independent of the R8.32 location."""

from functools import lru_cache
import hashlib
import json
from pathlib import Path


@lru_cache
def wrist_video(clip):
    root = Path(__file__).resolve().parents[2]
    name = f"{clip}/腕部.mp4"
    reference = json.loads((root / "冻结记录/录像源校验.json").read_text())[name][0]
    for folder in ("R1-7A_20261228_实机恢复复核/证据/录像", "R8.32/.build"):
        video = root.parent / folder / name
        if video.is_file():
            with video.open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() == reference:
                    return video
    raise FileNotFoundError(f"缺少通过 A1 哈希核对的原始录像 {name}")
