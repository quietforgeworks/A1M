"""Run the ordinary insert simulation through the actual estimator and decision paths."""

from pathlib import Path
from collections import Counter
from pytest import MonkeyPatch
from test_rt123_flow import SimClock
import os

assert os.environ["R1_SIM_ONLY"] == "1" and __debug__
out = Path(__file__).resolve().parents[2] / "验证/融合滤波"
with MonkeyPatch.context() as patch:
    s = SimClock(patch, "normal")
    s.job.single_stroke = True
    s.job.cfg.update(_servo_entry=True, _single_stroke=True, _outline_datum=True)
    try:
        s.run()
        s.assert_completed()
        assert len(s.press_starts) == 1
        print("完整单次仿真", s.usb.frames, Counter(r["event"] for r in s.records))
        assert any(r["event"] == "kalman_relative" for r in s.records)
        (out / "正常插入仿真.jsonl").write_text(s.log.getvalue())
    finally:
        s.usb.close()
