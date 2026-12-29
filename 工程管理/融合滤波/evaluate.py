"""Deterministic jitter, motion and real recording checks. No hardware."""

import csv, hashlib, json, math, os
import numpy as np

if os.environ.get("R1_SIM_ONLY") != "1" or not __debug__:
    raise RuntimeError("仅用于离线对照")
from r1_control.usbc.estimation import PixelSignal, EncoderTrack
from r1_control.usbc.alignment import PairedEstimate
from r1_control.usbc.geometry_usb import Target, tip_pose, profile
from r1_control.usbc.port_frame import axes
from r1_control.usbc.registry import ROOT

root = ROOT.parents[3]
out = root / "验证/融合滤波"
data = {}
rng = np.random.default_rng(1285)
cfg = profile()
q = np.array([18.0, 109.0, 10.0, 87.0, -81.0, -5.0, -69.0])
p, r = tip_pose(q, cfg)
plane = (
    np.array(
        [
            [-16.5, -9.75, 0],
            [-16.5, 9.75, 0],
            [16.5, -9.75, 0],
            [16.5, 9.75, 0],
            [0.0, 0.0, 0.0],
        ]
    )
    + p
    - [0, 0, 28]
)
target = Target(plane, True)
axis = axes(target)[:, 0]
dt = 0.04
n = 200
series = {}


def dataset(name, unit, truth, raw, estimate):
    y = np.array([np.nan if x is None else x for x in estimate])
    truth = np.array(truth)
    raw = np.array(raw)
    static = np.arange(n) < 60
    moving = (np.arange(n) >= 70) & (np.arange(n) < 118)

    def rms(x):
        return float(np.sqrt(np.nanmean(x * x)))

    valid = np.isfinite(y)
    series[name] = dict(
        unit=unit,
        truth=truth.tolist(),
        raw=raw.tolist(),
        filtered=estimate,
        raw_rms=rms((raw - truth)[static]),
        kalman_rms=rms((y - truth)[static]),
        moving_raw=rms((raw - truth)[moving]),
        moving_kf=rms((y - truth)[moving]),
        rejected=np.flatnonzero(~valid).tolist(),
    )
    assert series[name]["kalman_rms"] < series[name]["raw_rms"]


def synthetic():
    for name, noise, accel, rate, still, radius in [
        ("scene", 0.9, 1600.0, 950.0, 36.0, 9.0),
        ("wrist", 1.4, 4100.0, 1600.0, 65.0, 18.0),
    ]:
        f = PixelSignal([noise, noise], accel, rate, still, radius=radius)
        truth = np.clip(np.arange(n) - 60, 0, 60) * 1.2 + 240.0
        truth[156:] += 46.0
        x = truth + rng.normal(0, noise, n)
        x[132] += 65.0
        y = []
        for i, v in enumerate(x):
            s = f.push(int((i + 1) * dt * 1e9), [v, 350.0])
            y.append(float(s.value[0]) if s else None)
        assert y[132] is None and y[133] is not None
        assert y[156] is None and y[157] is not None
        dataset(name, "px", truth, x, y)
    f = EncoderTrack()
    y = []
    truth = 18 + np.clip(np.arange(n) - 60, 0, 60) * 0.08
    x = truth + rng.normal(0, 0.006, n)
    x[132] += 4.0
    for i, v in enumerate(x):
        z = q.copy()
        z[0] = v
        speed = np.zeros(7)
        speed[0] = 2.0 if 60 < i <= 120 else 0.0
        v = f.push([int((i + 1) * dt * 1e9)] * 7, z, speed)
        y.append(float(v[0]) if v is not None else None)
    assert y[132] is None and y[133] is not None
    dataset("joint", "°", truth, x, y)
    x = []
    y = []
    truth = []
    f = PairedEstimate()
    for i in range(n):
        joints = q.copy()
        joints[0] += float(np.clip(i - 60, 0, 60)) * 0.035
        true_tip = tip_pose(joints, cfg)[0]
        actual = plane + axis * (6.0 if i >= 156 else 0.0)
        measured = actual + axis * (rng.normal(0, 0.135) + (7.0 if i == 132 else 0.0))
        t = Target(measured, True)
        reading = f.sample(0, int((i + 1) * dt * 1e9), joints, t, cfg)
        truth.append(float((true_tip - actual[-1]) @ axis))
        x.append(float((true_tip - t.xyz) @ axis))
        y.append(float(reading["filtered"][0]) if reading is not None else None)
    assert (
        y[132] is None and y[133] is not None and y[156] is None and y[157] is not None
    )
    dataset("relative", "mm", truth, x, y)
    data["synthetic"] = series


def records():
    encoder = []
    for path in sorted((root / "冻结记录/证据/encoder/history/legacy").glob("*.npz")):
        meta = json.loads(path.with_suffix(".json").read_text())
        assert meta["columns"][3] == "q_rad_1" and meta["columns"][10] == "dq_rad_s_1"
        rows = np.load(path, allow_pickle=False)["samples"]
        if rows.shape[1] < 52:
            continue
        k = EncoderTrack()
        errors = []
        missing = 0
        for a in rows:
            raw = np.degrees(a[3:10])
            clean = k.push(a[45:52].astype(np.int64), raw, np.degrees(a[10:17]))
            if clean is None:
                missing += 1
                continue
            errors.append(float(np.max(abs(clean - raw))))
        encoder.append(
            dict(
                id=path.stem[:15],
                samples=len(rows),
                rejected=missing,
                max_delta_deg=max(errors),
                p95_deg=float(np.percentile(errors, 95)),
            )
        )
    data["encoder"] = encoder
    log_dir = root.parent / "R1-7A_20261228_实机恢复复核/证据/usbc"
    diffs = []
    waits = 0
    used = 0
    total = 0
    with (root / "冻结记录/运行事件简表.csv").open(encoding="utf-8-sig") as file:
        for entry in csv.DictReader(file):
            path = log_dir / (entry["run"] + ".jsonl")
            if not path.exists():
                continue
            raw = path.read_bytes()
            assert hashlib.sha256(raw).hexdigest() == entry["source_sha256"]
            used += 1
            last = None
            for line in raw.splitlines():
                item = json.loads(line)
                if item.get("event") == "phase" and item.get("title") == "等待目标稳定":
                    waits += 1
                if item.get("event") != "observation":
                    continue
                total += 1
                if (
                    last
                    and 0 < item["time"] - last["time"] < 0.3
                    and max(abs(i - j) for i, j in zip(item["q"], last["q"])) <= 0.05
                ):
                    diffs.append(math.dist(item["face"], last["face"]))
                last = item
    data["history"] = dict(
        logs=used,
        observations=total,
        wait=waits,
        near_static=len(diffs),
        jumps=sum(x > 2.0 for x in diffs),
        median=float(np.median(diffs)),
        peak=max(diffs),
    )


if __name__ == "__main__":
    synthetic()
    records()
    (out / "数据.json").write_text(
        json.dumps(data, ensure_ascii=False, allow_nan=False, indent=1)
    )
    for name, s in series.items():
        print(
            name, {k: v for k, v in s.items() if k not in ["truth", "raw", "filtered"]}
        )
    print(data["encoder"])
    print(data["history"])
