"""Image-plane edge measurements from the supplied WristVision depth algorithm."""
import cv2 as cv
import numpy as np


def _bilinear(img: np.ndarray, x: float, y: float) -> float:
    h, w = img.shape[:2]
    if x < 0 or y < 0 or x >= w - 1 or y >= h - 1:
        return float("nan")
    x0, y0 = int(np.floor(x)), int(np.floor(y))
    fx, fy = x - x0, y - y0
    return float(
        img[y0, x0] * (1 - fx) * (1 - fy)
        + img[y0, x0 + 1] * fx * (1 - fy)
        + img[y0 + 1, x0] * (1 - fx) * fy
        + img[y0 + 1, x0 + 1] * fx * fy
    )


def _bilinear_grid(img: np.ndarray, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    xs = np.clip(xs, 0, w - 1.001)
    ys = np.clip(ys, 0, h - 1.001)
    x0 = np.floor(xs).astype(np.int32)
    y0 = np.floor(ys).astype(np.int32)
    fx = xs - x0
    fy = ys - y0
    return (
        img[y0, x0] * (1 - fx) * (1 - fy)
        + img[y0, x0 + 1] * fx * (1 - fy)
        + img[y0 + 1, x0] * (1 - fx) * fy
        + img[y0 + 1, x0 + 1] * fx * fy
    )


def _subpixel(profile: np.ndarray, idx: int) -> float:
    if idx <= 0 or idx >= len(profile) - 1:
        return 0.0
    a, b, c = float(profile[idx - 1]), float(profile[idx]), float(profile[idx + 1])
    den = a - 2.0 * b + c
    if abs(den) < 1e-9:
        return 0.0
    return float(np.clip(0.5 * (a - c) / den, -0.5, 0.5))


def _bottom_boundary(gray: np.ndarray, mid, u, v, span: float):
    """找充电器长轴可见侧（近侧/下侧）灰白内边界，返回 (s_bottom(alpha), 拟合参数)。"""
    alphas = np.linspace(-0.35, 0.35, 15) * span
    ds = np.arange(-0.10 * span, 0.45 * span, 0.5)
    xs = mid[0] + alphas[:, None] * u[0] - ds[None, :] * v[0]
    ys = mid[1] + alphas[:, None] * u[1] - ds[None, :] * v[1]
    profiles = _bilinear_grid(gray, xs, ys)
    samples = []
    for alpha, prof in zip(alphas, profiles):
        prof = prof.astype(np.float32, copy=False)
        if not np.all(np.isfinite(prof)):
            continue
        prof = cv.GaussianBlur(prof.reshape(1, -1), (1, 9), 1.2).ravel()
        grad = np.gradient(prof)
        i0 = int(np.searchsorted(ds, 0.02 * span))
        i1 = int(np.searchsorted(ds, 0.42 * span))
        if i1 - i0 < 5:
            continue
        k = i0 + int(np.argmax(grad[i0:i1]))
        d0 = float(ds[k])
        ki = int(np.argmin(np.abs(ds - d0)))
        if ki < 16 or ki + 16 >= len(prof):
            continue
        inside = float(np.median(prof[ki - 16:ki - 6]))
        outside = float(np.median(prof[ki + 6:ki + 16]))
        if outside - inside < 4.0 or float(grad[k]) < 0.6:
            continue
        if not (55.0 <= inside <= 235.0 and outside > inside):
            continue
        samples.append((float(alpha), d0))
    if len(samples) < 5:
        return None
    arr = np.array(samples, dtype=float)
    a_vals, d_vals = arr[:, 0], arr[:, 1]
    med = float(np.median(d_vals))
    keep = np.abs(d_vals - med) <= max(3.0, 0.046 * span)
    if keep.sum() < 5:return None
    a_vals, d_vals = a_vals[keep], d_vals[keep]
    coef = np.polyfit(a_vals, d_vals, 1)
    resid = np.abs(d_vals - np.polyval(coef, a_vals))
    keep2 = resid <= max(2.5, 0.025 * span)
    if (keep2.sum()<5 or np.ptp(a_vals[keep2])<.35*span
        or not (a_vals[keep2].min()<-.12*span and a_vals[keep2].max()>.12*span)):return None
    coef = np.polyfit(a_vals[keep2], d_vals[keep2], 1)
    if abs(coef[0])>.21:return None
    # d(alpha) = d0 + d1*alpha；边界在长轴上的有符号坐标 s = -d
    return coef


def _find_port_lower(gray_img: np.ndarray, mid, u, v, span: float, s_bottom: float):
    """在灰面上找 USB-C 口暗槽，返回其靠可见侧的下沿长轴坐标。"""
    alphas = np.arange(-0.30 * span, 0.30 * span + 1.0, 1.0)
    ss = np.arange(0.30 * span, 1.25 * span + 1.0, 1.0)
    if len(alphas) < 12 or len(ss) < 20:
        return None
    aa, sv = np.meshgrid(alphas, ss)
    xs = mid[0] + aa * u[0] + sv * v[0]
    ys = mid[1] + aa * u[1] + sv * v[1]
    gray_f = gray_img.astype(np.float32)
    roi = _bilinear_grid(gray_f, xs, ys)
    med = float(np.median(roi))
    if not np.isfinite(med) or med < 40.0:
        return None
    thr = max(35.0, min(med - 22.0, med * 0.78))
    mask = (roi < thr).astype(np.uint8)
    n, labels, stats, _ = cv.connectedComponentsWithStats(mask, 8)
    best = None
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if area < max(25, 0.008 * span * span) or area > 0.25 * span * span:
            continue
        alpha_lo, alpha_hi = float(alphas[x]), float(alphas[min(len(alphas) - 1, x + w - 1)])
        s_lo, s_hi = float(ss[y]), float(ss[min(len(ss) - 1, y + h - 1)])
        width_a = alpha_hi - alpha_lo
        height_s = s_hi - s_lo
        if not (0.04 * span <= width_a <= 0.34 * span):
            continue
        if not (0.08 * span <= height_s <= 0.55 * span):
            continue
        if alpha_lo <= -0.28 * span or alpha_hi >= 0.28 * span:
            continue
        if s_hi >= 1.05 * span:
            continue
        if not (0.45 * span <= 0.5 * (s_lo + s_hi) <= 1.00 * span):
            continue
        ys_i, xs_i = np.where(labels == i)
        a_mean = float(np.mean(alphas[xs_i]))
        s_mean = float(np.mean(ss[ys_i]))
        if abs(a_mean) > 0.22 * span:
            continue
        score = -abs(a_mean) - 1.5 * abs(s_mean - 0.75 * span)
        if best is None or score > best[0]:
            best = (score, i, alpha_lo, alpha_hi, s_lo, s_hi, a_mean, s_mean)
    if best is None:
        return None
    _, idx, alpha_lo, alpha_hi, s_lo, s_hi, a_mean, s_mean = best
    # 多列中值求下沿，避开单列反光/叠加线干扰
    cols = np.linspace(a_mean - 0.30 * (alpha_hi - alpha_lo),
                       a_mean + 0.30 * (alpha_hi - alpha_lo), 7)
    s_grid = np.arange(s_lo - 12.0, s_lo + 12.0 + 0.5, 0.5)
    profiles = []
    for a_col in cols:
        base = mid + a_col * u
        vals = [_bilinear(gray_f, *(base + s_val * v)) for s_val in s_grid]
        if np.all(np.isfinite(vals)):
            profiles.append(vals)
    s_lower = s_lo
    if profiles:
        prof = np.median(np.array(profiles, dtype=np.float32), axis=0)
        prof = cv.GaussianBlur(prof.reshape(1, -1), (1, 5), 1.0).ravel()
        grad = np.gradient(prof)
        # s 从灰面(小 s)进入暗口(大 s)：亮度下降，取 -grad 峰
        k = int(np.argmax(-grad))
        if grad[k] < -0.8:
            s_lower = float(s_grid[k]) + _subpixel(-grad, k)
    if not (s_bottom + 0.15 * span < s_lower < s_hi):
        s_lower = s_lo
    point = mid + a_mean * u + s_lower * v
    return {"s_lower": float(s_lower), "point": (float(point[0]), float(point[1])),
            "alpha": float(a_mean), "s_lo": float(s_lo), "s_hi": float(s_hi)}
