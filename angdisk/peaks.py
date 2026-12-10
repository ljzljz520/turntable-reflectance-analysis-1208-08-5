"""峰检测与判别纪律：峰只从实测样本中检出；落在不可判区间内的候选一律不可签。

校验单据分两类：
- peaks（可签）：来自实测样本，带扫描来源，可核回实物；
- interpolated_features（不可签）：来自跨不可判区间插值的伪峰候选，measured=False。
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .align import DEFAULT_MIN_GAP_DEG, range_contains


@dataclass
class Peak:
    angle_deg: float
    value: float
    height_pct: float      # 相对基线的局部增亮 %
    width_deg: float
    source: str
    measured: bool = True
    signable: bool = True
    note: str = ""

    def to_dict(self) -> dict:
        return {
            "angle_deg": round(self.angle_deg, 4),
            "value": round(self.value, 6),
            "height_pct": round(self.height_pct, 4),
            "width_deg": round(self.width_deg, 3),
            "source": self.source,
            "measured": self.measured,
            "signable": self.signable,
            "note": self.note,
        }


def _circ_unwrap(angles: np.ndarray, ref: float) -> np.ndarray:
    a = np.asarray(angles, dtype=np.float64).copy()
    a[a < ref] += 360.0
    return a


def find_peaks(theta: np.ndarray, brightness: np.ndarray, source: str,
               min_height_pct: float = 1.0, min_gap_deg: float = DEFAULT_MIN_GAP_DEG) -> list[Peak]:
    """在实测样本上找局部增亮峰。峰绝不跨越 >min_gap_deg 的无样本弧段。"""
    order = np.argsort(np.mod(theta, 360.0), kind="stable")
    w = np.mod(np.asarray(theta, dtype=np.float64), 360.0)[order]
    v = np.asarray(brightness, dtype=np.float64)[order]
    n = len(w)
    if n < 3:
        return []

    baseline = float(np.median(v))
    thr = baseline * (1.0 + min_height_pct / 100.0)
    above = v > thr

    ends = np.roll(w, -1)
    ends[-1] += 360.0
    arc = ends - w
    # 弧段过宽处视为断层，峰不得跨越（防止把不可判区间两侧拼成一个"峰"）
    broken = arc > min_gap_deg

    runs = []
    i = 0
    while i < n:
        if above[i]:
            j = i
            while j + 1 < n and above[j + 1] and not broken[j]:
                j += 1
            runs.append((i, j))
            i = j + 1
        else:
            i += 1
    # 环形：首段与尾段相连且 wrap 弧未断，则合并
    if len(runs) >= 2 and runs[0][0] == 0 and runs[-1][1] == n - 1 and not broken[-1]:
        first = runs.pop(0)
        last = runs.pop(-1)
        runs.insert(0, (last[0], first[1] + n))

    peaks: list[Peak] = []
    for (i, j) in runs:
        idx = np.arange(i, j + 1) % n
        seg_v = v[idx]
        k = int(np.argmax(seg_v))
        peak_val = float(seg_v[k])
        height_pct = (peak_val - baseline) / baseline * 100.0
        half = baseline + (peak_val - baseline) * 0.5
        mask = seg_v >= half
        if not np.any(mask):
            continue
        seg_w = _circ_unwrap(w[idx], w[i % n])
        weights = seg_v[mask] - half
        ang = float(np.sum(seg_w[mask] * weights) / np.sum(weights)) % 360.0
        width = float(seg_w[-1] - seg_w[0])
        peaks.append(Peak(angle_deg=ang, value=peak_val, height_pct=height_pct,
                          width_deg=width, source=source))
    return peaks


def classify_candidate(angle_deg: float, gaps: list[tuple[float, float]]) -> tuple[bool, str]:
    """判别候选峰是否可签：落在不可判区间内 -> (False, 原因)。"""
    for rng in gaps:
        if range_contains(rng, angle_deg):
            return False, f"位于不可判区间 {rng[0]:.2f}°..{rng[1]:.2f}°（正反转均未测到），插值特征不得当作实测峰"
    return True, ""


def merge_peaks(peaks: list[Peak], tol_deg: float = 1.5) -> list[dict]:
    """把各来源检出的同一物理峰聚类合并，保留全部来源以便逐个核回实物。"""
    if not peaks:
        return []
    order = sorted(peaks, key=lambda p: p.angle_deg)
    clusters: list[list[Peak]] = []
    for p in order:
        if clusters:
            ref = clusters[-1][-1].angle_deg
            if min(abs(p.angle_deg - ref), 360.0 - abs(p.angle_deg - ref)) <= tol_deg:
                clusters[-1].append(p)
                continue
        clusters.append([p])
    # 环形：首尾簇可能同峰
    if len(clusters) >= 2:
        d = clusters[0][0].angle_deg + 360.0 - clusters[-1][-1].angle_deg
        if d <= tol_deg:
            clusters[0] = clusters.pop(-1) + clusters[0]

    merged = []
    for cl in clusters:
        hs = np.array([p.height_pct for p in cl])
        angs = np.array([p.angle_deg for p in cl])
        ref = angs[0]
        unwrapped = ref + (angs - ref + 180.0) % 360.0 - 180.0
        ang = float(np.sum(unwrapped * hs) / np.sum(hs)) % 360.0
        best = cl[int(np.argmax(hs))]
        merged.append({
            "angle_deg": round(ang, 4),
            "value": round(float(max(p.value for p in cl)), 6),
            "height_pct": round(float(np.mean(hs)), 4),
            "width_deg": round(float(np.mean([p.width_deg for p in cl])), 3),
            "sources": sorted({p.source for p in cl}),
            "measured": all(p.measured for p in cl),
            "signable": all(p.signable for p in cl),
        })
    return merged


def calibration_check(height_pct: float, calib: dict) -> dict:
    """反光点局部增亮是否落在标定范围内。"""
    dot = calib["dot"]
    lo, hi = float(dot["brightening_min_pct"]), float(dot["brightening_max_pct"])
    return {
        "range_pct": [lo, hi],
        "nominal_pct": float(dot.get("nominal_pct", (lo + hi) / 2)),
        "estimated_pct": float(height_pct),
        "within_range": bool(lo <= height_pct <= hi),
    }
