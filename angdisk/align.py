"""物理角对齐：计数 -> 角度的映射只依赖现场角标 zero_count，与首帧选择无关。

约定：正反转共用同一映射 theta = (count - zero_count) * 360 / PPR (mod 360)，
方向只决定采样顺序，不进入映射，因此同一物理朝向在两个方向上落到同一角度。
"""
from __future__ import annotations

import numpy as np

from .model import Scan

DEFAULT_MIN_GAP_DEG = 2.0


def physical_angles(count: np.ndarray, pulses_per_rev: int, zero_count: float) -> np.ndarray:
    return np.mod((np.asarray(count, dtype=np.float64) - zero_count) * (360.0 / pulses_per_rev), 360.0)


def scan_angles(scan: Scan) -> np.ndarray:
    return physical_angles(scan.count, scan.pulses_per_rev, scan.zero_count)


def align_scan(scan: Scan, first_frame: int = 0):
    """以 first_frame 为回放首帧返回 (theta_deg, brightness, t)。

    首帧只改变回放顺序（循环移位），绝不改变任何一帧的物理角度，
    因此同一物理朝向的亮度在任意首帧选择下都对齐。
    """
    if not 0 <= first_frame < scan.n_frames:
        raise ValueError(f"first_frame={first_frame} 超出帧数范围 0..{scan.n_frames - 1}")
    theta = scan_angles(scan)
    roll = lambda a: np.roll(a, -first_frame)
    return roll(theta), roll(scan.brightness), roll(scan.t)


def fold(theta: np.ndarray, *arrays: np.ndarray):
    """按物理角升序排列（折叠到 [0,360) 单圈）。"""
    w = np.mod(theta, 360.0)
    order = np.argsort(w, kind="stable")
    return (w[order],) + tuple(np.asarray(a)[order] for a in arrays)


def chart(theta: np.ndarray, brightness: np.ndarray, n_bins: int):
    """把任意密度的采样对齐到均匀角度网格（均值聚合），返回 (bin均值, bin计数)。"""
    idx = (np.floor(np.mod(theta, 360.0) * (n_bins / 360.0))).astype(np.int64) % n_bins
    counts = np.bincount(idx, minlength=n_bins)
    sums = np.bincount(idx, weights=np.asarray(brightness, dtype=np.float64), minlength=n_bins)
    means = np.where(counts > 0, sums / np.maximum(counts, 1), np.nan)
    return means, counts


def align_to_chart(scan: Scan, n_bins: int = 3600, first_frame: int = 0):
    """回放对齐成图：首帧仅作循环移位，分箱结果与首帧无关。"""
    theta, b, _ = align_scan(scan, first_frame=first_frame)
    return chart(theta, b, n_bins)


def _smooth_circular(values: np.ndarray, window: int) -> np.ndarray:
    """环形滑动平均（忽略 NaN；窗口内有效样本不足则 NaN）。

    回差是随方位缓变的量；窄特征（反光点）在正反转采样相位不同时会在
    分箱差值上形成毛刺，平滑窗口须宽于毛刺、远窄于回差变化尺度。
    """
    n = len(values)
    valid = np.isfinite(values)
    v = np.where(valid, values, 0.0)
    c = valid.astype(np.float64)
    k = np.ones(window)
    sv = np.convolve(np.concatenate([v, v, v]), k, mode="same")[n:2 * n]
    sc = np.convolve(np.concatenate([c, c, c]), k, mode="same")[n:2 * n]
    out = np.where(sc >= max(3, window // 2), sv / np.maximum(sc, 1), np.nan)
    return out


def hysteresis_curve(scan_fwd: Scan, scan_rev: Scan, bin_deg: float = 1.0,
                     smooth_window: int = 7):
    """正反转回差曲线（%）：同一物理角上 (反转-正转)/均值，经环形平滑。

    返回 (角度中心, 平滑后差值%, 最大回差角度, 最大回差幅值%)。
    """
    n_bins = int(round(360.0 / bin_deg))
    mf, cf = chart(scan_angles(scan_fwd), scan_fwd.brightness, n_bins)
    mr, cr = chart(scan_angles(scan_rev), scan_rev.brightness, n_bins)
    both = (cf > 0) & (cr > 0)
    with np.errstate(invalid="ignore"):
        diff = np.where(both, (mr - mf) / ((mr + mf) * 0.5) * 100.0, np.nan)
    diff_s = _smooth_circular(diff, smooth_window)
    centers = (np.arange(n_bins) + 0.5) * bin_deg
    valid = np.where(np.isfinite(diff_s))[0]
    if len(valid) == 0:
        return centers, diff_s, float("nan"), float("nan")
    k = valid[np.argmax(np.abs(diff_s[valid]))]
    return centers, diff_s, float(centers[k]), float(abs(diff_s[k]))


def unjudgeable_ranges(scans: list[Scan], min_gap_deg: float = DEFAULT_MIN_GAP_DEG):
    """所有来源都未测到的方向区间（不可判区间）。

    区间表示为 (start_deg, end_deg)，end 可能大于 360（跨 0°），宽度 = end - start。
    判定规则：合并全部来源的采样角，相邻采样间超过 min_gap_deg 且无样本的弧段。
    """
    if not scans:
        return [(0.0, 360.0)]
    theta = np.sort(np.mod(np.concatenate([scan_angles(s) for s in scans]), 360.0))
    ends = np.roll(theta, -1)
    ends[-1] += 360.0
    widths = ends - theta
    return [(float(s), float(e)) for s, e, w in zip(theta, ends, widths) if w > min_gap_deg]


def range_width(rng) -> float:
    return rng[1] - rng[0]


def range_contains(rng, angle_deg: float) -> bool:
    start, end = rng
    return (angle_deg - start) % 360.0 <= (end - start)
