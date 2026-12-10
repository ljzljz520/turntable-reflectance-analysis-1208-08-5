"""扫描方向引起的表面亮度偏移核查：同一块无角标对称片，正/反方向各扫 N 次。

方向只决定采样顺序、不进入物理角映射（见 align.py），因此同一片在两个方向
逐物理角的亮度差只剩回差与噪声。把每次扫描按角度折叠到固定网格后逐次配对，
左右反射差（(反转-正转)/均值）的均值必须落在 ±0.5% 以内，上架前据此放行。
"""
from __future__ import annotations

import numpy as np

from .align import chart
from .fixtures import NOISE_SIGMA_PCT, PPR, ZERO_COUNT, polished_face_profile
from .model import Scan

BIAS_TOL_PCT = 0.5
BIAS_GRID_BINS = 360


def synth_bias_scan(run_index: int, direction: int, *, n_frames: int = 1440,
                    directional_gain_pct: float = 0.0, noise_seed: int | None = None) -> Scan:
    """无角标对称片的一次整圈扫描；directional_gain_pct 注入反转方向的系统偏移。"""
    start = 37.0 if direction > 0 else 291.0
    span = np.linspace(0.0, 360.0, n_frames)
    theta = start + direction * span
    gain = directional_gain_pct if direction < 0 else 0.0
    brightness = polished_face_profile(theta) * (1.0 + gain / 100.0)
    if noise_seed is not None:
        rng = np.random.default_rng(noise_seed)
        brightness = brightness * (1.0 + rng.normal(0.0, NOISE_SIGMA_PCT / 100.0, n_frames))
    count = ZERO_COUNT + theta / 360.0 * PPR
    t = np.arange(n_frames, dtype=np.float64) / 1000.0
    return Scan(name=f"{'fwd' if direction > 0 else 'rev'}-{run_index:03d}",
                direction=direction, pulses_per_rev=PPR, zero_count=ZERO_COUNT,
                t=t, count=count, brightness=brightness)


def synth_bias_batch(n_runs: int = 100, *, directional_gain_pct: float = 0.0,
                     base_seed: int = 7000) -> tuple[list[Scan], list[Scan]]:
    """正/反方向各 n_runs 次扫描（配对种子，保证同次噪声可对照）。"""
    fwd, rev = [], []
    for i in range(n_runs):
        fwd.append(synth_bias_scan(i, +1, directional_gain_pct=directional_gain_pct,
                                   noise_seed=base_seed + 2 * i))
        rev.append(synth_bias_scan(i, -1, directional_gain_pct=directional_gain_pct,
                                   noise_seed=base_seed + 2 * i + 1))
    return fwd, rev


def binned_curve(scan: Scan, n_bins: int = BIAS_GRID_BINS) -> np.ndarray:
    """折叠到固定角度网格的均值曲线（与扫描方向、首帧、采样密度无关）。"""
    from .align import scan_angles
    means, _ = chart(scan_angles(scan), scan.brightness, n_bins)
    return means


def direction_bias(fwd_scans: list[Scan], rev_scans: list[Scan],
                   n_bins: int = BIAS_GRID_BINS) -> dict:
    """逐次配对计算左右反射差（%），返回均值/标准差/最大绝对值与逐次序列。"""
    if len(fwd_scans) != len(rev_scans) or not fwd_scans:
        raise ValueError("正/反转扫描次数须相等且非空")
    per_run = []
    for f, r in zip(fwd_scans, rev_scans):
        mf, mr = binned_curve(f, n_bins), binned_curve(r, n_bins)
        both = np.isfinite(mf) & np.isfinite(mr)
        rel = (mr[both] - mf[both]) / ((mr[both] + mf[both]) * 0.5) * 100.0
        per_run.append(float(np.mean(rel)))
    arr = np.asarray(per_run, dtype=np.float64)
    return {
        "n_runs_per_direction": len(fwd_scans),
        "n_bins": n_bins,
        "mean_bias_pct": float(np.mean(arr)),
        "std_bias_pct": float(np.std(arr, ddof=1)),
        "max_abs_bias_pct": float(np.max(np.abs(arr))),
        "per_run_bias_pct": [float(x) for x in arr],
    }


def bias_check(fwd_scans: list[Scan], rev_scans: list[Scan],
               tol_pct: float = BIAS_TOL_PCT, n_bins: int = BIAS_GRID_BINS) -> dict:
    """上架前方向偏移核查：左右反射差均值须在 ±tol_pct 内。"""
    result = direction_bias(fwd_scans, rev_scans, n_bins=n_bins)
    result["tol_pct"] = tol_pct
    result["pass"] = bool(abs(result["mean_bias_pct"]) <= tol_pct)
    result["criterion"] = "同一块无角标对称片正/反方向各扫 100 次，左右反射差均值须 <= ±0.5%"
    return result
