"""整圈平均反射强度：按角度梯形加权，采样密度突变不拉偏均值；附分段审计。

朴素均值（按样本数）会被局部加密采样拉偏；角度加权均值只依赖物理角度覆盖。
审计把整圈切成若干段，给出每段的样本数、密度比、以及该段对朴素均值的拉偏贡献，
操作者可据此回查是哪一段加密扫描曾经把整圈均值拉偏。
"""
from __future__ import annotations

import numpy as np

from .align import DEFAULT_MIN_GAP_DEG


def _sorted_circle(theta: np.ndarray):
    w = np.sort(np.mod(np.asarray(theta, dtype=np.float64), 360.0))
    ends = np.roll(w, -1)
    ends[-1] += 360.0
    widths = ends - w
    return w, ends, widths


def weighted_mean(theta: np.ndarray, brightness: np.ndarray, min_gap_deg: float = DEFAULT_MIN_GAP_DEG):
    """角度加权整圈均值。返回 (均值, 有效覆盖角度)。

    未覆盖的弧段（>min_gap_deg 且无样本）不参与积分；覆盖不足整圈时
    均值按覆盖宽度归一，调用方须结合 unjudgeable_ranges 标注为部分圈均值。
    """
    order = np.argsort(np.mod(theta, 360.0), kind="stable")
    w = np.mod(np.asarray(theta, dtype=np.float64), 360.0)[order]
    v = np.asarray(brightness, dtype=np.float64)[order]
    ends = np.roll(w, -1)
    ends[-1] += 360.0
    widths = ends - w
    covered = widths <= min_gap_deg
    v_next = np.roll(v, -1)
    area = np.sum((widths * (v + v_next) * 0.5)[covered])
    span = float(np.sum(widths[covered]))
    if span <= 0:
        raise ValueError("没有可用于积分的覆盖弧段")
    return float(area / span), span


def naive_mean(brightness: np.ndarray) -> float:
    """按样本数的朴素均值（对照用，会被加密采样拉偏）。"""
    return float(np.mean(brightness))


def segment_audit(
    theta: np.ndarray,
    brightness: np.ndarray,
    seg_width_deg: float = 10.0,
    origin_deg: float = 0.0,
    min_gap_deg: float = DEFAULT_MIN_GAP_DEG,
    flag_density_ratio: float = 3.0,
    flag_bias_pct: float = 0.05,
):
    """分段审计：找出哪一段加密采样会把（朴素）整圈均值拉偏。

    返回 dict：overall 含加权/朴素均值，segments 每段含样本数、密度比、
    角度权重、朴素权重、拉偏贡献 bias_pct（朴素权重-角度权重 与段内偏差的乘积）。
    """
    w_all = np.mod(np.asarray(theta, dtype=np.float64), 360.0)
    v_all = np.asarray(brightness, dtype=np.float64)
    mean_w, covered = weighted_mean(w_all, v_all, min_gap_deg)
    mean_n = naive_mean(v_all)

    n_seg = int(round(360.0 / seg_width_deg))
    seg_of = lambda a: (np.floor(((a - origin_deg) % 360.0) / seg_width_deg).astype(np.int64)) % n_seg

    # 角度（梯形）权重按弧段中点归属
    order = np.argsort(w_all, kind="stable")
    w = w_all[order]
    ends = np.roll(w, -1)
    ends[-1] += 360.0
    widths = ends - w
    covered_arc = widths <= min_gap_deg
    mid_seg = seg_of(w + widths * 0.5)
    proper_w = np.zeros(n_seg)
    np.add.at(proper_w, mid_seg[covered_arc], widths[covered_arc] / covered)

    sample_seg = seg_of(w_all)
    n_per = np.bincount(sample_seg, minlength=n_seg).astype(np.float64)
    naive_w = n_per / len(v_all)
    seg_sum = np.bincount(sample_seg, weights=v_all, minlength=n_seg)
    seg_mean = np.where(n_per > 0, seg_sum / np.maximum(n_per, 1), np.nan)

    density_ratio = (n_per / seg_width_deg) / (len(v_all) / covered)
    bias_pct = (naive_w - proper_w) * (seg_mean - mean_w) / mean_w * 100.0

    segments = []
    for k in range(n_seg):
        lo = (origin_deg + k * seg_width_deg) % 360.0
        hi = (lo + seg_width_deg) % 360.0
        flagged = bool(density_ratio[k] >= flag_density_ratio and abs(bias_pct[k]) >= flag_bias_pct)
        segments.append({
            "range_deg": [float(lo), float(hi)],
            "samples": int(n_per[k]),
            "density_ratio": float(density_ratio[k]),
            "proper_weight_pct": float(proper_w[k] * 100.0),
            "naive_weight_pct": float(naive_w[k] * 100.0),
            "segment_mean": float(seg_mean[k]) if n_per[k] > 0 else None,
            "bias_pct": float(bias_pct[k]),
            "flagged": flagged,
        })
    return {
        "weighted_mean": mean_w,
        "naive_mean": mean_n,
        "covered_deg": covered,
        "naive_pull_pct": float((mean_n - mean_w) / mean_w * 100.0),
        "segments": segments,
        "flagged": [s for s in segments if s["flagged"]],
    }


def mean_check(theta: np.ndarray, brightness: np.ndarray, reference: float,
               tol_pct: float = 0.4, min_gap_deg: float = DEFAULT_MIN_GAP_DEG):
    """整圈均值 vs 等角独立测量参考值，偏差须 < tol_pct。"""
    mean_w, covered = weighted_mean(theta, brightness, min_gap_deg)
    dev_pct = (mean_w - reference) / reference * 100.0
    return {
        "weighted_mean": mean_w,
        "reference": float(reference),
        "deviation_pct": float(dev_pct),
        "covered_deg": covered,
        "full_circle": bool(covered >= 360.0 - min_gap_deg),
        "tol_pct": tol_pct,
        "pass": bool(abs(dev_pct) < tol_pct),
    }
