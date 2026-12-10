"""双核回放：每个方向各 100 圈、90 秒采集量，对齐成图用时须 < 1 秒。

正转/反转各由一个工作进程对齐到均匀角度网格；主进程合并分箱。
首帧重选只做循环移位，分箱结果不变，反光亮区在物理角度上的位置不移走。
"""
from __future__ import annotations

import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from .align import align_to_chart
from .fixtures import PPR, ZERO_COUNT, profile_base, with_dot
from .model import Scan


def synth_replay_scan(direction: int, circles: int, duration_s: float, fps: float,
                      dot_angle_deg: float | None = 200.0, noise_seed: int | None = None,
                      name: str | None = None) -> Scan:
    """合成回放数据：circles 圈、duration_s 秒、fps 帧率，可带反光点。"""
    n = int(round(duration_s * fps))
    total_deg = circles * 360.0
    start_deg = 37.0 if direction > 0 else 291.0   # 两个方向各自任意起点
    theta = start_deg + direction * np.linspace(0.0, total_deg, n)
    prof = profile_base if dot_angle_deg is None else with_dot(profile_base, dot_angle_deg)
    b = prof(theta)
    if noise_seed is not None:
        rng = np.random.default_rng(noise_seed)
        b = b * (1.0 + rng.normal(0.0, 0.0003, size=b.shape))
    count = ZERO_COUNT + theta / 360.0 * PPR
    t = np.arange(n, dtype=np.float64) / fps
    return Scan(name=name or ("forward" if direction > 0 else "reverse"),
                direction=direction, pulses_per_rev=PPR, zero_count=ZERO_COUNT,
                t=t, count=count, brightness=b)


def _chart_worker(payload):
    scan, n_bins, first_frame = payload
    means, counts = align_to_chart(scan, n_bins=n_bins, first_frame=first_frame)
    sums = np.where(counts > 0, means, 0.0) * counts
    return sums, counts


def merge_charts(results) -> tuple[np.ndarray, np.ndarray]:
    sums = np.sum([r[0] for r in results], axis=0)
    counts = np.sum([r[1] for r in results], axis=0)
    means = np.where(counts > 0, sums / np.maximum(counts, 1), np.nan)
    return means, counts


def replay(circles_per_dir: int = 100, duration_s: float = 90.0, fps: float = 1000.0,
           n_bins: int = 3600, workers: int = 2, first_frames: dict[str, int] | None = None,
           dot_angle_deg: float | None = 200.0) -> dict:
    """双核回放基准：返回用时、合并图、首帧不变性自检结果。"""
    first_frames = first_frames or {}
    scans = [
        synth_replay_scan(+1, circles_per_dir, duration_s, fps, dot_angle_deg, noise_seed=11),
        synth_replay_scan(-1, circles_per_dir, duration_s, fps, dot_angle_deg, noise_seed=22),
    ]
    n_frames = sum(s.n_frames for s in scans)

    t0 = time.perf_counter()
    payloads = [(s, n_bins, int(first_frames.get(s.name, 0))) for s in scans]
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(_chart_worker, payloads))
    else:
        results = [_chart_worker(p) for p in payloads]
    means, counts = merge_charts(results)

    # 首帧不变性自检：每个方向各取若干首帧探针，分箱必须完全一致
    invariance = {}
    for s in scans:
        probes = sorted({0, s.n_frames // 4, s.n_frames // 2, (3 * s.n_frames) // 4})
        ref = None
        stable = True
        for k in probes:
            m, c = align_to_chart(s, n_bins=n_bins, first_frame=k)
            key = (c, np.where(c > 0, m, -1.0))
            if ref is None:
                ref = key
            else:
                stable = stable and bool(np.array_equal(key[0], ref[0]) and
                                         np.allclose(key[1], ref[1], rtol=0, atol=1e-12))
        invariance[s.name] = {"probes": probes, "stable": stable}
    elapsed = time.perf_counter() - t0

    valid = counts > 0
    peak_bin = int(np.nanargmax(np.where(valid, means, -np.inf)))
    peak_angle = (peak_bin + 0.5) * 360.0 / n_bins
    return {
        "elapsed_s": elapsed,
        "workers": workers,
        "circles_per_dir": circles_per_dir,
        "duration_s": duration_s,
        "n_frames_total": int(n_frames),
        "n_bins": n_bins,
        "chart_means": means,
        "chart_counts": counts,
        "peak_angle_deg": peak_angle,
        "first_frame_invariance": invariance,
    }
