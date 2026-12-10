"""方向无关的物理面识别：换扫描方向、反转载帧次序，仍认出同一物理面。

签名只用与方向无关的量：整圈加权反射水平、是否含反光标记、按物理角折叠并
归一化后的纹理曲线。正/反转共享同一物理角映射，方向与帧序都不进签名。
磨亮面（高反射，可带反光点）与哑背面（低反射、无点）借此稳定区分。
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .align import scan_angles
from .average import weighted_mean
from .model import Scan
from .peaks import find_peaks

LEVEL_MATCH_TOL_PCT = 10.0      # 磨亮 100 vs 哑背 75，差距 25%，门槛远小于物理面差距
TEXTURE_MATCH_MIN_R = 0.8
DOT_MATCH_TOL_DEG = 1.0


@dataclass
class FaceSignature:
    sample_id: str
    level: float                       # 整圈加权反射水平
    has_dot: bool
    dot_angle_deg: float | None
    dot_height_pct: float | None
    texture: np.ndarray = field(repr=False)   # 归一化纹理（除以自身均值），固定网格
    n_bins: int = 360

    def to_dict(self) -> dict:
        return {
            "sample_id": self.sample_id,
            "level": round(self.level, 6),
            "has_dot": self.has_dot,
            "dot_angle_deg": None if self.dot_angle_deg is None else round(self.dot_angle_deg, 4),
            "dot_height_pct": None if self.dot_height_pct is None else round(self.dot_height_pct, 4),
            "n_bins": self.n_bins,
        }


def _strip_first_harmonic(grid: np.ndarray) -> np.ndarray:
    """剔除一阶圆谐波：正/反转回差是纯一阶方位项，物理面纹理只含二/三阶谐波。

    回差属于扫描方向伪迹，不进物理面签名；去掉一阶后，正反转抽出的面纹理一致。
    """
    n = len(grid)
    k = np.arange(n)
    c1 = np.sum(grid * np.exp(-2j * np.pi * k / n)) / n
    return grid - 2.0 * np.real(c1 * np.exp(2j * np.pi * k / n))


def _fold_grid(scan: Scan, n_bins: int) -> np.ndarray:
    theta = np.mod(scan_angles(scan), 360.0)
    idx = np.floor(theta * (n_bins / 360.0)).astype(np.int64) % n_bins
    sums = np.bincount(idx, weights=scan.brightness, minlength=n_bins)
    counts = np.bincount(idx, minlength=n_bins)
    grid = np.full(n_bins, np.nan)
    ok = counts > 0
    grid[ok] = sums[ok] / counts[ok]
    # 个别空箱用环形邻居补齐（整圈扫描下通常不触发）
    if np.any(~ok):
        filled = grid.copy()
        for k in np.where(~ok)[0]:
            filled[k] = np.nanmean(np.roll(grid, n_bins // 2 - k))
        grid = filled
    return _strip_first_harmonic(grid)


def face_signature(scan: Scan, sample_id: str | None = None, n_bins: int = 360,
                   min_gap_deg: float = 2.0) -> FaceSignature:
    """从一次扫描提取物理面签名（与扫描方向、首帧/帧序无关）。"""
    level, _ = weighted_mean(scan_angles(scan), scan.brightness, min_gap_deg=min_gap_deg)
    peaks = find_peaks(scan_angles(scan), scan.brightness, source=scan.source,
                       min_gap_deg=min_gap_deg)
    grid = _fold_grid(scan, n_bins)
    texture = grid / float(np.mean(grid))
    if peaks:
        dot = max(peaks, key=lambda p: p.height_pct)
        return FaceSignature(sample_id or scan.name, level, True,
                             float(dot.angle_deg), float(dot.height_pct), texture, n_bins)
    return FaceSignature(sample_id or scan.name, level, False, None, None, texture, n_bins)


def texture_correlation(a: FaceSignature, b: FaceSignature) -> float:
    """归一化纹理的皮尔逊相关；网格不同则重采样到同一箱数。

    反光点是局部方向标记而非面纹理，比较前把双方点位 ±3σ 邻域（约 5°）掩码，
    使相关只反映与方向无关的整面谐波纹理。
    """
    ta, tb = a.texture, b.texture
    if len(ta) != len(tb):
        n = max(len(ta), len(tb))
        x = np.linspace(0.0, 360.0, len(ta), endpoint=False)
        ta = np.interp(np.linspace(0.0, 360.0, n, endpoint=False), x, ta, period=360.0)
        x = np.linspace(0.0, 360.0, len(tb), endpoint=False)
        tb = np.interp(np.linspace(0.0, 360.0, n, endpoint=False), x, tb, period=360.0)
    n = len(ta)
    mask = np.ones(n, dtype=bool)
    bin_deg = 360.0 / n
    bin_centers = (np.arange(n) + 0.5) * bin_deg
    for sig in (a, b):
        if sig.has_dot and sig.dot_angle_deg is not None:
            dist = np.abs((bin_centers - sig.dot_angle_deg + 180.0) % 360.0 - 180.0)
            mask &= dist > 5.0
    if mask.sum() < 8:
        mask = np.ones(n, dtype=bool)
    ta = ta[mask] - np.mean(ta[mask])
    tb = tb[mask] - np.mean(tb[mask])
    denom = np.linalg.norm(ta) * np.linalg.norm(tb)
    return float(np.dot(ta, tb) / denom) if denom > 0 else 0.0


def match_faces(a: FaceSignature, b: FaceSignature,
                level_tol_pct: float = LEVEL_MATCH_TOL_PCT,
                min_corr: float = TEXTURE_MATCH_MIN_R,
                compare_rotation: bool = False) -> dict:
    """判断两个签名是否同一物理面；逐条给出判别依据，拒绝跨物理面误认。

    compare_rotation=True 时容许反光点整体转动（只验面纹理/水平/点有无），
    用于同片换摆放朝向的物理面确认；默认还要求点位重合（同一摆放）。
    """
    level_rel = abs(a.level - b.level) / ((a.level + b.level) * 0.5) * 100.0
    corr = texture_correlation(a, b)
    dot_agree = a.has_dot == b.has_dot
    dot_err = None
    if a.has_dot and b.has_dot and a.dot_angle_deg is not None and b.dot_angle_deg is not None:
        dot_err = abs((a.dot_angle_deg - b.dot_angle_deg + 180.0) % 360.0 - 180.0)
    checks = {
        "level_rel_diff_pct": float(level_rel),
        "texture_correlation": corr,
        "dot_presence_agree": bool(dot_agree),
        "dot_angle_err_deg": dot_err,
        "level_within_tol": bool(level_rel <= level_tol_pct),
        "texture_within_tol": bool(corr >= min_corr),
    }
    position_ok = compare_rotation or dot_err is None or dot_err <= DOT_MATCH_TOL_DEG
    same = (checks["level_within_tol"] and checks["texture_within_tol"]
            and dot_agree and position_ok)
    checks["same_physical_face"] = bool(same)
    return checks
