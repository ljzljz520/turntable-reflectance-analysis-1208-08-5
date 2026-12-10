"""内置测试反射片模型与场景合成器（测试/演示数据，固定种子可复现）。

物理约定：
- 均匀反射片基底 100%，含微小谐波不均匀（<=±0.25%）；
- 反转读数相对正转有随方位变化的回差，幅值 0.22%，最大回差方位 130°；
- 反光点：局部增亮标称 6%，标定合格区间 [5.2, 6.8]%，峰位容差 1°。
"""
from __future__ import annotations

import numpy as np

from .model import Scan

BASE_PCT = 100.0
HYST_AMP_PCT = 0.22
HYST_PHASE_DEG = 40.0          # 最大回差方位 = 40 + 90 = 130°
NOISE_SIGMA_PCT = 0.03
PPR = 3600                     # 编码器每圈脉冲
ZERO_COUNT = 7000.0            # 主角标零位计数
SUPP_ZERO_COUNT = 42000.0      # 补测独立角标零位计数（与主角标相互独立）

DOT_HEIGHT_PCT = 6.0
DOT_SIGMA_DEG = 0.8

POLISHED_LEVEL = 100.0       # 磨亮正面基底反射率
MATTE_LEVEL = 75.0           # 哑背基底反射率（与正面差距远大于任何扫描方向偏移）

MAX_HYSTERESIS_DEG = HYST_PHASE_DEG + 90.0  # 130°


def circ_delta(theta, center):
    return (np.asarray(theta, dtype=np.float64) - center + 180.0) % 360.0 - 180.0


def profile_base(theta) -> np.ndarray:
    """均匀反射片真值轮廓（微小谐波，整圈积分均值为 BASE_PCT）。"""
    t = np.deg2rad(np.asarray(theta, dtype=np.float64))
    return BASE_PCT * (1.0 + 0.0015 * np.sin(2 * t + np.deg2rad(30.0))
                       + 0.0010 * np.cos(3 * t + np.deg2rad(80.0)))


def hysteresis_pct(theta) -> np.ndarray:
    """反转相对正转的回差（%），随方位变化。"""
    return HYST_AMP_PCT * np.sin(np.deg2rad(np.asarray(theta, dtype=np.float64) - HYST_PHASE_DEG))


def with_dot(profile_fn, dot_angle_deg: float, height_pct: float = DOT_HEIGHT_PCT,
             sigma_deg: float = DOT_SIGMA_DEG):
    def prof(theta):
        t = np.asarray(theta, dtype=np.float64)
        bump = height_pct / 100.0 * np.exp(-0.5 * (circ_delta(t, dot_angle_deg) / sigma_deg) ** 2)
        return profile_fn(t) * (1.0 + bump)
    return prof


def with_spot(profile_fn, center_deg: float = 10.0, height_pct: float = 6.0,
              sigma_deg: float = 2.0):
    """局部污染斑（用于加密采样拉偏均值的场景）。"""
    return with_dot(profile_fn, center_deg, height_pct, sigma_deg)


def sweep_angles(start_deg: float, sweep_deg: float, n: int, direction: int) -> np.ndarray:
    span = np.linspace(0.0, sweep_deg, int(n))
    return start_deg + direction * span


def synth_scan(name: str, direction: int, theta_deg, profile_fn=None,
               apply_hysteresis: bool | None = None, noise_seed: int | None = None,
               zero_count: float = ZERO_COUNT, ppr: int = PPR, fps: float = 1000.0,
               source: str | None = None) -> Scan:
    """由物理角序列合成一帧帧扫描数据（计数与现场角标一致）。"""
    theta = np.asarray(theta_deg, dtype=np.float64)
    prof = profile_fn or profile_base
    b = prof(theta)
    if apply_hysteresis is None:
        apply_hysteresis = direction < 0
    if apply_hysteresis:
        b = b * (1.0 + hysteresis_pct(theta) / 100.0)
    if noise_seed is not None:
        rng = np.random.default_rng(noise_seed)
        b = b * (1.0 + rng.normal(0.0, NOISE_SIGMA_PCT / 100.0, size=b.shape))
    count = zero_count + theta / 360.0 * ppr
    t = np.arange(len(theta), dtype=np.float64) / fps
    return Scan(name=name, direction=direction, pulses_per_rev=ppr, zero_count=zero_count,
                t=t, count=count, brightness=b, source=source or name)


def builtin_stops_record(seed: int = 20261210) -> dict:
    """内置 12 停位测试记录（确定性生成，随包发布）。"""
    stops = (np.arange(12) * 30.0)
    rng = np.random.default_rng(seed)
    fwd = profile_base(stops) * (1.0 + rng.normal(0.0, NOISE_SIGMA_PCT / 100.0, 12))
    rev = (profile_base(stops) * (1.0 + hysteresis_pct(stops) / 100.0)
           * (1.0 + rng.normal(0.0, NOISE_SIGMA_PCT / 100.0, 12)))
    return {
        "reflector": "uniform-test-disk",
        "units": "reflectance_pct",
        "stops_deg": stops.tolist(),
        "forward": fwd.tolist(),
        "reverse": rev.tolist(),
        "note": "均匀反射片 12 等角停位正/反转读数；每停位相对差须 <= 0.4%",
    }


def dot_calibration() -> dict:
    return {
        "dot": {
            "nominal_pct": DOT_HEIGHT_PCT,
            "brightening_min_pct": 5.2,
            "brightening_max_pct": 6.8,
        },
        "peak_angle_tol_deg": 1.0,
        "expected_angle_deg": None,
    }


# ---------------- 仓储环节：磨亮面 / 哑背面 / 镜面试样 ----------------

def polished_face_profile(theta) -> np.ndarray:
    """磨亮面轮廓：沿用均匀测试片谐波纹理，基底 100%（方向无关的物理面纹理）。"""
    return profile_base(theta)


def matte_face_profile(theta, level: float = MATTE_LEVEL) -> np.ndarray:
    """哑背面轮廓：低反射基底 + 独立谐波纹理（与磨亮面明显不同，整圈均值为 level）。"""
    t = np.deg2rad(np.asarray(theta, dtype=np.float64))
    return level * (1.0 + 0.0020 * np.sin(2 * t + np.deg2rad(210.0))
                    + 0.0015 * np.cos(3 * t + np.deg2rad(20.0)))


def face_profile(theta, face: str, dot_angle_deg: float | None = None,
                 dot_height_pct: float = DOT_HEIGHT_PCT):
    """按物理面取轮廓：front 磨亮（可带反光标记），back 哑背且从不带反光标记。"""
    base = polished_face_profile if face == "front" else matte_face_profile
    if face == "front" and dot_angle_deg is not None:
        return with_dot(base, dot_angle_deg, height_pct=dot_height_pct)(theta)
    return base(theta)
