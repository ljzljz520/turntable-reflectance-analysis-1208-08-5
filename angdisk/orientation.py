"""领取界面朝向识别：对照实体角标检查摆放朝向，逐片与实摆照片吻合。

判别纪律：
- 带反光标记的样片：标记的局部增亮走与方向无关的标定，据此判断正面；
  朝向角只相对支架缺口给出（转盘缺角标时也不依赖转台绝对零位）；
- 镜面试样：屏幕显示与实物左右相反，同时给出实物朝向与镜像显示朝向；
- 各方向完全对称且无方向标记：一律 status=pending（待确认），绝不乱下结论。
"""
from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np

from .face import face_signature
from .fixtures import (MATTE_LEVEL, POLISHED_LEVEL, ZERO_COUNT,
                       face_profile, synth_scan)
from .model import Scan
from .peaks import calibration_check, find_peaks
from .align import scan_angles

ORIENTATION_TOL_DEG = 1.0
FACE_LEVEL_TOL_PCT = 15.0      # 磨亮 100 / 哑背 75，相对差约 28.6%，门槛只用于面别归类


@dataclass
class Bracket:
    bracket_id: str
    inverted: bool = False

    @property
    def notch_angle_deg(self) -> float:
        """支架缺口在扫描物理角坐标系中的方位：倒置支架缺口翻转 180°。"""
        return 180.0 if self.inverted else 0.0


@dataclass
class PlacementPhoto:
    """实摆照片真值：朝上物理面、相对支架缺口的摆放朝向（°）、是否镜面试样。"""
    sample_id: str
    face: str                       # "front" / "back"
    orientation_deg: float | None   # 带标记样片的实物摆放朝向；无标记为 None
    mirror: bool = False
    bracket_id: str = "B-STD"
    cell_id: str = ""


@dataclass
class OrientationResult:
    sample_id: str
    bracket_id: str
    observed_face: str | None
    status: str                     # "confirmed" / "pending"
    signable: bool
    orientation_deg: float | None
    display_orientation_deg: float | None
    mirror: bool
    turntable_index_available: bool
    reason: str

    def to_dict(self) -> dict:
        return asdict(self)


def classify_face_by_level(level: float) -> str:
    """按整圈加权反射水平归类物理面（磨亮正面 vs 哑背面）。"""
    d_front = abs(level - POLISHED_LEVEL) / POLISHED_LEVEL * 100.0
    d_back = abs(level - MATTE_LEVEL) / MATTE_LEVEL * 100.0
    if min(d_front, d_back) > FACE_LEVEL_TOL_PCT:
        raise ValueError(f"反射水平 {level:.2f} 既非磨亮面也非哑背面，无法归类")
    return "front" if d_front < d_back else "back"


def _angdiff(a: float, b: float) -> float:
    return abs((a - b + 180.0) % 360.0 - 180.0)


def identify_orientation(scan: Scan, bracket: Bracket, calib: dict, *,
                         sample_id: str | None = None, mirror: bool = False,
                         symmetric_unmarked: bool = False,
                         turntable_index_available: bool = True) -> OrientationResult:
    """从一次上架扫描识别朝向；无方向标记时返回 pending 而非猜测。"""
    sid = sample_id or scan.name
    sig = face_signature(scan, sample_id=sid)
    observed_face = classify_face_by_level(sig.level)
    peaks = find_peaks(scan_angles(scan), scan.brightness, source=scan.source)

    if not peaks:
        if symmetric_unmarked:
            reason = "各方向完全对称且无方向标记，统一标为待确认，不签署朝向"
        elif observed_face == "back":
            reason = "哑背面无反光标记，面别可认但摆放朝向不可签，待人工确认"
        else:
            reason = "未检出方向标记，朝向不可签，待人工确认"
        return OrientationResult(sid, bracket.bracket_id, observed_face, "pending", False,
                                 None, None, mirror, turntable_index_available, reason)

    dot = max(peaks, key=lambda p: p.height_pct)
    chk = calibration_check(dot.height_pct, calib)
    if not chk["within_range"]:
        return OrientationResult(sid, bracket.bracket_id, observed_face, "pending", False,
                                 None, None, mirror, turntable_index_available,
                                 f"反光标记增亮 {dot.height_pct:.3f}% 超出与方向无关的标定范围，待确认")

    # 标记只存在于磨亮正面 -> 正面判断与扫描方向、转台角标均无关
    observed_face = "front"
    orientation = float((dot.angle_deg - bracket.notch_angle_deg) % 360.0)
    display = float((-orientation) % 360.0) if mirror else orientation
    ref = "转台角标缺失，朝向仅相对支架缺口给出" if not turntable_index_available else "相对支架缺口"
    reason = (f"反光标记增亮 {dot.height_pct:.3f}% 落在标定范围，方向无关校准判定正面；"
              f"朝向角{ref}（倒置支架缺口已折 180°）")
    return OrientationResult(sid, bracket.bracket_id, "front", "confirmed", True,
                             orientation, display, mirror,
                             turntable_index_available, reason)


def verify_against_photo(result: OrientationResult, photo: PlacementPhoto) -> dict:
    """逐片核对识别朝向与实摆照片；全对称无标记片以 pending 为正确处置。"""
    face_ok = result.observed_face == photo.face
    angle_err = None
    angle_ok = None
    display_err = None
    if photo.orientation_deg is None:
        pending_ok = result.status == "pending"
        return {"sample_id": photo.sample_id, "face_ok": face_ok,
                "status_pending_as_required": pending_ok, "match": bool(face_ok and pending_ok),
                "angle_err_deg": None, "display_err_deg": None}
    if result.orientation_deg is None:
        return {"sample_id": photo.sample_id, "face_ok": face_ok,
                "status_pending_as_required": False, "match": False,
                "angle_err_deg": None, "display_err_deg": None}
    angle_err = _angdiff(result.orientation_deg, photo.orientation_deg)
    angle_ok = angle_err <= ORIENTATION_TOL_DEG
    if photo.mirror:
        expected_display = (-photo.orientation_deg) % 360.0
        display_err = _angdiff(result.display_orientation_deg, expected_display)
    match = bool(face_ok and angle_ok and
                 (display_err is None or display_err <= ORIENTATION_TOL_DEG))
    return {"sample_id": photo.sample_id, "face_ok": face_ok,
            "status_pending_as_required": None, "angle_err_deg": angle_err,
            "display_err_deg": display_err, "match": match}


def _build_trial(n: int, seed: int):
    """合成 n 片盲样：带标记正面（含镜面/倒置支架）、哑背、全对称无标记各占固定比例。"""
    rng = np.random.default_rng(seed)
    n_symmetric = max(1, round(n * 0.2))
    n_back = max(1, round(n * 0.15))
    n_marked = n - n_symmetric - n_back
    brackets = {"B-STD": Bracket("B-STD", inverted=False),
                "B-INV": Bracket("B-INV", inverted=True)}
    specs, photos, scans = [], [], []
    for i in range(n):
        sid = f"S-{i + 1:03d}"
        if i < n_marked:
            mirror = (i % 5 == 4)
            bracket = brackets["B-INV"] if (i % 4 == 3) else brackets["B-STD"]
            placement = float(rng.uniform(0.0, 360.0))
            dot_phys = float((bracket.notch_angle_deg + placement) % 360.0)
            theta = np.linspace(0.0, 360.0, 1440)
            prof = lambda th, d=dot_phys: face_profile(th, "front", d)
            scan = synth_scan(sid, +1, theta, prof, apply_hysteresis=False,
                              noise_seed=seed + i, zero_count=ZERO_COUNT)
            specs.append({"sample_id": sid, "mirror": mirror, "symmetric_unmarked": False,
                          "bracket": bracket, "turntable_index_available": i % 7 != 6})
            photos.append(PlacementPhoto(sid, "front", placement, mirror,
                                         bracket.bracket_id, f"C-{i + 1:03d}"))
        elif i < n_marked + n_back:
            bracket = brackets["B-STD"]
            theta = np.linspace(0.0, 360.0, 1440)
            scan = synth_scan(sid, -1, theta, lambda th: face_profile(th, "back"),
                              noise_seed=seed + i, zero_count=ZERO_COUNT)
            specs.append({"sample_id": sid, "mirror": False, "symmetric_unmarked": False,
                          "bracket": bracket, "turntable_index_available": True})
            photos.append(PlacementPhoto(sid, "back", None, False,
                                         bracket.bracket_id, f"C-{i + 1:03d}"))
        else:
            bracket = brackets["B-INV"] if (i % 2 == 0) else brackets["B-STD"]
            theta = np.linspace(0.0, 360.0, 1440)
            scan = synth_scan(sid, +1, theta, lambda th: face_profile(th, "front"),
                              apply_hysteresis=False, noise_seed=seed + i,
                              zero_count=ZERO_COUNT)
            specs.append({"sample_id": sid, "mirror": False, "symmetric_unmarked": True,
                          "bracket": bracket, "turntable_index_available": False})
            photos.append(PlacementPhoto(sid, "front", None, False,
                                         bracket.bracket_id, f"C-{i + 1:03d}"))
        scans.append(scan)
    return specs, photos, scans, brackets


def blind_trial(n: int = 30, calib: dict | None = None, seed: int = 20261210) -> dict:
    """n 片盲样端到端验证：每片识别朝向须与实摆照片逐片吻合。"""
    from .fixtures import dot_calibration
    calib = calib or dot_calibration()
    specs, photos, scans, brackets = _build_trial(n, seed)
    results, checks = [], []
    for spec, photo, scan in zip(specs, photos, scans):
        r = identify_orientation(
            scan, spec["bracket"], calib, sample_id=spec["sample_id"],
            mirror=spec["mirror"], symmetric_unmarked=spec["symmetric_unmarked"],
            turntable_index_available=spec["turntable_index_available"])
        results.append(r)
        checks.append(verify_against_photo(r, photo))
    n_pending = sum(1 for r in results if r.status == "pending")
    n_confirmed = sum(1 for r in results if r.status == "confirmed")
    all_match = all(c["match"] for c in checks)
    return {
        "n_samples": n,
        "n_confirmed": n_confirmed,
        "n_pending": n_pending,
        "all_match_photos": bool(all_match),
        "pass": bool(all_match and n == len(results)),
        "results": [r.to_dict() for r in results],
        "photo_checks": checks,
        "photos": [asdict(p) for p in photos],
    }
