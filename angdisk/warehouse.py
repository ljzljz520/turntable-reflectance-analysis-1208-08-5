"""仓储上架与对账：库管看读数办签收；倒置支架换型后复核实际可领上架件。

签收三要素：实物正面（方向无关的反光标记校准）、支架缺口（朝向基准）、
对应柜位（占用校验，杜绝一格两签）。无角标对称片朝向不可签，一律拒收待确认。
"""
from __future__ import annotations

from dataclasses import dataclass, asdict, field

from .model import Scan
from .orientation import (Bracket, OrientationResult, classify_face_by_level,
                          identify_orientation)
from .peaks import find_peaks
from .align import scan_angles


@dataclass
class Cell:
    cell_id: str
    zone: str
    bracket_id: str


@dataclass
class Receipt:
    sample_id: str
    cell_id: str
    bracket_id: str
    signed: bool
    status: str
    observed_face: str | None
    orientation_deg: float | None
    display_orientation_deg: float | None
    mirror: bool
    reason: str

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class CabinetMap:
    cells: dict[str, Cell]
    occupancy: dict[str, str] = field(default_factory=dict)   # cell_id -> sample_id

    def reserve(self, cell_id: str, sample_id: str) -> None:
        if cell_id not in self.cells:
            raise KeyError(f"柜位 {cell_id} 不存在")
        if cell_id in self.occupancy and self.occupancy[cell_id] != sample_id:
            raise ValueError(f"柜位 {cell_id} 已被 {self.occupancy[cell_id]} 占用，禁止一格两签")
        self.occupancy[cell_id] = sample_id

    def cell_of(self, sample_id: str) -> str | None:
        for cell_id, sid in self.occupancy.items():
            if sid == sample_id:
                return cell_id
        return None


def check_in(scan: Scan, bracket: Bracket, cell_id: str, cabinet: CabinetMap,
             calib: dict, *, sample_id: str | None = None, mirror: bool = False,
             symmetric_unmarked: bool = False,
             turntable_index_available: bool = True) -> Receipt:
    """选定实物正面、支架缺口与柜位后的签收；朝向不可签或柜位冲突时拒收。"""
    sid = sample_id or scan.name
    r: OrientationResult = identify_orientation(
        scan, bracket, calib, sample_id=sid, mirror=mirror,
        symmetric_unmarked=symmetric_unmarked,
        turntable_index_available=turntable_index_available)
    if not r.signable:
        return Receipt(sid, cell_id, bracket.bracket_id, False, "rejected",
                       r.observed_face, None, None, mirror,
                       f"朝向待确认，暂不可签：{r.reason}")
    try:
        cabinet.reserve(cell_id, sid)
    except (KeyError, ValueError) as exc:
        return Receipt(sid, cell_id, bracket.bracket_id, False, "rejected",
                       r.observed_face, r.orientation_deg, r.display_orientation_deg,
                       mirror, f"柜位校验失败：{exc}")
    return Receipt(sid, cell_id, bracket.bracket_id, True, "shelved",
                   r.observed_face, r.orientation_deg, r.display_orientation_deg,
                   mirror, r.reason)


@dataclass
class OldBracketRecord:
    """旧支架图中的历史上架记录（换倒置支架前的人工登记）。"""
    sample_id: str
    old_cell_id: str
    old_bracket_id: str
    face: str
    has_reflective_mark: bool


def reconcile(samples: list[dict], old_records: list[OldBracketRecord],
              cabinet: CabinetMap) -> dict:
    """同支架实扫结果对旧支架图复核：调整柜位后给出实际可领上架件清单。

    samples 每项含 check_in 后的 Receipt（to_dict）与实扫判别信息；
    只有已签收、正面、且柜位仍有效的样件才进入可领清单。
    """
    old_by_id = {r.sample_id: r for r in old_records}
    pickable, blocked = [], []
    for item in samples:
        sid = item["sample_id"]
        old = old_by_id.get(sid)
        current_cell = cabinet.cell_of(sid)
        receipt = item["receipt"]
        if not receipt["signed"] or current_cell is None:
            blocked.append({
                "sample_id": sid,
                "old_cell_id": old.old_cell_id if old else None,
                "current_cell_id": current_cell,
                "reason": receipt["reason"],
            })
            continue
        cell = cabinet.cells[current_cell]
        entry = {
            "sample_id": sid,
            "old_cell_id": old.old_cell_id if old else None,
            "current_cell_id": current_cell,
            "zone": cell.zone,
            "bracket_id": cell.bracket_id,
            "observed_face": receipt["observed_face"],
            "orientation_deg": receipt["orientation_deg"],
            "cell_adjusted": bool(old and old.old_cell_id != current_cell),
        }
        pickable.append(entry)
    return {
        "n_inputs": len(samples),
        "n_pickable": len(pickable),
        "n_blocked": len(blocked),
        "pickable": pickable,
        "blocked": blocked,
    }


def observed_face_summary(scan: Scan) -> dict:
    """供界面展示的实扫面别摘要（无标记对称片也能看到面别读数，但不签朝向）。"""
    level_sig_peaks = find_peaks(scan_angles(scan), scan.brightness, source=scan.source)
    from .face import face_signature
    sig = face_signature(scan)
    return {
        "sample_id": scan.name,
        "weighted_level": sig.level,
        "observed_face": classify_face_by_level(sig.level),
        "has_reflective_mark": bool(level_sig_peaks),
        "dot_angle_deg": (max(level_sig_peaks, key=lambda p: p.height_pct).angle_deg
                          if level_sig_peaks else None),
    }


def build_demo_scenario(seed: int = 20261210):
    """换型现场：转盘缺一个角标 + 倒置支架；含镜面、哑背、无标记对称片与旧支架图。"""
    import numpy as np

    from .fixtures import ZERO_COUNT, dot_calibration, face_profile, synth_scan

    std = Bracket("B-STD", inverted=False)
    inv = Bracket("B-INV", inverted=True)
    cells = {f"C-{i + 1:03d}": Cell(f"C-{i + 1:03d}", "A" if i < 6 else "B",
                                    "B-INV" if i % 2 else "B-STD")
             for i in range(12)}
    cabinet = CabinetMap(cells=cells)
    rng = np.random.default_rng(seed)
    requests, old_records = [], []
    # 6 片带反光标记：镜面/倒置/缺角标组合
    for i in range(6):
        sid = f"W-{i + 1:03d}"
        bracket = inv if i % 2 else std
        mirror = (i == 5)
        missing_index = (i % 3 == 2)
        placement = float(rng.uniform(0.0, 360.0))
        dot_phys = float((bracket.notch_angle_deg + placement) % 360.0)
        theta = np.linspace(0.0, 360.0, 1440)
        scan = synth_scan(sid, +1 if i % 2 == 0 else -1, theta,
                          lambda th, d=dot_phys: face_profile(th, "front", d),
                          apply_hysteresis=False, noise_seed=seed + i,
                          zero_count=ZERO_COUNT)
        requests.append({"scan": scan, "bracket": bracket, "cell_id": f"C-{i + 1:03d}",
                         "mirror": mirror, "symmetric_unmarked": False,
                         "turntable_index_available": not missing_index})
        old_records.append(OldBracketRecord(sid, f"OLD-{i + 1:03d}", "B-OLD",
                                            "front", True))
    # 2 片哑背面：面别可认、朝向不可签
    for j in range(2):
        i = 6 + j
        sid = f"W-{i + 1:03d}"
        theta = np.linspace(0.0, 360.0, 1440)
        scan = synth_scan(sid, -1, theta, lambda th: face_profile(th, "back"),
                          noise_seed=seed + i, zero_count=ZERO_COUNT)
        requests.append({"scan": scan, "bracket": std, "cell_id": f"C-{i + 1:03d}",
                         "mirror": False, "symmetric_unmarked": False,
                         "turntable_index_available": True})
        old_records.append(OldBracketRecord(sid, f"OLD-{i + 1:03d}", "B-OLD",
                                            "back", False))
    # 2 片全对称无方向标记：统一待确认，禁止签朝向
    for j in range(2):
        i = 8 + j
        sid = f"W-{i + 1:03d}"
        bracket = inv if j == 0 else std
        theta = np.linspace(0.0, 360.0, 1440)
        scan = synth_scan(sid, +1, theta, lambda th: face_profile(th, "front"),
                          apply_hysteresis=False, noise_seed=seed + i,
                          zero_count=ZERO_COUNT)
        requests.append({"scan": scan, "bracket": bracket, "cell_id": f"C-{i + 1:03d}",
                         "mirror": False, "symmetric_unmarked": True,
                         "turntable_index_available": False})
        old_records.append(OldBracketRecord(sid, f"OLD-{i + 1:03d}", "B-OLD",
                                            "front", False))
    return {"cabinet": cabinet, "calib": dot_calibration(),
            "requests": requests, "old_records": old_records}
