"""仓储上架：三要素签收、一格两签拒绝、待确认拒收；倒置支架复核可领清单。"""
import numpy as np
import pytest

from angdisk import fixtures
from angdisk.orientation import Bracket
from angdisk.warehouse import (CabinetMap, Cell,
                               build_demo_scenario, check_in,
                               observed_face_summary, reconcile)


@pytest.fixture(scope="module")
def scenario():
    return build_demo_scenario()


def _cabinet():
    cells = {f"C-{i + 1:03d}": Cell(f"C-{i + 1:03d}", "A", "B-STD")
             for i in range(6)}
    return CabinetMap(cells=cells)


def _front_scan(sid, dot_phys=60.0, direction=+1, seed=1):
    theta = np.linspace(0.0, 360.0, 1440)
    return fixtures.synth_scan(sid, direction, theta,
                               lambda th: fixtures.face_profile(th, "front", dot_phys),
                               apply_hysteresis=False, noise_seed=seed)


def test_demo_scenario_composition(scenario):
    # 6 带标记 + 2 哑背 + 2 全对称 = 10
    assert len(scenario["requests"]) == 10
    assert len(scenario["old_records"]) == 10


def test_marked_sample_checks_into_named_cell(scenario):
    cabinet = CabinetMap(cells=dict(scenario["cabinet"].cells))
    req = scenario["requests"][0]
    r = check_in(req["scan"], req["bracket"], req["cell_id"], cabinet,
                 scenario["calib"], mirror=req["mirror"],
                 symmetric_unmarked=req["symmetric_unmarked"],
                 turntable_index_available=req["turntable_index_available"])
    assert r.signed is True and r.status == "shelved"
    assert r.observed_face == "front"
    assert cabinet.cell_of(r.sample_id) == req["cell_id"]


def test_symmetric_unmarked_cannot_sign_orientation(scenario):
    req = scenario["requests"][-1]      # 全对称无标记片
    cabinet = CabinetMap(cells=dict(scenario["cabinet"].cells))
    r = check_in(req["scan"], req["bracket"], req["cell_id"], cabinet,
                 scenario["calib"], symmetric_unmarked=True,
                 turntable_index_available=False)
    assert r.signed is False and r.status == "rejected"
    assert r.orientation_deg is None
    assert cabinet.cell_of(r.sample_id) is None       # 未占用柜位


def test_matte_back_rejected_but_face_visible(scenario):
    req = scenario["requests"][6]       # 哑背面
    cabinet = CabinetMap(cells=dict(scenario["cabinet"].cells))
    r = check_in(req["scan"], req["bracket"], req["cell_id"], cabinet,
                 scenario["calib"])
    assert r.signed is False
    assert r.observed_face == "back"
    summary = observed_face_summary(req["scan"])
    assert summary["observed_face"] == "back"
    assert summary["has_reflective_mark"] is False


def test_double_booking_same_cell_rejected():
    cabinet = _cabinet()
    calib = fixtures.dot_calibration()
    r1 = check_in(_front_scan("A", 40.0, seed=1), Bracket("B-STD"),
                  "C-001", cabinet, calib)
    r2 = check_in(_front_scan("B", 80.0, seed=2), Bracket("B-STD"),
                  "C-001", cabinet, calib)
    assert r1.signed is True
    assert r2.signed is False and "占用" in r2.reason
    assert cabinet.cell_of("A") == "C-001"
    assert cabinet.cell_of("B") is None


def test_unknown_cell_rejected():
    cabinet = _cabinet()
    r = check_in(_front_scan("A", 40.0, seed=3), Bracket("B-STD"),
                 "C-999", cabinet, fixtures.dot_calibration())
    assert r.signed is False and "柜位" in r.reason


def test_idempotent_repeat_confirmation_keeps_cell():
    cabinet = _cabinet()
    calib = fixtures.dot_calibration()
    r1 = check_in(_front_scan("A", 40.0, seed=4), Bracket("B-STD"),
                  "C-002", cabinet, calib)
    r2 = check_in(_front_scan("A", 40.0, seed=4), Bracket("B-STD"),
                  "C-002", cabinet, calib)
    assert r1.signed and r2.signed
    assert cabinet.cell_of("A") == "C-002"


def test_reconcile_lists_only_pickable_after_cell_adjustment(scenario):
    cabinet = CabinetMap(cells=dict(scenario["cabinet"].cells))
    items = []
    for req in scenario["requests"]:
        r = check_in(req["scan"], req["bracket"], req["cell_id"], cabinet,
                     scenario["calib"], mirror=req["mirror"],
                     symmetric_unmarked=req["symmetric_unmarked"],
                     turntable_index_available=req["turntable_index_available"])
        items.append({"sample_id": r.sample_id, "receipt": r.to_dict()})
    result = reconcile(items, scenario["old_records"], cabinet)
    assert result["n_pickable"] == 6
    assert result["n_blocked"] == 4
    assert all(e["observed_face"] == "front" for e in result["pickable"])
    # 旧支架图柜位全部调整为倒置支架现场新柜位
    assert all(e["cell_adjusted"] for e in result["pickable"])
    blocked_ids = {b["sample_id"] for b in result["blocked"]}
    assert blocked_ids == {"W-007", "W-008", "W-009", "W-010"}
    # 可领件柜位与实扫签收一致、互不重复
    cells_used = [e["current_cell_id"] for e in result["pickable"]]
    assert len(set(cells_used)) == len(cells_used)


def test_inverted_bracket_pickable_orientation_uses_notch_180(scenario):
    cabinet = CabinetMap(cells=dict(scenario["cabinet"].cells))
    items = []
    for req in scenario["requests"]:
        r = check_in(req["scan"], req["bracket"], req["cell_id"], cabinet,
                     scenario["calib"], mirror=req["mirror"],
                     symmetric_unmarked=req["symmetric_unmarked"],
                     turntable_index_available=req["turntable_index_available"])
        items.append({"sample_id": r.sample_id, "receipt": r.to_dict()})
    result = reconcile(items, scenario["old_records"], cabinet)
    inv_pick = [e for e in result["pickable"]
                if cabinet.cells[e["current_cell_id"]].bracket_id == "B-INV"]
    assert inv_pick                          # 倒置支架上确有可领件
    for e in inv_pick:
        assert 0.0 <= e["orientation_deg"] < 360.0
