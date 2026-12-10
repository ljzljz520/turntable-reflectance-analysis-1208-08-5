"""领取界面朝向识别：30 片盲样逐片比对实摆照片；镜面试样；全对称待确认。"""
import numpy as np
import pytest

from angdisk import fixtures
from angdisk.orientation import (Bracket, ORIENTATION_TOL_DEG, PlacementPhoto,
                                 blind_trial, classify_face_by_level,
                                 identify_orientation, verify_against_photo)

CALIB = fixtures.dot_calibration()


def _front_scan(sid, dot_phys, direction=+1, seed=1):
    theta = np.linspace(0.0, 360.0, 1440)
    return fixtures.synth_scan(sid, direction, theta,
                               lambda th: fixtures.face_profile(th, "front", dot_phys),
                               apply_hysteresis=False, noise_seed=seed)


def _symmetric_scan(sid, seed=2):
    theta = np.linspace(0.0, 360.0, 1440)
    return fixtures.synth_scan(sid, +1, theta,
                               lambda th: fixtures.face_profile(th, "front"),
                               apply_hysteresis=False, noise_seed=seed)


def _back_scan(sid, seed=3):
    theta = np.linspace(0.0, 360.0, 1440)
    return fixtures.synth_scan(sid, -1, theta,
                               lambda th: fixtures.face_profile(th, "back"),
                               noise_seed=seed)


def test_blind_trial_all_30_match_photos():
    trial = blind_trial(n=30)
    assert trial["n_samples"] == 30
    assert trial["pass"] is True
    assert trial["all_match_photos"] is True
    assert trial["n_pending"] >= 1
    assert trial["n_confirmed"] + trial["n_pending"] == 30
    for c in trial["photo_checks"]:
        assert c["match"] is True


def test_blind_trial_deterministic():
    a = blind_trial(n=30, seed=42)
    b = blind_trial(n=30, seed=42)
    assert a["results"] == b["results"]


def test_symmetric_unmarked_is_pending_never_guessed():
    std = Bracket("B-STD")
    r = identify_orientation(_symmetric_scan("SYM"), std, CALIB,
                             symmetric_unmarked=True,
                             turntable_index_available=False)
    assert r.status == "pending"
    assert r.signable is False
    assert r.orientation_deg is None
    assert r.observed_face == "front"
    photo = PlacementPhoto("SYM", "front", None, False)
    assert verify_against_photo(r, photo)["match"] is True


def test_matte_back_is_pending_but_face_recognized():
    r = identify_orientation(_back_scan("BACK"), Bracket("B-STD"), CALIB)
    assert r.status == "pending" and r.signable is False
    assert r.observed_face == "back"
    assert "哑背" in r.reason


def test_marked_front_confirmed_relative_to_notch():
    std = Bracket("B-STD")                     # 缺口在 0°
    placement = 58.0
    r = identify_orientation(_front_scan("M1", dot_phys=placement, seed=5),
                             std, CALIB)
    assert r.status == "confirmed" and r.signable is True
    assert r.observed_face == "front"
    assert abs(r.orientation_deg - placement) <= ORIENTATION_TOL_DEG


def test_inverted_bracket_flips_orientation_by_180():
    inv = Bracket("B-INV", inverted=True)      # 缺口在 180°
    dot_phys = 220.0
    r = identify_orientation(_front_scan("M2", dot_phys=dot_phys, seed=6),
                             inv, CALIB)
    # 同一实物摆放朝向 = dot 物理角 - 缺口 180°
    assert abs(r.orientation_deg - 40.0) <= ORIENTATION_TOL_DEG
    # 与正常支架（缺口 0°）测得的缺口相对角相差正好 180°
    r_std = identify_orientation(_front_scan("M2", dot_phys=dot_phys, seed=6),
                                 Bracket("B-STD"), CALIB)
    delta = abs((r_std.orientation_deg - r.orientation_deg + 180) % 360 - 180)
    assert abs(delta - 180.0) <= ORIENTATION_TOL_DEG


def test_mirror_specimen_display_is_left_right_flipped():
    placement = 70.0
    r = identify_orientation(_front_scan("MIR", dot_phys=placement, seed=7),
                             Bracket("B-STD"), CALIB, mirror=True)
    assert r.mirror is True
    assert abs(r.orientation_deg - placement) <= ORIENTATION_TOL_DEG
    assert abs(r.display_orientation_deg - ((-placement) % 360.0)) <= ORIENTATION_TOL_DEG
    photo = PlacementPhoto("MIR", "front", placement, mirror=True)
    chk = verify_against_photo(r, photo)
    assert chk["match"] is True
    assert chk["display_err_deg"] <= ORIENTATION_TOL_DEG


def test_missing_turntable_index_still_judges_front_via_calibration():
    placement = 130.0
    r = identify_orientation(_front_scan("M3", dot_phys=placement, seed=8),
                             Bracket("B-STD"), CALIB,
                             turntable_index_available=False)
    assert r.status == "confirmed" and r.signable is True
    assert r.turntable_index_available is False
    assert abs(r.orientation_deg - placement) <= ORIENTATION_TOL_DEG
    assert "转台角标缺失" in r.reason


def test_direction_independent_front_judgement_under_reverse_scan():
    fwd = identify_orientation(_front_scan("M4", 90.0, +1, seed=9),
                               Bracket("B-STD"), CALIB)
    rev = identify_orientation(_front_scan("M4", 90.0, -1, seed=10),
                               Bracket("B-STD"), CALIB)
    assert fwd.observed_face == rev.observed_face == "front"
    assert abs(fwd.orientation_deg - rev.orientation_deg) <= ORIENTATION_TOL_DEG


def test_out_of_calibration_mark_becomes_pending():
    bad_calib = {"dot": {"nominal_pct": 6.0,
                         "brightening_min_pct": 9.0,
                         "brightening_max_pct": 10.0}}
    r = identify_orientation(_front_scan("M5", 45.0, seed=11),
                             Bracket("B-STD"), bad_calib)
    assert r.status == "pending" and r.signable is False
    assert "标定范围" in r.reason


def test_face_level_classifier():
    assert classify_face_by_level(fixtures.POLISHED_LEVEL) == "front"
    assert classify_face_by_level(fixtures.MATTE_LEVEL) == "back"
    with pytest.raises(ValueError):
        classify_face_by_level(20.0)


def test_photo_mismatch_is_detected():
    r = identify_orientation(_front_scan("M6", 30.0, seed=12),
                             Bracket("B-STD"), CALIB)
    photo = PlacementPhoto("M6", "front", 200.0, False)   # 实摆照片朝向不同
    chk = verify_against_photo(r, photo)
    assert chk["match"] is False
    assert chk["angle_err_deg"] > 100.0
