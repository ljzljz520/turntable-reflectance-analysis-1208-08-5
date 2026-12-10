"""不可判区间场景：起点旋到回差最大方位，窄峰落在正反转都未测到的区间。

- 界面/单据必须留下不可判方向范围；
- 插值伪峰不得当作实测峰；
- 补一圈稀疏但覆盖该段的独立角标后，峰位/峰值/扫描源逐个核回实物，
  且整圈平均仍守住 0.4% 容差。
"""
import numpy as np
import pytest

from angdisk import fixtures
from angdisk.align import hysteresis_curve, range_contains, scan_angles, unjudgeable_ranges
from angdisk.average import mean_check
from angdisk.model import Scan
from angdisk.peaks import classify_candidate, find_peaks, merge_peaks
from angdisk.report import build_report
from angdisk.stops import load_builtin_stops, reference_mean

REF = reference_mean(load_builtin_stops())
PEAK_HEIGHT_PCT = 4.0
PEAK_SIGMA_DEG = 0.9


def _full_circle_scans():
    th_f = fixtures.sweep_angles(0.0, 360.0, 1440, +1)
    th_r = fixtures.sweep_angles(0.0, 360.0, 1440, -1)
    fwd = fixtures.synth_scan("forward", +1, th_f, fixtures.profile_base, noise_seed=41)
    rev = fixtures.synth_scan("reverse", -1, th_r, fixtures.profile_base, noise_seed=42)
    return fwd, rev


def _gap_scans(start_deg: float, peak_deg: float):
    """正/反转覆盖同一 340° 扇区（转台往复摆动），上游 20° 双方均未测到。"""
    prof = fixtures.with_dot(fixtures.profile_base, peak_deg,
                             height_pct=PEAK_HEIGHT_PCT, sigma_deg=PEAK_SIGMA_DEG)
    th_f = fixtures.sweep_angles(start_deg, 340.0, 1360, +1)
    th_r = start_deg + 340.0 - fixtures.sweep_angles(0.0, 340.0, 1360, +1)
    fwd = fixtures.synth_scan("forward", +1, th_f, prof, noise_seed=43)
    rev = fixtures.synth_scan("reverse", -1, th_r, prof, noise_seed=44)
    return fwd, rev, prof


def _supplement(start_deg: float, prof) -> Scan:
    """稀疏但覆盖不可判段的独立角标圈：5° 网格 + 缺口附近 0.5° 加密，独立零位。"""
    grid = np.arange(0.0, 360.0, 5.0)
    lo, hi = (start_deg - 25.0) % 360.0, (start_deg + 5.0) % 360.0
    dense = np.array([a for a in np.arange(0.0, 360.0, 0.5)
                      if (a - lo) % 360.0 <= (hi - lo) % 360.0])
    theta = np.sort(np.concatenate([grid, dense]))
    return fixtures.synth_scan("supplement", +1, theta, prof, apply_hysteresis=False,
                               noise_seed=45, zero_count=fixtures.SUPP_ZERO_COUNT,
                               source="supplement")


@pytest.fixture(scope="module")
def scenario():
    fwd_full, rev_full = _full_circle_scans()
    _, _, max_at, _ = hysteresis_curve(fwd_full, rev_full)
    start = max_at                                # 起点旋到回差最大的方位
    peak_deg = (start - 10.0) % 360.0             # 窄峰落在正反转都未测到的区间
    fwd, rev, prof = _gap_scans(start, peak_deg)
    sup = _supplement(start, prof)
    return {"start": start, "peak_deg": peak_deg, "prof": prof,
            "fwd": fwd, "rev": rev, "sup": sup,
            "fwd_full": fwd_full, "rev_full": rev_full}


def test_hysteresis_max_orientation_found(scenario):
    # 回差幅值最大的方位有两个（相隔 180°），任其一即可
    dists = [abs((scenario["start"] - cand + 180) % 360 - 180)
             for cand in (fixtures.MAX_HYSTERESIS_DEG, fixtures.MAX_HYSTERESIS_DEG + 180.0)]
    assert min(dists) <= 3.0


def test_gap_is_unjudgeable_and_contains_peak(scenario):
    gaps = unjudgeable_ranges([scenario["fwd"], scenario["rev"]])
    assert len(gaps) == 1
    (a, b) = gaps[0]
    assert 19.0 <= b - a <= 21.0                   # 约 20° 的双方都未测到区间
    assert range_contains((a, b), scenario["peak_deg"])
    # 缺口紧邻起点上游（起点即回差最大方位）
    assert abs((scenario["start"] - b % 360.0 + 180) % 360 - 180) <= 1.0


def test_no_measured_peak_inside_gap(scenario):
    for s in (scenario["fwd"], scenario["rev"]):
        peaks = find_peaks(scan_angles(s), s.brightness, source=s.source)
        gaps = unjudgeable_ranges([scenario["fwd"], scenario["rev"]])
        for p in peaks:
            assert not any(range_contains(g, p.angle_deg) for g in gaps)


def test_interpolated_pseudo_peak_not_signable(scenario):
    """把真值曲线伪装成"插值重建曲线"加载：峰再逼真也只能是不可签的插值特征。"""
    from angdisk.report import build_report
    theta_dense = np.arange(0.0, 360.0, 0.25)
    fake = fixtures.synth_scan("interpolation", +1, theta_dense, scenario["prof"],
                               apply_hysteresis=False, noise_seed=None, source="interpolation")
    fake.measured = False
    report = build_report([scenario["fwd"], scenario["rev"], fake],
                          load_builtin_stops())
    assert report["unjudgeable_ranges"], "实测来源仍有不可判区间"
    assert report["peaks"] == [], "可签峰列表必须为空（插值峰不得混入）"
    feats = report["interpolated_features"]
    assert len(feats) == 1
    assert abs((feats[0]["angle_deg"] - scenario["peak_deg"] + 180) % 360 - 180) <= 1.0
    assert feats[0]["measured"] is False
    assert feats[0]["signable"] is False


def test_classify_candidate_guard(scenario):
    gaps = unjudgeable_ranges([scenario["fwd"], scenario["rev"]])
    ok, reason = classify_candidate(scenario["peak_deg"], gaps)
    assert not ok and "不可判" in reason
    ok2, _ = classify_candidate((scenario["start"] + 90.0) % 360.0, gaps)
    assert ok2


def test_report_before_supplement_marks_unjudgeable(scenario):
    report = build_report([scenario["fwd"], scenario["rev"]], load_builtin_stops())
    assert report["complete"] is False
    assert len(report["unjudgeable_ranges"]) == 1
    g = report["unjudgeable_ranges"][0]
    assert range_contains((g["start_deg"], g["end_deg"]), scenario["peak_deg"])
    assert report["full_circle_mean"]["full_circle"] is False
    assert report["checks"]["mean_pass"] is None     # 部分圈，整圈均值不可判
    assert report["peaks"] == []


def test_supplement_closes_gap_and_peak_verified_against_physical(scenario):
    scans = [scenario["fwd"], scenario["rev"], scenario["sup"]]
    assert unjudgeable_ranges(scans) == []
    report = build_report(scans, load_builtin_stops())
    assert report["complete"] is True
    assert report["pass"] is True

    assert len(report["peaks"]) == 1
    peak = report["peaks"][0]
    # 逐个核回实物：峰位、峰值、扫描源
    err = (peak["angle_deg"] - scenario["peak_deg"] + 180) % 360 - 180
    assert abs(err) <= 1.0
    assert abs(peak["height_pct"] - PEAK_HEIGHT_PCT) <= 0.6
    assert peak["sources"] == ["supplement"]
    assert peak["signable"] and peak["measured"]

    # 整圈平均仍守住 0.4% 容差
    m = report["full_circle_mean"]
    assert m["full_circle"] is True
    assert abs(m["deviation_pct"]) < 0.4
    assert m["pass"] is True


def test_mean_check_with_supplement_directly(scenario):
    scans = [scenario["fwd"], scenario["rev"], scenario["sup"]]
    theta = np.concatenate([scan_angles(s) for s in scans])
    b = np.concatenate([s.brightness for s in scans])
    chk = mean_check(theta, b, REF)
    assert chk["full_circle"]
    assert abs(chk["deviation_pct"]) < 0.4
