"""整圈均值：10° 附近采样密度突增 10 倍时，角度加权均值与等角独立测量偏差 < 0.4%，
且审计能回查是哪一段加密扫描曾经把整圈均值拉偏。"""
import numpy as np

from angdisk import fixtures
from angdisk.align import scan_angles
from angdisk.average import mean_check, naive_mean, segment_audit, weighted_mean
from angdisk.stops import load_builtin_stops, reference_mean

REF = reference_mean(load_builtin_stops())


def _dense_scan(with_spot: bool):
    prof = fixtures.profile_base
    if with_spot:
        prof = fixtures.with_spot(prof, center_deg=10.0, height_pct=6.0, sigma_deg=2.0)
    base = fixtures.sweep_angles(0.0, 360.0, 1440, +1)          # 0.25° 均匀采样
    dense = np.linspace(5.0, 15.0, 400)                          # 10° 附近加密 10 倍
    theta = np.sort(np.concatenate([base, dense]))
    return fixtures.synth_scan("forward", +1, theta, prof, noise_seed=7)


def test_weighted_mean_robust_to_10x_density_jump_uniform():
    scan = _dense_scan(with_spot=False)
    chk = mean_check(scan_angles(scan), scan.brightness, REF)
    assert chk["full_circle"]
    assert abs(chk["deviation_pct"]) < 0.4
    assert chk["pass"]


def test_weighted_mean_robust_to_10x_density_jump_with_spot():
    scan = _dense_scan(with_spot=True)
    theta, b = scan_angles(scan), scan.brightness
    chk = mean_check(theta, b, REF)
    assert abs(chk["deviation_pct"]) < 0.4, chk
    assert chk["pass"]
    # 对照：朴素均值被加密段拉偏超过 0.4%
    naive_dev = (naive_mean(b) - REF) / REF * 100.0
    assert abs(naive_dev) > 0.4


def test_audit_identifies_densified_segment():
    scan = _dense_scan(with_spot=True)
    audit = segment_audit(scan_angles(scan), scan.brightness)
    flagged = audit["flagged"]
    assert flagged, "审计应标记出拉偏均值的加密段"
    # 被标记的区段必须覆盖 10° 附近的加密区（[0,10) 与 [10,20) 两个 10° 段）
    covered = set()
    for s in flagged:
        lo = s["range_deg"][0]
        covered.add(int(lo))
    assert covered <= {0, 10}
    assert len(flagged) >= 1
    top = max(flagged, key=lambda s: abs(s["bias_pct"]))
    assert top["range_deg"][0] in (0.0, 10.0)
    assert top["density_ratio"] >= 3.0
    # 审计解释力：被标记段的拉偏贡献与朴素均值实际拉偏同量级
    assert abs(audit["naive_pull_pct"]) > 0.4
    assert sum(s["bias_pct"] for s in flagged) > 0.2


def test_audit_clean_when_uniform_density():
    theta = fixtures.sweep_angles(0.0, 360.0, 1440, +1)
    scan = fixtures.synth_scan("forward", +1, theta, fixtures.profile_base, noise_seed=3)
    audit = segment_audit(scan_angles(scan), scan.brightness)
    assert audit["flagged"] == []
    assert abs(audit["naive_pull_pct"]) < 0.05


def test_weighted_mean_multicircle_folding():
    theta = fixtures.sweep_angles(0.0, 3 * 360.0, 4320, +1)      # 3 圈
    scan = fixtures.synth_scan("forward", +1, theta, fixtures.profile_base, noise_seed=5)
    mean_w, covered = weighted_mean(scan_angles(scan), scan.brightness)
    assert covered > 359.0
    assert abs((mean_w - REF) / REF * 100.0) < 0.4
