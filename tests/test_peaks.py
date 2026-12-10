"""反光点：局部增亮落在标定范围；峰位跟随实物转动，误差 <= 1°；首帧重选不移位。"""
import numpy as np
import pytest

from angdisk import fixtures
from angdisk.align import align_scan, scan_angles
from angdisk.peaks import calibration_check, find_peaks, merge_peaks

CALIB = fixtures.dot_calibration()


def _dot_scans(dot_angle: float):
    prof = fixtures.with_dot(fixtures.profile_base, dot_angle)
    th_f = fixtures.sweep_angles(40.0, 720.0, 2880, +1)          # 2 圈
    th_r = fixtures.sweep_angles(310.0, 720.0, 2880, -1)
    fwd = fixtures.synth_scan("forward", +1, th_f, prof, noise_seed=21)
    rev = fixtures.synth_scan("reverse", -1, th_r, prof, noise_seed=22)
    return fwd, rev


def _merged_peak(scans):
    peaks = []
    for s in scans:
        peaks += find_peaks(scan_angles(s), s.brightness, source=s.source)
    merged = merge_peaks(peaks)
    assert len(merged) == 1, f"应只检出一个峰，实际 {len(merged)}"
    return merged[0]


def test_dot_brightening_within_calibration():
    peak = _merged_peak(_dot_scans(100.0))
    chk = calibration_check(peak["height_pct"], CALIB)
    assert chk["within_range"], f"局部增亮 {peak['height_pct']:.3f}% 不在标定范围 {chk['range_pct']}"
    assert abs(peak["height_pct"] - fixtures.DOT_HEIGHT_PCT) < 0.3


def test_peak_angle_error_within_1deg():
    peak = _merged_peak(_dot_scans(100.0))
    err = (peak["angle_deg"] - 100.0 + 180.0) % 360.0 - 180.0
    assert abs(err) <= 1.0
    assert set(peak["sources"]) == {"forward", "reverse"}


@pytest.mark.parametrize("rotation", [17.0, 37.0, 123.0, 250.0])
def test_peak_angle_follows_physical_rotation(rotation):
    base = _merged_peak(_dot_scans(100.0))
    moved = _merged_peak(_dot_scans(100.0 + rotation))
    delta = (moved["angle_deg"] - base["angle_deg"] - rotation + 180.0) % 360.0 - 180.0
    assert abs(delta) <= 1.0, f"实物转 {rotation}°，峰位跟随偏差 {delta:.3f}°"
    err = (moved["angle_deg"] - (100.0 + rotation) + 180.0) % 360.0 - 180.0
    assert abs(err) <= 1.0


@pytest.mark.parametrize("first_frame", [0, 11, 700, 2879])
def test_peak_angle_fixed_under_first_frame_reselection(first_frame):
    fwd, _ = _dot_scans(100.0)
    theta, b, _ = align_scan(fwd, first_frame=first_frame)
    peaks = find_peaks(theta, b, source="forward")
    assert len(peaks) == 1
    err = (peaks[0].angle_deg - 100.0 + 180.0) % 360.0 - 180.0
    assert abs(err) <= 1.0


def test_peak_angle_fixed_under_count_origin_shift():
    """采集起点计数任意（首帧落在任意方位），峰位物理角不变。"""
    angles = []
    for start in (0.0, 137.0, 259.5):
        prof = fixtures.with_dot(fixtures.profile_base, 100.0)
        th = fixtures.sweep_angles(start, 360.0, 1440, +1)
        s = fixtures.synth_scan("forward", +1, th, prof, noise_seed=31)
        peaks = find_peaks(scan_angles(s), s.brightness, source="forward")
        assert len(peaks) == 1
        angles.append(peaks[0].angle_deg)
    spread = (max(angles) - min(angles) + 180.0) % 360.0 - 180.0
    assert abs(spread) <= 1.0
