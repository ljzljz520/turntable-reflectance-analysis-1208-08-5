"""角度对齐：任意首帧下，同一物理朝向的亮度按现场角标对齐。"""
import numpy as np
import pytest

from angdisk import fixtures
from angdisk.align import (align_scan, align_to_chart, chart, physical_angles,
                           scan_angles)

PROF = fixtures.with_dot(fixtures.profile_base, 100.0)


def _scans():
    th_f = fixtures.sweep_angles(40.0, 360.0, 1440, +1)
    th_r = fixtures.sweep_angles(310.0, 360.0, 1440, -1)
    fwd = fixtures.synth_scan("forward", +1, th_f, PROF, noise_seed=1)
    rev = fixtures.synth_scan("reverse", -1, th_r, PROF, noise_seed=2)
    return fwd, rev


def test_same_physical_orientation_aligns_across_directions():
    fwd, rev = _scans()
    th_f, b_f = scan_angles(fwd), fwd.brightness
    th_r, b_r = scan_angles(rev), rev.brightness
    order = np.argsort(th_r)
    rev_on_fwd = np.interp(th_f, th_r[order], b_r[order], period=360.0)
    # 回差幅值 0.22% + 噪声，两方向同一物理朝向读数应一致到 0.5% 以内
    rel = np.abs(rev_on_fwd - b_f) / b_f * 100.0
    assert np.max(rel) < 0.5
    assert np.mean(rel) < 0.15


def test_aligned_profile_matches_ground_truth():
    fwd, _ = _scans()
    th = scan_angles(fwd)
    truth = PROF(th)
    rel = np.abs(fwd.brightness - truth) / truth * 100.0
    assert np.mean(rel) < 0.05     # 噪声 0.03%
    assert np.max(rel) < 0.2


@pytest.mark.parametrize("first_frame", [0, 1, 17, 500, 1439])
def test_first_frame_never_changes_physical_angle(first_frame):
    fwd, _ = _scans()
    theta_full = scan_angles(fwd)
    theta, b, t = align_scan(fwd, first_frame=first_frame)
    expected = np.roll(theta_full, -first_frame)
    np.testing.assert_array_equal(theta, expected)
    np.testing.assert_array_equal(b, np.roll(fwd.brightness, -first_frame))


@pytest.mark.parametrize("first_frame", [0, 3, 251, 719, 1439])
def test_chart_identical_for_any_first_frame(first_frame):
    fwd, _ = _scans()
    m0, c0 = align_to_chart(fwd, n_bins=3600, first_frame=0)
    m1, c1 = align_to_chart(fwd, n_bins=3600, first_frame=first_frame)
    np.testing.assert_array_equal(c0, c1)
    np.testing.assert_allclose(np.nan_to_num(m0), np.nan_to_num(m1), rtol=0, atol=1e-12)


@pytest.mark.parametrize("first_frame", [0, 3, 251, 719, 1439])
def test_bright_zone_bin_fixed_under_first_frame_reselection(first_frame):
    fwd, _ = _scans()
    means, counts = align_to_chart(fwd, n_bins=3600, first_frame=first_frame)
    peak_bin = int(np.nanargmax(np.where(counts > 0, means, -np.inf)))
    peak_angle = (peak_bin + 0.5) * 0.1
    assert abs(peak_angle - 100.0) <= 0.2


def test_invalid_first_frame_rejected():
    fwd, _ = _scans()
    with pytest.raises(ValueError):
        align_scan(fwd, first_frame=fwd.n_frames)


def test_reverse_counts_decrease_but_angles_match():
    _, rev = _scans()
    assert np.all(np.diff(rev.count) < 0)          # 反转计数递减
    th = scan_angles(rev)
    truth = PROF(th)
    rel = np.abs(rev.brightness / (1 + fixtures.hysteresis_pct(th) / 100) - truth) / truth * 100
    assert np.mean(rel) < 0.05                     # 去掉回差后即真值轮廓
