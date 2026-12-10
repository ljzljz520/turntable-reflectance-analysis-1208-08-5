"""双核回放：每方向 100 圈、90s 采集量对齐成图 < 1s；首帧重选亮区不移动。"""
import numpy as np
import pytest

from angdisk.align import align_to_chart
from angdisk.replay import replay, synth_replay_scan

DOT_ANGLE = 200.0


@pytest.fixture(scope="module")
def replay_result():
    return replay(circles_per_dir=100, duration_s=90.0, fps=1000.0,
                  n_bins=3600, workers=2, dot_angle_deg=DOT_ANGLE)


def test_replay_under_one_second(replay_result):
    assert replay_result["elapsed_s"] < 1.0, f"回放对齐用时 {replay_result['elapsed_s']:.3f}s"


def test_replay_data_volume(replay_result):
    assert replay_result["circles_per_dir"] == 100
    assert replay_result["n_frames_total"] == 2 * 100 * 900   # 90s × 1000fps × 2 方向
    assert replay_result["workers"] == 2


def test_bright_zone_peak_at_physical_angle(replay_result):
    peak = replay_result["peak_angle_deg"]
    err = (peak - DOT_ANGLE + 180.0) % 360.0 - 180.0
    assert abs(err) <= 1.0


def test_first_frame_invariance_selfcheck(replay_result):
    inv = replay_result["first_frame_invariance"]
    assert all(v["stable"] for v in inv.values())


@pytest.mark.parametrize("first_frame", [0, 1, 12345, 45678, 89999])
def test_bright_zone_fixed_under_first_frame_reselection(first_frame):
    scan = synth_replay_scan(+1, circles=100, duration_s=90.0, fps=1000.0,
                             dot_angle_deg=DOT_ANGLE, noise_seed=11)
    means, counts = align_to_chart(scan, n_bins=3600, first_frame=first_frame)
    peak_bin = int(np.nanargmax(np.where(counts > 0, means, -np.inf)))
    peak_angle = (peak_bin + 0.5) * 0.1
    err = (peak_angle - DOT_ANGLE + 180.0) % 360.0 - 180.0
    assert abs(err) <= 0.2, f"首帧 {first_frame} 时亮区漂到 {peak_angle}°"


@pytest.mark.parametrize("first_frame", [0, 777, 54321])
def test_chart_bit_identical_under_first_frame_reselection(first_frame):
    scan = synth_replay_scan(-1, circles=100, duration_s=90.0, fps=1000.0,
                             dot_angle_deg=DOT_ANGLE, noise_seed=22)
    m0, c0 = align_to_chart(scan, n_bins=3600, first_frame=0)
    m1, c1 = align_to_chart(scan, n_bins=3600, first_frame=first_frame)
    np.testing.assert_array_equal(c0, c1)
    np.testing.assert_allclose(np.nan_to_num(m0), np.nan_to_num(m1), rtol=0, atol=1e-12)
