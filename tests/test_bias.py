"""上架前扫描方向亮度偏移核查：同一块无角标对称片正/反各扫 100 次。

- 无系统偏移时，左右反射差均值必须在 ±0.5% 以内；
- 注入方向相关增益后必须判超差并禁止上架；
- 折叠网格与扫描方向、帧序无关。
"""
import numpy as np
import pytest

from angdisk.bias import (BIAS_TOL_PCT, binned_curve, bias_check,
                          direction_bias, synth_bias_batch, synth_bias_scan)


@pytest.fixture(scope="module")
def batch():
    return synth_bias_batch(n_runs=100)


def test_batch_has_100_runs_each_direction(batch):
    fwd, rev = batch
    assert len(fwd) == len(rev) == 100
    assert all(s.direction == +1 for s in fwd)
    assert all(s.direction == -1 for s in rev)
    # 无角标对称片：同一零位基准，与方向无关
    assert {s.zero_count for s in fwd + rev} == {fwd[0].zero_count}


def test_mean_left_right_diff_within_half_percent(batch):
    result = bias_check(*batch)
    assert result["n_runs_per_direction"] == 100
    assert abs(result["mean_bias_pct"]) <= 0.5
    assert result["pass"] is True
    # 只有噪声（0.03%）时均值差应远小于门槛
    assert abs(result["mean_bias_pct"]) < 0.05
    assert result["tol_pct"] == BIAS_TOL_PCT


def test_directional_gain_violation_blocks_shelving():
    fwd, rev = synth_bias_batch(n_runs=100, directional_gain_pct=0.8)
    result = bias_check(fwd, rev)
    assert result["pass"] is False
    assert abs(result["mean_bias_pct"]) > 0.5


def test_directional_gain_magnitude_recovered():
    """+0.3% 方向增益仍在门槛内，但均值应显著偏离零并保持符号。"""
    fwd, rev = synth_bias_batch(n_runs=100, directional_gain_pct=0.3)
    result = bias_check(fwd, rev)
    assert result["pass"] is True
    assert result["mean_bias_pct"] > 0.15


def test_per_run_series_length_and_finite(batch):
    stats = direction_bias(*batch)
    assert len(stats["per_run_bias_pct"]) == 100
    assert all(np.isfinite(stats["per_run_bias_pct"]))
    assert stats["max_abs_bias_pct"] >= abs(stats["mean_bias_pct"])


def test_binned_curve_independent_of_frame_order():
    s = synth_bias_scan(0, +1, noise_seed=123)
    grid_a = binned_curve(s)
    shuffled = Scan_like_reversed(s)
    grid_b = binned_curve(shuffled)
    np.testing.assert_allclose(grid_a, grid_b, rtol=0, atol=1e-12)


def Scan_like_reversed(scan):
    from angdisk.model import Scan
    return Scan(name=scan.name + "-rev-order", direction=scan.direction,
                pulses_per_rev=scan.pulses_per_rev, zero_count=scan.zero_count,
                t=scan.t[::-1].copy(), count=scan.count[::-1].copy(),
                brightness=scan.brightness[::-1].copy(), source=scan.source)


def test_bias_check_rejects_unequal_batch_sizes():
    fwd, rev = synth_bias_batch(n_runs=10)
    with pytest.raises(ValueError):
        bias_check(fwd, rev[:-1])
