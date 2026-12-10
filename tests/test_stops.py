"""内置 12 停位记录：每个停位正/反转相对差 <= 0.4%。"""
from angdisk.stops import load_builtin_stops, reference_mean, validate_stops


def test_builtin_record_has_12_equal_angle_stops():
    rec = load_builtin_stops()
    stops = rec["stops_deg"]
    assert len(stops) == 12
    gaps = [stops[(i + 1) % 12] - stops[i] for i in range(11)]
    assert all(abs(g - 30.0) < 1e-9 for g in gaps)


def test_each_stop_fwd_rev_within_tolerance():
    rec = load_builtin_stops()
    result = validate_stops(rec)
    assert result["pass"]
    assert result["max_rel_diff_pct"] <= 0.4
    for s in result["per_stop"]:
        assert s["rel_diff_pct"] <= 0.4, f"停位 {s['deg']}° 正反转差 {s['rel_diff_pct']:.4f}% 超差"


def test_reference_mean_near_nominal():
    rec = load_builtin_stops()
    assert abs(reference_mean(rec) - 100.0) < 0.2


def test_validator_catches_out_of_tolerance():
    rec = load_builtin_stops()
    rec["reverse"][3] *= 1.01   # 人为制造 1% 偏差
    result = validate_stops(rec)
    assert not result["pass"]
    assert not result["per_stop"][3]["pass"]
