"""校验单据：JSON 字段、判别纪律、HTML 界面元素。"""
import json

import numpy as np

from angdisk import fixtures
from angdisk.align import scan_angles
from angdisk.report import build_report, write_html, write_json
from angdisk.stops import load_builtin_stops


def _dot_scans():
    prof = fixtures.with_dot(fixtures.profile_base, 100.0)
    th_f = fixtures.sweep_angles(40.0, 360.0, 1440, +1)
    th_r = fixtures.sweep_angles(310.0, 360.0, 1440, -1)
    return [fixtures.synth_scan("forward", +1, th_f, prof, noise_seed=51),
            fixtures.synth_scan("reverse", -1, th_r, prof, noise_seed=52)]


def test_report_dot_scenario_full_pass(tmp_path):
    calib = fixtures.dot_calibration()
    calib["expected_angle_deg"] = 100.0
    scans = _dot_scans()
    report = build_report(scans, load_builtin_stops(), calib=calib,
                          first_frames={"forward": 100, "reverse": 700})
    assert report["pass"] is True
    assert report["complete"] is True
    assert report["checks"]["stops_pass"]
    assert report["checks"]["mean_pass"]
    assert report["checks"]["first_frame_invariant"]
    assert report["checks"]["dot_brightening_in_range"]
    assert report["checks"]["dot_angle_within_tol"]
    dot = report["dot_calibration"]
    assert abs(dot["angle_error_deg"]) <= 1.0
    assert dot["range_pct"] == [5.2, 6.8]

    write_json(report, tmp_path / "report.json")
    loaded = json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))
    assert loaded["pass"] is True

    write_html(report, scans, tmp_path / "report.html")
    html_txt = (tmp_path / "report.html").read_text(encoding="utf-8")
    assert "校验单据" in html_txt
    assert "可签峰" in html_txt
    assert "100." in html_txt                      # 峰位标注


def test_report_records_first_frame_choice():
    scans = _dot_scans()
    report = build_report(scans, load_builtin_stops(),
                          first_frames={"forward": 5, "reverse": 9})
    ff = {s["name"]: s["first_frame"] for s in report["inputs"]["sources"]}
    assert ff == {"forward": 5, "reverse": 9}
    inv = report["angle_alignment"]["first_frame_invariance"]
    assert all(v["stable"] for v in inv.values())


def test_html_marks_unjudgeable_ranges(tmp_path):
    start = fixtures.MAX_HYSTERESIS_DEG
    prof = fixtures.profile_base
    th_f = fixtures.sweep_angles(start, 340.0, 1360, +1)
    th_r = start + 340.0 - fixtures.sweep_angles(0.0, 340.0, 1360, +1)
    scans = [fixtures.synth_scan("forward", +1, th_f, prof, noise_seed=61),
             fixtures.synth_scan("reverse", -1, th_r, prof, noise_seed=62)]
    report = build_report(scans, load_builtin_stops())
    assert report["complete"] is False
    write_html(report, scans, tmp_path / "report.html")
    html_txt = (tmp_path / "report.html").read_text(encoding="utf-8")
    assert "不可判" in html_txt
    g = report["unjudgeable_ranges"][0]
    assert f"{g['start_deg'] % 360:.1f}" in html_txt


def test_report_json_schema_keys():
    scans = _dot_scans()
    report = build_report(scans, load_builtin_stops(), calib=fixtures.dot_calibration())
    for key in ("tool", "version", "generated_at", "inputs", "angle_alignment",
                "stops", "full_circle_mean", "density_audit", "hysteresis",
                "unjudgeable_ranges", "peaks", "interpolated_features",
                "dot_calibration", "checks", "complete", "pass"):
        assert key in report, key
    assert report["hysteresis"]["max_abs_pct"] < 0.4
