"""CLI 冒烟：synth -> check -> replay。"""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run_cli(*args, cwd=ROOT):
    return subprocess.run([sys.executable, "-m", "angdisk", *args],
                          capture_output=True, text=True, cwd=ROOT, timeout=120)


def test_cli_stops():
    r = run_cli("stops")
    assert r.returncode == 0
    assert "通过" in r.stdout


def test_cli_gap_scenario_end_to_end(tmp_path):
    data = tmp_path / "data"
    out = tmp_path / "report"
    r = run_cli("synth", "--scenario", "gap", "--out", str(data))
    assert r.returncode == 0, r.stderr
    r = run_cli("check", "--fwd", str(data / "forward.json"),
                "--rev", str(data / "reverse.json"),
                "--sup", str(data / "supplement.json"),
                "--first-frame-fwd", "123", "--first-frame-rev", "456",
                "--out", str(out))
    assert r.returncode == 0, r.stdout + r.stderr
    report = json.loads((out / "report.json").read_text(encoding="utf-8"))
    assert report["pass"] is True
    assert report["complete"] is True
    truth = json.loads((data / "truth.json").read_text(encoding="utf-8"))
    peak = report["peaks"][0]
    assert abs((peak["angle_deg"] - truth["peak_angle_deg"] + 180) % 360 - 180) <= 1.0
    assert peak["sources"] == ["supplement"]
    html_txt = (out / "report.html").read_text(encoding="utf-8")
    assert "校验单据" in html_txt


def test_cli_gap_without_supplement_incomplete(tmp_path):
    data = tmp_path / "data"
    out = tmp_path / "report"
    run_cli("synth", "--scenario", "gap", "--out", str(data))
    r = run_cli("check", "--fwd", str(data / "forward.json"),
                "--rev", str(data / "reverse.json"), "--out", str(out))
    assert r.returncode == 0     # 已跑检查均通过，但单据不完整
    report = json.loads((out / "report.json").read_text(encoding="utf-8"))
    assert report["complete"] is False
    assert len(report["unjudgeable_ranges"]) == 1
    assert report["checks"]["mean_pass"] is None


def test_cli_dot_scenario_with_calibration(tmp_path):
    data = tmp_path / "data"
    out = tmp_path / "report"
    run_cli("synth", "--scenario", "dot", "--out", str(data), "--rotate", "37")
    calib = Path(ROOT / "angdisk" / "data" / "calibration.json")
    r = run_cli("check", "--fwd", str(data / "forward.json"),
                "--rev", str(data / "reverse.json"),
                "--calib", str(calib), "--expect-dot-at", "137",
                "--out", str(out))
    assert r.returncode == 0, r.stdout + r.stderr
    report = json.loads((out / "report.json").read_text(encoding="utf-8"))
    assert report["checks"]["dot_brightening_in_range"]
    assert report["checks"]["dot_angle_within_tol"]


def test_cli_dense_scenario_mean_and_audit(tmp_path):
    data = tmp_path / "data"
    out = tmp_path / "report"
    run_cli("synth", "--scenario", "dense", "--out", str(data))
    r = run_cli("check", "--fwd", str(data / "forward.json"),
                "--rev", str(data / "reverse.json"), "--out", str(out))
    assert r.returncode == 0, r.stdout + r.stderr
    report = json.loads((out / "report.json").read_text(encoding="utf-8"))
    assert abs(report["full_circle_mean"]["deviation_pct"]) < 0.4
    flagged = report["density_audit"]["flagged"]
    assert flagged
    assert any(s["range_deg"][0] in (0.0, 10.0) for s in flagged)


def test_cli_replay():
    r = run_cli("replay", "--circles", "100", "--duration", "90", "--workers", "2")
    assert r.returncode == 0, r.stdout + r.stderr
    assert "首帧不变性 稳定" in r.stdout
