"""内置测试记录：均匀反射片在 12 个等角停位上的正/反转读数。

每个停位正转、反转读出的相对差须控制在 0.4% 以内；
全部停位的均值作为整圈平均反射强度的等角独立测量参考。
"""
from __future__ import annotations

import json
from pathlib import Path

BUILTIN_STOPS_PATH = Path(__file__).resolve().parent / "data" / "builtin_stops.json"
STOP_TOL_PCT = 0.4


def load_builtin_stops(path: str | Path | None = None) -> dict:
    p = Path(path) if path else BUILTIN_STOPS_PATH
    return json.loads(p.read_text(encoding="utf-8"))


def validate_stops(record: dict, tol_pct: float = STOP_TOL_PCT) -> dict:
    stops = record["stops_deg"]
    fwd = record["forward"]
    rev = record["reverse"]
    if not (len(stops) == len(fwd) == len(rev)):
        raise ValueError("停位记录长度不一致")
    per_stop = []
    worst = 0.0
    for deg, f, r in zip(stops, fwd, rev):
        rel = abs(f - r) / ((f + r) * 0.5) * 100.0
        worst = max(worst, rel)
        per_stop.append({
            "deg": float(deg),
            "forward": float(f),
            "reverse": float(r),
            "rel_diff_pct": float(rel),
            "pass": bool(rel <= tol_pct),
        })
    return {
        "per_stop": per_stop,
        "n_stops": len(stops),
        "max_rel_diff_pct": float(worst),
        "tol_pct": tol_pct,
        "pass": bool(worst <= tol_pct),
    }


def reference_mean(record: dict) -> float:
    """等角独立测量参考均值：各停位正反转均值再平均。"""
    fwd = record["forward"]
    rev = record["reverse"]
    return float(sum((f + r) * 0.5 for f, r in zip(fwd, rev)) / len(fwd))
