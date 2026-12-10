"""校验单据：汇总对齐、停位、整圈均值、密度审计、回差、不可判区间与峰位溯源。

产出 report.json（机器可核）与 report.html（界面：对齐曲线图 + 不可判区间 + 表格）。
判别纪律：可签峰只来自实测样本；不可判区间内的插值特征单列且 measured=False。
"""
from __future__ import annotations

import html
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from . import __version__
from .align import (DEFAULT_MIN_GAP_DEG, align_to_chart, hysteresis_curve,
                    range_width, scan_angles, unjudgeable_ranges)
from .average import mean_check, naive_mean, segment_audit
from .model import Scan
from .peaks import calibration_check, classify_candidate, find_peaks, merge_peaks
from .stops import reference_mean, validate_stops

MEAN_TOL_PCT = 0.4
PEAK_MIN_HEIGHT_PCT = 1.0
CHART_BINS = 720


def _first_frame_invariance(scan: Scan, n_bins: int = 3600) -> dict:
    n = scan.n_frames
    probes = sorted({0, n // 4, n // 2, (3 * n) // 4, n - 1})
    ref = None
    stable = True
    for k in probes:
        means, counts = align_to_chart(scan, n_bins=n_bins, first_frame=k)
        key = (counts, np.where(counts > 0, means, -1.0))
        if ref is None:
            ref = key
        else:
            stable = stable and bool(np.array_equal(key[0], ref[0]) and
                                     np.allclose(key[1], ref[1], rtol=0, atol=1e-12))
    return {"probes": probes, "stable": stable}


def build_report(scans: list[Scan], stops_record: dict, calib: dict | None = None,
                 first_frames: dict[str, int] | None = None,
                 min_gap_deg: float = DEFAULT_MIN_GAP_DEG,
                 mean_tol_pct: float = MEAN_TOL_PCT) -> dict:
    first_frames = first_frames or {}
    measured_scans = [s for s in scans if s.measured]
    reconstructed = [s for s in scans if not s.measured]

    # 1) 内置 12 停位校验
    stops_chk = validate_stops(stops_record)
    ref = reference_mean(stops_record)

    # 2) 合并全部实测来源的物理角（首帧无关），计算整圈均值与密度审计
    all_theta = np.concatenate([scan_angles(s) for s in measured_scans])
    all_b = np.concatenate([s.brightness for s in measured_scans])
    mean_chk = mean_check(all_theta, all_b, ref, tol_pct=mean_tol_pct, min_gap_deg=min_gap_deg)
    audit = segment_audit(all_theta, all_b, min_gap_deg=min_gap_deg)

    # 3) 回差（正/反转都在场时）
    hysteresis = None
    fwd = next((s for s in measured_scans if s.direction > 0), None)
    rev = next((s for s in measured_scans if s.direction < 0), None)
    if fwd is not None and rev is not None:
        _, _, max_at, max_abs = hysteresis_curve(fwd, rev)
        hysteresis = {"max_abs_pct": max_abs, "at_deg": max_at}

    # 4) 不可判区间（所有实测来源都未测到的方向；插值/重建曲线不算覆盖）
    gaps = unjudgeable_ranges(measured_scans, min_gap_deg=min_gap_deg)
    unjudgeable = [{"start_deg": round(a, 4), "end_deg": round(b, 4),
                    "width_deg": round(range_width((a, b)), 4),
                    "reason": "所有实测扫描来源均未覆盖该方向区间"}
                   for a, b in gaps]

    # 5) 峰：实测来源在实测样本上检出 -> 合并 -> 判别可签性；
    #    插值/重建曲线上的特征一律列入 interpolated_features，不可签
    per_source_peaks = []
    for s in measured_scans:
        per_source_peaks += find_peaks(scan_angles(s), s.brightness, source=s.source,
                                       min_height_pct=PEAK_MIN_HEIGHT_PCT, min_gap_deg=min_gap_deg)
    interpolated = []
    for s in reconstructed:
        for p in find_peaks(scan_angles(s), s.brightness, source=s.source,
                            min_height_pct=PEAK_MIN_HEIGHT_PCT, min_gap_deg=min_gap_deg):
            p.measured = False
            p.signable = False
            p.note = "来自插值/重建曲线，非实测样本，不得当作实测峰"
            interpolated.append(p.to_dict())
    for p in per_source_peaks:
        ok, reason = classify_candidate(p.angle_deg, gaps)
        p.measured = ok
        p.signable = ok
        if not ok:
            p.note = reason
    measured_peaks = [p for p in per_source_peaks if p.measured]
    for p in per_source_peaks:
        if not p.measured:
            interpolated.append(p.to_dict())
    merged = merge_peaks(measured_peaks)

    # 6) 反光点标定（提供 calib 时：取增亮最高的可签峰核对）
    dot_section = None
    if calib is not None and merged:
        tallest = max(merged, key=lambda m: m["height_pct"])
        chk = calibration_check(tallest["height_pct"], calib)
        expected = calib.get("expected_angle_deg")
        angle_err = None
        if expected is not None:
            angle_err = (tallest["angle_deg"] - expected + 180.0) % 360.0 - 180.0
            chk["expected_angle_deg"] = float(expected)
            chk["angle_error_deg"] = float(angle_err)
            chk["angle_within_tol"] = bool(abs(angle_err) <= calib.get("peak_angle_tol_deg", 1.0))
        dot_section = {"peak_angle_deg": tallest["angle_deg"], **chk}

    # 7) 首帧不变性自检（每个来源）
    invariance = {s.name: _first_frame_invariance(s) for s in scans}

    report = {
        "tool": "angdisk",
        "version": __version__,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "inputs": {
            "sources": [{"name": s.name, "source": s.source, "direction": s.direction,
                         "frames": s.n_frames, "measured": s.measured,
                         "first_frame": int(first_frames.get(s.name, 0)),
                         "zero_count": s.zero_count,
                         "pulses_per_rev": s.pulses_per_rev} for s in scans],
        },
        "angle_alignment": {
            "method": "物理角 = (count - zero_count) * 360/PPR mod 360；映射只依赖现场角标，与首帧无关",
            "first_frame_invariance": invariance,
        },
        "stops": stops_chk,
        "full_circle_mean": {**mean_chk,
                             "naive_mean": float(naive_mean(all_b)),
                             "naive_deviation_pct": float((naive_mean(all_b) - ref) / ref * 100.0)},
        "density_audit": {
            "naive_pull_pct": audit["naive_pull_pct"],
            "flagged": audit["flagged"],
            "segments": audit["segments"],
        },
        "hysteresis": hysteresis,
        "unjudgeable_ranges": unjudgeable,
        "peaks": merged,
        "interpolated_features": interpolated,
        "dot_calibration": dot_section,
    }

    checks = {
        "stops_pass": stops_chk["pass"],
        "mean_pass": mean_chk["pass"] if mean_chk["full_circle"] else None,
        "no_signable_peak_in_unjudgeable": all(
            p["signable"] for p in merged),
        "first_frame_invariant": all(v["stable"] for v in invariance.values()),
    }
    if dot_section is not None:
        checks["dot_brightening_in_range"] = dot_section["within_range"]
        if "angle_within_tol" in dot_section:
            checks["dot_angle_within_tol"] = dot_section["angle_within_tol"]
    report["checks"] = checks
    report["complete"] = not unjudgeable
    # pass 只统计可判定的校验项；full_circle 与否体现在 complete 上
    report["pass"] = all(v for v in checks.values() if v is not None)
    return report


def write_json(report: dict, path: str | Path) -> None:
    Path(path).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")


# ---------------- HTML 界面 ----------------

_COLORS = ["#1565c0", "#c62828", "#2e7d32", "#6a1b9a", "#ef6c00"]


def _svg_chart(scans: list[Scan], gaps, peaks, width=1000, height=380):
    ml, mr, mt, mb = 48, 16, 16, 34
    pw, ph = width - ml - mr, height - mt - mb

    def X(a):
        return ml + (a % 360.0) / 360.0 * pw

    curves = []
    all_vals = []
    for s in scans:
        means, counts = align_to_chart(s, n_bins=CHART_BINS)
        curves.append((s, means, counts))
        all_vals += [float(x) for x in means[counts > 0]]
    if not all_vals:
        return ""
    lo, hi = min(all_vals), max(all_vals)
    pad = max((hi - lo) * 0.15, 1e-6)
    lo, hi = lo - pad, hi + pad

    def Y(v):
        return mt + ph - (v - lo) / (hi - lo) * ph

    parts = [f'<svg viewBox="0 0 {width} {height}" xmlns="http://www.w3.org/2000/svg" '
             f'style="background:#fff;border:1px solid #ccc;max-width:100%">']
    # 网格与角度刻度
    for a in range(0, 361, 30):
        x = X(a)
        parts.append(f'<line x1="{x:.1f}" y1="{mt}" x2="{x:.1f}" y2="{mt+ph}" stroke="#eee"/>')
        parts.append(f'<text x="{x:.1f}" y="{height-14}" font-size="11" text-anchor="middle" fill="#555">{a}°</text>')
    # 不可判区间阴影（跨 0° 的区间拆两段）
    for (a, b) in gaps:
        segs = [(a, min(b, 360.0))] if b <= 360 else [(a, 360.0), (0.0, b - 360.0)]
        for (s0, s1) in segs:
            x0, x1 = X(s0), ml + s1 / 360.0 * pw
            parts.append(f'<rect x="{x0:.1f}" y="{mt}" width="{max(x1-x0,0.5):.1f}" height="{ph}" '
                         f'fill="#9e9e9e" fill-opacity="0.30"/>')
        mid = (a + range_width((a, b)) / 2) % 360.0
        parts.append(f'<text x="{X(mid):.1f}" y="{mt+14}" font-size="11" text-anchor="middle" '
                     f'fill="#616161">不可判 {a % 360:.1f}°..{b % 360:.1f}°</text>')
    # 各来源对齐曲线（分箱均值；无样本的弧段断开，绝不跨不可判区间连线）
    for i, (s, means, counts) in enumerate(curves):
        color = _COLORS[i % len(_COLORS)]
        run: list[str] = []
        runs: list[list[str]] = []
        for k in range(CHART_BINS):
            if counts[k] > 0:
                run.append(f"{X((k+0.5)*360.0/CHART_BINS):.1f},{Y(float(means[k])):.1f}")
            elif run:
                runs.append(run)
                run = []
        if run:
            runs.append(run)
        for pts in runs:
            if len(pts) >= 2:
                dash = ' stroke-dasharray="5 4"' if not s.measured else ""
                parts.append(f'<polyline points="{" ".join(pts)}" fill="none" '
                             f'stroke="{color}" stroke-width="1.2"{dash}/>')
        tag = "正转" if s.direction > 0 else "反转"
        if not s.measured:
            tag += "·插值"
        parts.append(f'<text x="{ml+8}" y="{mt+16+i*16}" font-size="12" fill="{color}">'
                     f'{html.escape(s.source)}（{tag}）</text>')
    # 可签峰标记
    for p in peaks:
        x = X(p["angle_deg"])
        parts.append(f'<path d="M {x:.1f} {mt+ph+2} l -5 9 l 10 0 z" fill="#2e7d32"/>')
        parts.append(f'<text x="{x:.1f}" y="{mt+ph+30}" font-size="10" text-anchor="middle" '
                     f'fill="#2e7d32">{p["angle_deg"]:.2f}°</text>')
    parts.append(f'<text x="{ml}" y="{mt+ph+22}" font-size="10" fill="#888">物理角度（°）</text>')
    parts.append("</svg>")
    return "".join(parts)


def _table(headers, rows, row_class=None):
    out = ["<table><thead><tr>" + "".join(f"<th>{html.escape(str(h))}</th>" for h in headers)
           + "</tr></thead><tbody>"]
    for r in rows:
        cls = f' class="{row_class(r)}"' if row_class else ""
        out.append(f"<tr{cls}>" + "".join(f"<td>{html.escape(str(c))}</td>" for c in r) + "</tr>")
    out.append("</tbody></table>")
    return "".join(out)


def write_html(report: dict, scans: list[Scan], path: str | Path) -> None:
    gaps = [(g["start_deg"], g["end_deg"]) for g in report["unjudgeable_ranges"]]
    svg = _svg_chart(scans, gaps, report["peaks"])

    stops_rows = [[f'{s["deg"]:.0f}', f'{s["forward"]:.4f}', f'{s["reverse"]:.4f}',
                   f'{s["rel_diff_pct"]:.4f}', "合格" if s["pass"] else "超差"]
                  for s in report["stops"]["per_stop"]]
    m = report["full_circle_mean"]
    mean_rows = [
        ["角度加权整圈均值", f'{m["weighted_mean"]:.5f}'],
        ["等角独立测量参考", f'{m["reference"]:.5f}'],
        ["偏差", f'{m["deviation_pct"]:+.4f}%（容差 {m["tol_pct"]}%）'],
        ["朴素均值（对照）", f'{m["naive_mean"]:.5f}（偏差 {m["naive_deviation_pct"]:+.4f}%）'],
        ["覆盖", f'{m["covered_deg"]:.1f}° / 360°' + ("" if m["full_circle"] else "（部分圈，含不可判区间）")],
    ]
    audit_rows = [[f'{s["range_deg"][0]:.0f}..{s["range_deg"][1]:.0f}',
                   s["samples"], f'{s["density_ratio"]:.2f}',
                   f'{s["proper_weight_pct"]:.2f}', f'{s["naive_weight_pct"]:.2f}',
                   f'{s["bias_pct"]:+.4f}']
                  for s in report["density_audit"]["segments"] if s["samples"] > 0]
    peak_rows = [[f'{p["angle_deg"]:.3f}', f'{p["height_pct"]:.3f}', f'{p["value"]:.4f}',
                  "、".join(p["sources"]), "可签" if p["signable"] else "不可签"]
                 for p in report["peaks"]]
    interp_rows = [[f'{p["angle_deg"]:.3f}', f'{p["height_pct"]:.3f}', p["source"],
                    "插值特征（非实测，不可签）", p.get("note", "")]
                   for p in report["interpolated_features"]]
    gap_rows = [[f'{g["start_deg"] % 360:.3f}', f'{g["end_deg"] % 360:.3f}', f'{g["width_deg"]:.3f}', g["reason"]]
                for g in report["unjudgeable_ranges"]]
    h = report.get("hysteresis")
    hyst_txt = (f'最大回差 {h["max_abs_pct"]:.4f}% @ {h["at_deg"]:.1f}°' if h else "（单一方向，未评估）")
    dot = report.get("dot_calibration")
    dot_txt = ""
    if dot:
        dot_txt = (f'<p>反光点：峰位 {dot["peak_angle_deg"]:.3f}°，局部增亮 {dot["estimated_pct"]:.3f}% '
                   f'（标定范围 {dot["range_pct"][0]}..{dot["range_pct"][1]}%，'
                   f'{"合格" if dot["within_range"] else "超差"}）</p>')

    flagged = report["density_audit"]["flagged"]
    flagged_txt = ("；".join(f'{s["range_deg"][0]:.0f}°..{s["range_deg"][1]:.0f}°'
                             f'（密度×{s["density_ratio"]:.1f}，拉偏 {s["bias_pct"]:+.3f}%）'
                             for s in flagged)
                   if flagged else "无")

    doc = f"""<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8"><title>转台反射片角度读数盘 · 校验单据</title>
<style>
body{{font-family:system-ui,"PingFang SC","Microsoft YaHei",sans-serif;margin:24px;color:#222}}
h1{{font-size:20px}} h2{{font-size:15px;margin-top:28px}}
table{{border-collapse:collapse;font-size:12px}}
th,td{{border:1px solid #bbb;padding:3px 8px;text-align:right}}
th{{background:#f0f0f0}}
tr.bad td{{background:#fdecea}} tr.flag td{{background:#fff8e1}}
.verdict{{font-weight:700;color:{'#2e7d32' if report['pass'] else '#c62828'}}}
</style></head><body>
<h1>转台反射片角度读数盘 · 校验单据</h1>
<p>生成时间 {html.escape(report['generated_at'])} ｜ 工具 angdisk {report['version']} ｜
结论：<span class="verdict">{'通过' if report['pass'] else '未通过'}</span>
{'（存在不可判区间，单据不完整）' if not report['complete'] else ''}</p>
<p>{html.escape(report['angle_alignment']['method'])}</p>
<h2>正/反转对齐曲线（物理角度轴）</h2>
{svg}
<h2>不可判方向范围（所有来源均未测到，插值特征不得当作实测峰）</h2>
{_table(['起点°','终点°','宽度°','说明'], gap_rows) if gap_rows else '<p>无不可判区间，整圈覆盖。</p>'}
<h2>可签峰位（实测，可核回实物）</h2>
{_table(['峰位°','局部增亮%','峰值','扫描来源','签署'], peak_rows) if peak_rows else '<p>未检出实测峰。</p>'}
<h2>插值特征（不可签，禁止当作实测峰）</h2>
{_table(['角度°','增亮%','来源曲线','判定','说明'], interp_rows) if interp_rows else '<p>无。</p>'}
<h2>12 等角停位正/反转校验（容差 {report['stops']['tol_pct']}%）</h2>
{_table(['停位°','正转','反转','相对差%','判定'], stops_rows, lambda r: 'bad' if r[4]=='超差' else '')}
<p>最大相对差 {report['stops']['max_rel_diff_pct']:.4f}% ｜ 回差：{html.escape(hyst_txt)}</p>
<h2>整圈平均反射强度</h2>
{_table(['项目','值'], mean_rows)}
<h2>采样密度审计（哪一段加密扫描曾经把整圈均值拉偏）</h2>
<p>朴素均值相对角度加权均值的拉偏：{report['density_audit']['naive_pull_pct']:+.4f}%；被标记的加密段：{html.escape(flagged_txt)}</p>
{_table(['区段°','样本数','密度比','角度权重%','朴素权重%','拉偏贡献%'], audit_rows,
        lambda r: 'flag' if abs(float(r[5])) >= 0.05 and float(r[2]) >= 3 else '')}
{dot_txt}
</body></html>"""
    Path(path).write_text(doc, encoding="utf-8")
