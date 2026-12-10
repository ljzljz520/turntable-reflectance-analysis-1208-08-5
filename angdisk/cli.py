"""命令行：stops / synth / check / replay。"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from . import fixtures
from .bias import BIAS_TOL_PCT, bias_check, synth_bias_batch
from .dispatch import LATENCY_P95_LIMIT_MS, ShelfDispatcher, latency_benchmark
from .model import Scan
from .orientation import blind_trial
from .replay import replay as run_replay
from .report import build_report, write_html, write_json
from .stops import load_builtin_stops, reference_mean, validate_stops
from .warehouse import build_demo_scenario, check_in, reconcile


def _cmd_stops(args) -> int:
    record = load_builtin_stops(args.record)
    result = validate_stops(record)
    print(f"内置 12 停位记录：{record['reflector']}（容差 {result['tol_pct']}%）")
    for s in result["per_stop"]:
        mark = "合格" if s["pass"] else "超差"
        print(f"  {s['deg']:5.0f}°  正转 {s['forward']:.4f}  反转 {s['reverse']:.4f}  "
              f"相对差 {s['rel_diff_pct']:.4f}%  {mark}")
    print(f"最大相对差 {result['max_rel_diff_pct']:.4f}% ｜ 参考均值 {reference_mean(record):.5f} ｜ "
          f"{'通过' if result['pass'] else '未通过'}")
    return 0 if result["pass"] else 1


def _cmd_synth(args) -> int:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    scenario = args.scenario
    written = []

    if scenario in ("dot", "gap", "dense"):
        if scenario == "dot":
            rot = float(args.rotate)
            prof = fixtures.with_dot(fixtures.profile_base, 100.0 + rot)
            for name, d in (("forward", +1), ("reverse", -1)):
                th = fixtures.sweep_angles(40.0 if d > 0 else 310.0, 360.0, 1440, d)
                s = fixtures.synth_scan(name, d, th, prof, noise_seed=hash(name) % 1000)
                s.save(out / f"{name}.json")
                written.append(f"{name}.json")
            (out / "truth.json").write_text(json.dumps(
                {"dot_angle_deg": 100.0 + rot, "dot_height_pct": fixtures.DOT_HEIGHT_PCT},
                ensure_ascii=False, indent=2), encoding="utf-8")
            written.append("truth.json")
        elif scenario == "gap":
            s0 = fixtures.MAX_HYSTERESIS_DEG  # 起点旋到回差最大的方位
            peak_deg = (s0 - 10.0) % 360.0    # 窄峰落在正反转都未测到的区间
            prof = fixtures.with_dot(fixtures.profile_base, peak_deg, height_pct=4.0, sigma_deg=0.9)
            th_f = fixtures.sweep_angles(s0, 340.0, 1360, +1)
            th_r = s0 + 340.0 - fixtures.sweep_angles(0.0, 340.0, 1360, +1)
            for name, d, th in (("forward", +1, th_f), ("reverse", -1, th_r)):
                s = fixtures.synth_scan(name, d, th, prof, noise_seed=hash(name) % 1000)
                s.save(out / f"{name}.json")
                written.append(f"{name}.json")
            # 补测：稀疏但覆盖不可判段的独立角标圈
            grid = [a for a in np.arange(0.0, 360.0, 5.0)]
            lo, hi = (s0 - 25.0) % 360.0, (s0 + 5.0) % 360.0
            dense = [a for a in np.arange(0.0, 360.0, 0.5)
                     if (a - lo) % 360.0 <= (hi - lo) % 360.0]
            sup_theta = np.sort(np.concatenate([grid, dense]))
            sup = fixtures.synth_scan("supplement", +1, sup_theta, prof,
                                      apply_hysteresis=False, noise_seed=99,
                                      zero_count=fixtures.SUPP_ZERO_COUNT, source="supplement")
            sup.save(out / "supplement.json")
            written.append("supplement.json")
            (out / "truth.json").write_text(json.dumps(
                {"start_deg": s0, "peak_angle_deg": peak_deg, "peak_height_pct": 4.0},
                ensure_ascii=False, indent=2), encoding="utf-8")
            written.append("truth.json")
        else:  # dense
            prof = fixtures.with_spot(fixtures.profile_base, center_deg=10.0, height_pct=6.0, sigma_deg=2.0)
            base = fixtures.sweep_angles(0.0, 360.0, 1440, +1)
            dense_zone = np.linspace(5.0, 15.0, 400)   # 10° 附近加密 10 倍
            th = np.sort(np.concatenate([base, dense_zone]))
            s = fixtures.synth_scan("forward", +1, th, prof, noise_seed=7)
            s.save(out / "forward.json")
            th_r = fixtures.sweep_angles(0.0, 360.0, 1440, -1)
            sr = fixtures.synth_scan("reverse", -1, th_r, prof, noise_seed=8)
            sr.save(out / "reverse.json")
            written += ["forward.json", "reverse.json"]
    else:
        print(f"未知场景 {scenario}", file=sys.stderr)
        return 2
    print("已生成：" + ", ".join(written) + f"（目录 {out}）")
    return 0


def _cmd_check(args) -> int:
    scans = []
    first_frames = {}
    for path, ff in ((args.fwd, args.first_frame_fwd), (args.rev, args.first_frame_rev)):
        s = Scan.load(path)
        scans.append(s)
        first_frames[s.name] = ff
    for path in args.sup or []:
        s = Scan.load(path)
        scans.append(s)
        first_frames[s.name] = 0
    calib = json.loads(Path(args.calib).read_text(encoding="utf-8")) if args.calib else None
    if calib is not None and args.expect_dot_at is not None:
        calib["expected_angle_deg"] = float(args.expect_dot_at)

    report = build_report(scans, load_builtin_stops(), calib=calib, first_frames=first_frames)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    write_json(report, out / "report.json")
    write_html(report, scans, out / "report.html")

    m = report["full_circle_mean"]
    print(f"停位校验：最大相对差 {report['stops']['max_rel_diff_pct']:.4f}% "
          f"（容差 {report['stops']['tol_pct']}%） {'通过' if report['stops']['pass'] else '未通过'}")
    print(f"整圈均值 {m['weighted_mean']:.5f} vs 参考 {m['reference']:.5f}，"
          f"偏差 {m['deviation_pct']:+.4f}%（容差 {m['tol_pct']}%）"
          f"{'' if m['full_circle'] else '（部分圈，含不可判区间）'}")
    flagged = report["density_audit"]["flagged"]
    if flagged:
        print("加密段拉偏回查：" + "；".join(
            f"{s['range_deg'][0]:.0f}°..{s['range_deg'][1]:.0f}° 拉偏 {s['bias_pct']:+.3f}%"
            for s in flagged))
    for g in report["unjudgeable_ranges"]:
        print(f"不可判区间：{g['start_deg'] % 360:.2f}°..{g['end_deg'] % 360:.2f}° "
              f"（宽 {g['width_deg']:.2f}°）")
    for p in report["peaks"]:
        print(f"可签峰：{p['angle_deg']:.3f}° 增亮 {p['height_pct']:.3f}% 来源 {'、'.join(p['sources'])}")
    for p in report["interpolated_features"]:
        print(f"插值特征（不可签）：{p['angle_deg']:.3f}° {p['note']}")
    print(f"报告：{out / 'report.json'} ｜ {out / 'report.html'}")
    print("总结论：" + ("通过" if report["pass"] else "未通过"))
    return 0 if report["pass"] else 1


def _cmd_replay(args) -> int:
    r = run_replay(circles_per_dir=args.circles, duration_s=args.duration, fps=args.fps,
                   workers=args.workers)
    summary = {k: v for k, v in r.items() if k not in ("chart_means", "chart_counts")}
    print(json.dumps(summary, ensure_ascii=False, indent=2, default=float))
    print(f"双核回放 {r['circles_per_dir']} 圈/方向 ×2，{r['n_frames_total']} 帧 "
          f"（{r['duration_s']}s 采集量）对齐成图用时 {r['elapsed_s']*1000:.0f} ms "
          f"（限 1000 ms）｜ 反光亮区峰位 {r['peak_angle_deg']:.2f}° ｜ "
          f"首帧不变性 {'稳定' if all(v['stable'] for v in r['first_frame_invariance'].values()) else '异常'}")
    return 0 if r["elapsed_s"] < 1.0 else 1


def _cmd_bias(args) -> int:
    fwd, rev = synth_bias_batch(n_runs=args.runs,
                                directional_gain_pct=args.directional_gain)
    result = bias_check(fwd, rev, tol_pct=args.tol)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "bias_check.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"同块无角标对称片正/反方向各扫 {args.runs} 次："
          f"左右反射差均值 {result['mean_bias_pct']:+.4f}%，"
          f"标准差 {result['std_bias_pct']:.4f}%，"
          f"最大绝对 {result['max_abs_bias_pct']:.4f}%（容差 ±{args.tol}%）")
    print(f"结论：{'通过，可上架' if result['pass'] else '未通过，禁止上架'}")
    print(f"报告：{out / 'bias_check.json'}")
    return 0 if result["pass"] else 1


def _cmd_blind(args) -> int:
    trial = blind_trial(n=args.n)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "blind_trial.json").write_text(
        json.dumps(trial, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"盲样 {trial['n_samples']} 片：确认 {trial['n_confirmed']} 片，"
          f"待确认 {trial['n_pending']} 片；逐片与实摆照片吻合："
          f"{'全部吻合' if trial['all_match_photos'] else '存在不符'}")
    for c in trial["photo_checks"]:
        if not c["match"]:
            print(f"  不符：{c}")
    print(f"结论：{'通过' if trial['pass'] else '未通过'} ｜ 报告：{out / 'blind_trial.json'}")
    return 0 if trial["pass"] else 1


def _cmd_shelve(args) -> int:
    scenario = build_demo_scenario()
    receipts = []
    for req in scenario["requests"]:
        r = check_in(req["scan"], req["bracket"], req["cell_id"], scenario["cabinet"],
                     scenario["calib"], mirror=req["mirror"],
                     symmetric_unmarked=req["symmetric_unmarked"],
                     turntable_index_available=req["turntable_index_available"])
        receipts.append({"sample_id": r.sample_id, "receipt": r.to_dict()})
        mark = "签收" if r.signed else "拒收"
        print(f"[{mark}] {r.sample_id} -> {r.cell_id}（{r.bracket_id}）：{r.reason}")
    result = reconcile(receipts, scenario["old_records"], scenario["cabinet"])
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    payload = {"reconcile": result,
               "receipts": [item["receipt"] for item in receipts]}
    (out / "shelving.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"复核：实际可领上架件 {result['n_pickable']} 件，待确认/拒收 {result['n_blocked']} 件")
    for e in result["pickable"]:
        adj = "（柜位已调整）" if e["cell_adjusted"] else ""
        print(f"  可领 {e['sample_id']}：{e['old_cell_id']} -> {e['current_cell_id']}{adj}")
    print(f"报告：{out / 'shelving.json'}")
    return 0


def _cmd_dispatch(args) -> int:
    scenario = build_demo_scenario()
    sample_ids = [req["scan"].name for req in scenario["requests"]]
    manifest = {req["scan"].name: req["cell_id"] for req in scenario["requests"]}
    dispatcher = ShelfDispatcher(scenario["cabinet"], manifest)
    forward = dispatcher.run_parallel(sample_ids, workers=args.workers)
    reverse = ShelfDispatcher(type(scenario["cabinet"])(scenario["cabinet"].cells),
                              manifest).run_parallel(list(reversed(sample_ids)),
                                                     workers=args.workers)
    order_independent = (
        {e.sample_id: e.cell_id for e in forward}
        == {e.sample_id: e.cell_id for e in reverse} == manifest)
    stats = latency_benchmark(sample_ids,
                              type(scenario["cabinet"])(scenario["cabinet"].cells),
                              manifest, workers=args.workers, rounds=args.rounds)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "dispatch.json").write_text(
        json.dumps({"latency": stats, "order_independent": order_independent,
                    "assignment": manifest}, ensure_ascii=False, indent=2),
        encoding="utf-8")
    print(f"{args.workers} 人并行确认 {len(sample_ids)} 片："
          f"反转次序同片同柜：{'是' if order_independent else '否'}")
    print(f"延迟 P50 {stats['p50_ms']:.3f} ms ｜ P95 {stats['p95_ms']:.3f} ms "
          f"（限 {LATENCY_P95_LIMIT_MS:.0f} ms）｜ P99 {stats['p99_ms']:.3f} ms ｜ "
          f"最大 {stats['max_ms']:.3f} ms")
    print(f"结论：{'通过' if stats['pass'] and order_independent else '未通过'}"
          f" ｜ 报告：{out / 'dispatch.json'}")
    return 0 if stats["pass"] and order_independent else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="angdisk", description="转台反射片角度读数盘")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("stops", help="校验内置 12 停位记录")
    p.add_argument("--record", default=None, help="停位记录 JSON（默认内置）")
    p.set_defaults(fn=_cmd_stops)

    p = sub.add_parser("synth", help="生成标准场景数据")
    p.add_argument("--scenario", choices=["dot", "gap", "dense"], default="gap")
    p.add_argument("--out", default="angdisk_data")
    p.add_argument("--rotate", default="0", help="dot 场景：实物整体旋转角度")
    p.set_defaults(fn=_cmd_synth)

    p = sub.add_parser("check", help="加载正/反转扫描并出校验单据")
    p.add_argument("--fwd", required=True)
    p.add_argument("--rev", required=True)
    p.add_argument("--sup", action="append", help="补测扫描（可多次）")
    p.add_argument("--first-frame-fwd", type=int, default=0)
    p.add_argument("--first-frame-rev", type=int, default=0)
    p.add_argument("--calib", default=None, help="反光点标定 JSON")
    p.add_argument("--expect-dot-at", type=float, default=None, help="反光点期望物理角")
    p.add_argument("--out", default="angdisk_report")
    p.set_defaults(fn=_cmd_check)

    p = sub.add_parser("replay", help="双核回放基准（100 圈/方向，90s 采集量 < 1s）")
    p.add_argument("--circles", type=int, default=100)
    p.add_argument("--duration", type=float, default=90.0)
    p.add_argument("--fps", type=float, default=1000.0)
    p.add_argument("--workers", type=int, default=2)
    p.set_defaults(fn=_cmd_replay)

    p = sub.add_parser("bias", help="扫描方向亮度偏移核查（同片正反各 100 次，均值 ±0.5%）")
    p.add_argument("--runs", type=int, default=100)
    p.add_argument("--tol", type=float, default=BIAS_TOL_PCT)
    p.add_argument("--directional-gain", type=float, default=0.0,
                   help="注入方向相关系统增益偏移 %%（演示超差用）")
    p.add_argument("--out", default="angdisk_bias")
    p.set_defaults(fn=_cmd_bias)

    p = sub.add_parser("blind", help="盲样朝向逐片核对实摆照片（默认 30 片）")
    p.add_argument("--n", type=int, default=30)
    p.add_argument("--out", default="angdisk_blind")
    p.set_defaults(fn=_cmd_blind)

    p = sub.add_parser("shelve", help="缺角标+倒置支架现场签收并复核实际可领上架件")
    p.add_argument("--out", default="angdisk_shelving")
    p.set_defaults(fn=_cmd_shelve)

    p = sub.add_parser("dispatch", help="4 人并行领架：次序无关 + P95 延迟基准")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--rounds", type=int, default=20)
    p.add_argument("--out", default="angdisk_dispatch")
    p.set_defaults(fn=_cmd_dispatch)

    args = ap.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    raise SystemExit(main())
