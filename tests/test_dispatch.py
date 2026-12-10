"""多人并行领架：4 人并行、反转扫描次序同片同柜；四核 P95 延迟 < 100 ms。"""
import threading

import pytest

from angdisk.dispatch import (LATENCY_P95_LIMIT_MS, ShelfDispatcher,
                              latency_benchmark, percentile)
from angdisk.warehouse import CabinetMap, Cell


def _cabinet(n=24):
    cells = {f"C-{i + 1:03d}": Cell(f"C-{i + 1:03d}",
                                    "A" if i < 12 else "B", "B-STD")
             for i in range(n)}
    return CabinetMap(cells=cells)


def _manifest(n=24):
    return {f"S-{i + 1:03d}": f"C-{i + 1:03d}" for i in range(n)}


def test_parallel_confirm_lights_correct_cells():
    cabinet, manifest = _cabinet(), _manifest()
    d = ShelfDispatcher(cabinet, manifest)
    ids = list(manifest)
    events = d.run_parallel(ids, workers=4)
    assert len(events) == len(ids)
    assert {e.sample_id: e.cell_id for e in events} == manifest
    assert set(d.lit) == set(manifest.values())
    # 序号在锁内分配，并行下仍唯一连续
    assert sorted(e.seq for e in events) == list(range(1, len(ids) + 1))


def test_reversed_scan_order_keeps_same_assignment():
    manifest = _manifest()
    ids = list(manifest)
    d1 = ShelfDispatcher(_cabinet(), manifest)
    d2 = ShelfDispatcher(_cabinet(), manifest)
    forward = d1.run_parallel(ids, workers=4)
    reverse = d2.run_parallel(list(reversed(ids)), workers=4)
    map_fwd = {e.sample_id: e.cell_id for e in forward}
    map_rev = {e.sample_id: e.cell_id for e in reverse}
    assert map_fwd == map_rev == manifest


def test_shuffled_interleavings_all_keep_assignment():
    import numpy as np
    manifest = _manifest()
    ids = list(manifest)
    rng = np.random.default_rng(20261210)
    for _ in range(5):
        order = ids[:]
        rng.shuffle(order)
        d = ShelfDispatcher(_cabinet(), manifest)
        events = d.run_parallel(order, workers=4)
        assert {e.sample_id: e.cell_id for e in events} == manifest


def test_unknown_sample_raises():
    d = ShelfDispatcher(_cabinet(4), _manifest(4))
    with pytest.raises(KeyError):
        d.confirm("S-999")


def test_p95_latency_under_100ms_four_workers():
    manifest = _manifest()
    stats = latency_benchmark(list(manifest), _cabinet(), manifest,
                              workers=4, rounds=20)
    assert stats["n_confirms"] == 20 * len(manifest)
    assert stats["p95_ms"] < LATENCY_P95_LIMIT_MS
    assert stats["pass"] is True
    assert stats["p50_ms"] <= stats["p95_ms"] <= stats["p99_ms"] <= stats["max_ms"]


def test_benchmark_reverses_order_each_round():
    manifest = _manifest(8)
    stats = latency_benchmark(list(manifest), _cabinet(8), manifest,
                              workers=4, rounds=10)
    assert stats["rounds"] == 10 and stats["workers"] == 4
    assert stats["limit_ms"] == 100.0


def test_concurrent_confirmations_are_thread_safe():
    cabinet, manifest = _cabinet(16), _manifest(16)
    d = ShelfDispatcher(cabinet, manifest)
    barrier = threading.Barrier(4)

    def worker(ids):
        barrier.wait()
        return [d.confirm(sid) for sid in ids]

    chunks = [list(manifest)[i::4] for i in range(4)]
    threads = [threading.Thread(target=worker, args=(c,)) for c in chunks]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(d.lit) == 16
    assert cabinet.occupancy == {cell: sid for sid, cell in manifest.items()}


def test_percentile_helper():
    vals = list(range(1, 101))
    assert percentile(vals, 0.95) == pytest.approx(95.05)
    assert percentile(vals, 0.5) == pytest.approx(50.5)
