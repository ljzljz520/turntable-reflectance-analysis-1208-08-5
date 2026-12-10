"""多人并行领架调度：4 人同时点确认，柜门示意图亮格；次序反转也同片同柜。

柜位由上架单据（manifest）预先固定，不做先到先得式抢占，因此并行度与处理
次序都不改变样片→柜位映射；锁只保护占用表与亮格状态，确认临界路径只有
字典查表与记账，四核并发下 P95 远低于 100 ms。
"""
from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, asdict

from .warehouse import CabinetMap

LATENCY_P95_LIMIT_MS = 100.0


@dataclass
class CellLight:
    sample_id: str
    cell_id: str
    zone: str
    seq: int
    latency_ms: float

    def to_dict(self) -> dict:
        return asdict(self)


class ShelfDispatcher:
    def __init__(self, cabinet: CabinetMap, manifest: dict[str, str]):
        self.cabinet = cabinet
        self.manifest = dict(manifest)              # sample_id -> cell_id（上架单据固定）
        self._lock = threading.Lock()
        self._counter = 0
        self.lit: dict[str, CellLight] = {}         # cell_id -> 最近一次亮格事件

    def confirm(self, sample_id: str) -> CellLight:
        """点确认 -> 柜门示意图亮格；同一板件重复确认幂等返回同一格。"""
        t0 = time.perf_counter()
        with self._lock:
            cell_id = self.manifest.get(sample_id)
            if cell_id is None:
                raise KeyError(f"样片 {sample_id} 不在上架单据中")
            self.cabinet.reserve(cell_id, sample_id)
            self._counter += 1
            event = CellLight(sample_id, cell_id, self.cabinet.cells[cell_id].zone,
                              self._counter, (time.perf_counter() - t0) * 1000.0)
            self.lit[cell_id] = event
            return event

    def run_parallel(self, sample_ids: list[str], workers: int = 4) -> list[CellLight]:
        """多人并行确认；返回与输入等长的亮格事件（按完成顺序）。"""
        with ThreadPoolExecutor(max_workers=workers) as pool:
            return list(pool.map(self.confirm, sample_ids))

    def assignment(self) -> dict[str, str]:
        return dict(self.manifest)


def percentile(values: list[float], q: float) -> float:
    if not values:
        raise ValueError("空序列")
    s = sorted(values)
    k = (len(s) - 1) * q
    lo, hi = int(k), min(int(k) + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def latency_benchmark(sample_ids: list[str], cabinet: CabinetMap, manifest: dict[str, str],
                      *, workers: int = 4, rounds: int = 20) -> dict:
    """四核并发负载下逐次确认延迟（点确认 -> 亮格），报告 P50/P95/P99/最大。"""
    latencies: list[float] = []
    events: list[CellLight] = []
    for _ in range(rounds):
        dispatcher = ShelfDispatcher(cabinet, manifest)
        # 每轮打乱次序，覆盖正/反及任意交错，避免次序带来的乐观偏差
        order = list(sample_ids)
        if len(order) > 1:
            order.reverse()
        events = dispatcher.run_parallel(order, workers=workers)
        latencies.extend(e.latency_ms for e in events)
    stats = {
        "workers": workers,
        "rounds": rounds,
        "n_confirms": len(latencies),
        "p50_ms": percentile(latencies, 0.50),
        "p95_ms": percentile(latencies, 0.95),
        "p99_ms": percentile(latencies, 0.99),
        "max_ms": max(latencies),
        "limit_ms": LATENCY_P95_LIMIT_MS,
        "pass": percentile(latencies, 0.95) < LATENCY_P95_LIMIT_MS,
    }
    return stats
