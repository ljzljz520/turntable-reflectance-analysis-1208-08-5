"""扫描数据模型：一帧 = (时间, 编码器计数, 亮度)。物理角度由现场角标唯一确定。"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class Scan:
    name: str
    direction: int          # +1 正转, -1 反转
    pulses_per_rev: int     # 编码器每圈脉冲数
    zero_count: float       # 现场角标：物理 0° 对应的编码器计数（绝对基准，与首帧无关）
    t: np.ndarray           # 秒
    count: np.ndarray       # 编码器累计计数
    brightness: np.ndarray  # 反射亮度读数
    source: str = ""        # 来源标签（正转/反转/补测…），用于峰位溯源
    measured: bool = True   # False = 插值/重建曲线：不参与覆盖判定，峰一律不可签

    def __post_init__(self):
        self.t = np.asarray(self.t, dtype=np.float64)
        self.count = np.asarray(self.count, dtype=np.float64)
        self.brightness = np.asarray(self.brightness, dtype=np.float64)
        n = len(self.t)
        if not (len(self.count) == len(self.brightness) == n):
            raise ValueError("t / count / brightness 长度不一致")
        if self.direction not in (+1, -1):
            raise ValueError("direction 只能是 +1(正转) 或 -1(反转)")
        if not self.source:
            self.source = self.name

    @property
    def n_frames(self) -> int:
        return len(self.t)

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "direction": self.direction,
            "pulses_per_rev": self.pulses_per_rev,
            "zero_count": self.zero_count,
            "source": self.source,
            "measured": self.measured,
            "t": self.t.tolist(),
            "count": self.count.tolist(),
            "brightness": self.brightness.tolist(),
        }

    @staticmethod
    def from_dict(d: dict) -> "Scan":
        return Scan(
            name=d["name"],
            direction=int(d["direction"]),
            pulses_per_rev=int(d["pulses_per_rev"]),
            zero_count=float(d["zero_count"]),
            t=d["t"],
            count=d["count"],
            brightness=d["brightness"],
            source=d.get("source", ""),
            measured=bool(d.get("measured", True)),
        )

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict()), encoding="utf-8")

    @staticmethod
    def load(path: str | Path) -> "Scan":
        return Scan.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
