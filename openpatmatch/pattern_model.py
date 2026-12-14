from __future__ import annotations
from dataclasses import dataclass
import json
from pathlib import Path
import numpy as np


@dataclass
class PatternModel:
    width: int
    height: int
    center_x: float
    center_y: float
    x: np.ndarray
    y: np.ndarray
    angle: np.ndarray
    weight: np.ndarray
    name: str = "pattern"

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path, width=np.int32(self.width), height=np.int32(self.height),
            center_x=np.float32(self.center_x), center_y=np.float32(self.center_y),
            x=self.x, y=self.y, angle=self.angle, weight=self.weight,
            name=np.asarray(self.name)
        )

    @classmethod
    def load(cls, path: str | Path) -> "PatternModel":
        with np.load(path, allow_pickle=False) as data:
            return cls(int(data["width"]), int(data["height"]),
                       float(data["center_x"]), float(data["center_y"]),
                       data["x"].astype(np.float32), data["y"].astype(np.float32),
                       data["angle"].astype(np.float32), data["weight"].astype(np.float32),
                       str(data["name"]))
