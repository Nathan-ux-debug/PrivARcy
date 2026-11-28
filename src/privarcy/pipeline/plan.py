"""User edits on top of automatic detection: hand-drawn regions and clicked objects."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Tuple


@dataclass
class ManualRegion:
    """A region the user drew. Coordinates are 0..1 of the frame so the plan survives any resolution."""
    x1: float
    y1: float
    x2: float
    y2: float
    shape: str = "rect"                 # rect | ellipse
    start: float = 0.0                  # seconds
    end: Optional[float] = None         # seconds; None = until the end
    label: str = "Region"
    points: Optional[List[Tuple[float, float]]] = None
    brush: float = 0.0
    _masks: dict = field(default_factory=dict, repr=False, compare=False)

    def active(self, seconds: float) -> bool:
        return seconds >= self.start and (self.end is None or seconds <= self.end)

    @property
    def freehand(self) -> bool:
        return self.shape in ("brush", "lasso") and bool(self.points)

    def mask(self, width: int, height: int):
        """Build a pixel mask for a freehand drawing once per resolution."""
        import cv2
        import numpy as np

        key = (width, height)
        cached = self._masks.get(key)
        if cached is not None:
            return cached
        mask = np.zeros((height, width), np.uint8)
        pts = np.array([(x * width, y * height) for x, y in (self.points or [])], np.float32)
        if len(pts):
            ipts = np.round(pts).astype(np.int32)
            if self.shape == "lasso":
                if len(ipts) >= 3:
                    cv2.fillPoly(mask, [ipts], 255)
            else:
                radius = max(1, int(round(self.brush * width)))
                cv2.polylines(mask, [ipts.reshape(-1, 1, 2)], False, 255, thickness=2 * radius, lineType=cv2.LINE_AA)
                for x, y in ipts:
                    cv2.circle(mask, (int(x), int(y)), radius, 255, -1, cv2.LINE_AA)
        self._masks[key] = mask
        return mask

    def box(self, width: int, height: int) -> Tuple[int, int, int, int]:
        if self.freehand:
            xs = [x for x, _ in self.points]
            ys = [y for _, y in self.points]
            pad = self.brush if self.shape == "brush" else 0.0
            return (max(0, int((min(xs) - pad) * width)), max(0, int((min(ys) - pad * width / max(height, 1)) * height)),
                    min(width, int((max(xs) + pad) * width) + 1), min(height, int((max(ys) + pad * width / max(height, 1)) * height) + 1))
        x1, x2 = sorted((self.x1, self.x2))
        y1, y2 = sorted((self.y1, self.y2))
        return (max(0, int(x1 * width)), max(0, int(y1 * height)), min(width, int(x2 * width)), min(height, int(y2 * height)))


@dataclass
class EditPlan:
    manual: List[ManualRegion] = field(default_factory=list)

    @property
    def empty(self) -> bool:
        return not self.manual
