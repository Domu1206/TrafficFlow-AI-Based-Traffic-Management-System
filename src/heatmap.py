from __future__ import annotations

import cv2
import numpy as np


class TrafficHeatmap:
    def __init__(self, width: int, height: int, decay: float = 0.985, radius: int = 22) -> None:
        self.width = width
        self.height = height
        self.decay = decay
        self.radius = radius
        self._map = np.zeros((height, width), dtype=np.float32)

    def update(self, points: list[tuple[int, int]]) -> None:
        self._map *= self.decay
        for x, y in points:
            if 0 <= x < self.width and 0 <= y < self.height:
                cv2.circle(self._map, (int(x), int(y)), self.radius, 1.0, -1)

    def overlay(self, frame: np.ndarray, alpha: float = 0.35) -> np.ndarray:
        if np.count_nonzero(self._map) == 0:
            return frame
        normalized = cv2.normalize(self._map, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        colorized = cv2.applyColorMap(normalized, cv2.COLORMAP_JET)
        return cv2.addWeighted(frame, 1 - alpha, colorized, alpha, 0)
