from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from .geometry import clip_bbox

OVERSPEED = "OVERSPEED"
NO_HELMET = "NO HELMET"
TRIPLE_RIDERS = "TRIPLE RIDERS"


@dataclass
class ViolationRecord:
    violation_type: str
    vehicle_id: int
    speed: float | None
    plate_number: str
    timestamp: str
    snapshot_path: str


class ViolationState:
    def __init__(self, stable_frames: int = 4, cooldown_seconds: float = 12.0) -> None:
        self.stable_frames = stable_frames
        self.cooldown_seconds = cooldown_seconds
        self._counts: dict[tuple[int, str], int] = {}
        self._last_event_time: dict[tuple[int, str], float] = {}

    def mark_and_check(self, track_id: int, violation_type: str, active: bool, timestamp_sec: float) -> bool:
        key = (track_id, violation_type)
        if active:
            self._counts[key] = self._counts.get(key, 0) + 1
        else:
            self._counts[key] = 0
            return False

        if self._counts[key] < self.stable_frames:
            return False

        last_time = self._last_event_time.get(key)
        if last_time is not None and (timestamp_sec - last_time) < self.cooldown_seconds:
            return False

        self._last_event_time[key] = timestamp_sec
        return True


def capture_evidence(
    frame: np.ndarray,
    bbox: tuple[int, int, int, int],
    violation_type: str,
    speed: float | None,
    plate_number: str,
    track_id: int,
    evidence_dir: Path,
    plate_bbox: tuple[int, int, int, int] | None = None,
) -> str:
    evidence_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now()
    filename = f"{timestamp:%Y%m%d_%H%M%S}_{violation_type.replace(' ', '_')}_{track_id}.jpg"
    destination = evidence_dir / filename

    h, w = frame.shape[:2]
    x1, y1, x2, y2 = clip_bbox(bbox, w, h)

    image = frame.copy()
    cv2.rectangle(image, (x1, y1), (x2, y2), (25, 25, 230), 2)

    # Draw plate crop (if available) to help debugging ANPR accuracy.
    if plate_bbox is not None:
        px1, py1, px2, py2 = clip_bbox(plate_bbox, w, h)
        cv2.rectangle(image, (px1, py1), (px2, py2), (22, 220, 80), 2)

    details = [violation_type]
    if speed is not None:
        details.append(f"{speed:.2f} km/h")
    if plate_number:
        details.append(plate_number)
    text = " | ".join(details)

    y_text = max(28, y1 - 12)
    cv2.rectangle(image, (x1, y_text - 24), (min(w - 1, x1 + 420), y_text + 8), (0, 0, 0), -1)
    cv2.putText(image, text, (x1 + 4, y_text), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 2, cv2.LINE_AA)

    cv2.imwrite(str(destination), image)
    return str(destination)
