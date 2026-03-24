from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import Deque, Dict, Tuple


BBox = Tuple[int, int, int, int]


@dataclass
class SpeedState:
    points: Deque[Tuple[float, tuple[int, int]]]
    smooth_kmh: float | None = None
    age_frames: int = 0
    last_bottom_y: float | None = None
    gate_entry_time: float | None = None
    gate_speed_kmh: float | None = None


class SpeedEstimator:
    """
    Hybrid speed estimator:
    1) Primary (robust): crossing-time between two virtual gates with known distance.
    2) Fallback: perspective-aware motion speed from tracked displacement.
    """

    def __init__(
        self,
        pixel_to_meter: float,
        history_size: int = 8,
        min_displacement_px: float = 3.5,
        smoothing_alpha: float = 0.45,
        method: str = "hybrid",
        gate_y1_ratio: float = 0.58,
        gate_y2_ratio: float = 0.78,
        gate_distance_m: float = 18.0,
        gate_direction: str = "down",
        pixel_to_meter_top: float | None = None,
        pixel_to_meter_bottom: float | None = None,
        min_track_age_frames: int = 10,
        max_speed_kmh: float = 180.0,
        gate_min_dt: float = 0.12,
        gate_max_dt: float = 15.0,
    ) -> None:
        self.method = method.strip().lower() if method else "hybrid"
        if self.method not in {"motion", "gate", "hybrid"}:
            self.method = "hybrid"

        self.history_size = history_size
        self.min_displacement_px = min_displacement_px
        self.smoothing_alpha = smoothing_alpha
        self.gate_distance_m = gate_distance_m
        self.gate_direction = gate_direction.strip().lower()
        if self.gate_direction not in {"down", "up"}:
            self.gate_direction = "down"

        self.min_track_age_frames = max(1, min_track_age_frames)
        self.max_speed_kmh = max_speed_kmh
        self.gate_min_dt = gate_min_dt
        self.gate_max_dt = gate_max_dt

        self.pixel_to_meter_top = (
            pixel_to_meter_top if pixel_to_meter_top is not None else max(0.001, pixel_to_meter * 2.2)
        )
        self.pixel_to_meter_bottom = (
            pixel_to_meter_bottom if pixel_to_meter_bottom is not None else max(0.001, pixel_to_meter * 0.85)
        )

        if self.gate_direction == "down":
            self.entry_ratio = min(gate_y1_ratio, gate_y2_ratio)
            self.exit_ratio = max(gate_y1_ratio, gate_y2_ratio)
        else:
            self.entry_ratio = max(gate_y1_ratio, gate_y2_ratio)
            self.exit_ratio = min(gate_y1_ratio, gate_y2_ratio)

        self._tracks: Dict[int, SpeedState] = {}

    def gate_lines(self, frame_height: int) -> tuple[int, int]:
        return int(self.entry_ratio * frame_height), int(self.exit_ratio * frame_height)

    def _pixel_to_meter_at_y(self, y: float, frame_height: int) -> float:
        if frame_height <= 1:
            return self.pixel_to_meter_bottom
        ratio = max(0.0, min(1.0, y / frame_height))
        return self.pixel_to_meter_top + (self.pixel_to_meter_bottom - self.pixel_to_meter_top) * ratio

    def _bottom_center(self, bbox: BBox) -> tuple[int, int]:
        x1, y1, x2, y2 = bbox
        return int((x1 + x2) / 2), int(y2)

    def _crossed(self, prev_y: float, curr_y: float, line_y: float, direction: str) -> bool:
        if direction == "down":
            return prev_y < line_y <= curr_y
        return prev_y > line_y >= curr_y

    def _gate_speed_update(
        self,
        state: SpeedState,
        timestamp_sec: float,
        curr_y: float,
        frame_height: int,
    ) -> float | None:
        if state.last_bottom_y is None:
            state.last_bottom_y = curr_y
            return None

        prev_y = state.last_bottom_y
        state.last_bottom_y = curr_y

        entry_y, exit_y = self.gate_lines(frame_height)
        crossed_entry = self._crossed(prev_y, curr_y, entry_y, self.gate_direction)
        crossed_exit = self._crossed(prev_y, curr_y, exit_y, self.gate_direction)

        if crossed_entry:
            state.gate_entry_time = timestamp_sec

        if crossed_exit and state.gate_entry_time is not None:
            dt = timestamp_sec - state.gate_entry_time
            state.gate_entry_time = None
            if self.gate_min_dt <= dt <= self.gate_max_dt:
                speed_kmh = (self.gate_distance_m / dt) * 3.6
                if 0 < speed_kmh <= self.max_speed_kmh * 1.5:
                    state.gate_speed_kmh = speed_kmh
                    return speed_kmh
        return None

    def _motion_speed_update(
        self,
        state: SpeedState,
        timestamp_sec: float,
        point: tuple[int, int],
        frame_height: int,
    ) -> float | None:
        state.points.append((timestamp_sec, point))
        if len(state.points) < 2:
            return None

        t0, _ = state.points[0]
        t1, _ = state.points[-1]
        dt = t1 - t0
        if dt <= 0:
            return None

        total_dist_px = 0.0
        total_dist_m = 0.0
        for idx in range(1, len(state.points)):
            ta, pa = state.points[idx - 1]
            tb, pb = state.points[idx]
            if tb <= ta:
                continue
            seg_px = math.dist(pa, pb)
            total_dist_px += seg_px
            avg_y = (pa[1] + pb[1]) / 2.0
            total_dist_m += seg_px * self._pixel_to_meter_at_y(avg_y, frame_height)

        if total_dist_px < self.min_displacement_px:
            return None

        speed_mps = total_dist_m / dt
        speed_kmh = speed_mps * 3.6
        return min(self.max_speed_kmh * 1.5, max(0.0, speed_kmh))

    def update(self, track_id: int, bbox: BBox, timestamp_sec: float, frame_height: int) -> float | None:
        state = self._tracks.setdefault(track_id, SpeedState(points=deque(maxlen=self.history_size)))
        state.age_frames += 1
        point = self._bottom_center(bbox)
        gate_speed = self._gate_speed_update(state, timestamp_sec, float(point[1]), frame_height)
        motion_speed = self._motion_speed_update(state, timestamp_sec, point, frame_height)

        candidate: float | None = None
        if self.method == "gate":
            candidate = gate_speed if gate_speed is not None else state.gate_speed_kmh
        elif self.method == "motion":
            candidate = motion_speed
        else:
            # hybrid
            if gate_speed is not None:
                candidate = gate_speed
            elif state.gate_speed_kmh is not None and motion_speed is not None:
                candidate = 0.7 * state.gate_speed_kmh + 0.3 * motion_speed
            elif state.gate_speed_kmh is not None:
                candidate = state.gate_speed_kmh
            else:
                candidate = motion_speed

        if candidate is not None:
            if state.smooth_kmh is None:
                state.smooth_kmh = candidate
            else:
                # Limit impossible jumps caused by tracker noise.
                jump_limited = min(candidate, state.smooth_kmh + 35.0)
                state.smooth_kmh = self.smoothing_alpha * jump_limited + (1 - self.smoothing_alpha) * state.smooth_kmh
            state.smooth_kmh = min(self.max_speed_kmh, max(0.0, state.smooth_kmh))

        if state.age_frames < self.min_track_age_frames:
            return None
        return state.smooth_kmh
