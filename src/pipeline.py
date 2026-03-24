from __future__ import annotations

import subprocess
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable, Dict, List, Optional

import cv2
import imageio_ffmpeg
import numpy as np
from ultralytics import YOLO

from .anpr import ANPR
from .config import Settings
from .database import ViolationRepository
from .geometry import BBox, box_center, box_iou, point_in_expanded_box
from .heatmap import TrafficHeatmap
from .speed import SpeedEstimator
from .violations import NO_HELMET, OVERSPEED, TRIPLE_RIDERS, ViolationRecord, ViolationState, capture_evidence

FrameCallback = Callable[[np.ndarray, int, int], None]


@dataclass
class TrackObject:
    track_id: int
    class_id: int
    class_name: str
    bbox: BBox
    conf: float


@dataclass
class RunResult:
    output_video_path: str
    violations: List[Dict]
    total_frames: int
    processed_frames: int
    fps: float
    model_status: Dict[str, str]


class TrafficPipeline:
    TRAFFIC_CLASS_IDS = [0, 2, 3, 5, 7]  # person, car, motorcycle, bus, truck

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.settings.ensure_directories()

        self.vehicle_model = YOLO(settings.vehicle_model)
        self.helmet_model = self._load_optional_model(settings.resolve_path(settings.helmet_model))
        self.anpr = ANPR(
            plate_model_path=settings.resolve_path(settings.plate_model),
            conf_threshold=settings.plate_conf,
            use_gpu=settings.use_gpu,
        )

        self.repository = ViolationRepository(settings)
        self.speed_estimator = SpeedEstimator(
            pixel_to_meter=settings.pixel_to_meter,
            history_size=settings.speed_history_size,
            min_displacement_px=settings.min_speed_displacement_px,
            smoothing_alpha=settings.speed_smoothing_alpha,
            method=settings.speed_method,
            gate_y1_ratio=settings.speed_gate_y1_ratio,
            gate_y2_ratio=settings.speed_gate_y2_ratio,
            gate_distance_m=settings.speed_gate_distance_m,
            gate_direction=settings.speed_direction,
            pixel_to_meter_top=settings.pixel_to_meter_top,
            pixel_to_meter_bottom=settings.pixel_to_meter_bottom,
            min_track_age_frames=settings.speed_min_track_age_frames,
            max_speed_kmh=settings.speed_max_kmh,
            gate_min_dt=settings.speed_gate_min_dt,
            gate_max_dt=settings.speed_gate_max_dt,
        )
        self.violation_state = ViolationState(
            stable_frames=settings.violation_stable_frames,
            cooldown_seconds=settings.violation_cooldown_seconds,
        )

        self._cached_helmet_boxes: Dict[str, list[BBox]] = {"helmet": [], "no_helmet": []}
        self.helmet_class_ids, self.no_helmet_class_ids = self._detect_helmet_class_ids()
        self.model_status = {
            "vehicle_model": settings.vehicle_model,
            "helmet_model": "loaded" if self.helmet_model is not None else "not found",
            "plate_model": "loaded" if self.anpr.plate_model is not None else "not found",
            "mongodb": "connected" if self.repository.enabled else "disabled",
            "speed_method": settings.speed_method,
        }

    @staticmethod
    def _load_optional_model(path: str) -> YOLO | None:
        try:
            candidate = Path(path)
            if candidate.exists() or path.startswith("http"):
                return YOLO(path)
            return None
        except Exception:
            return None

    def _detect_helmet_class_ids(self) -> tuple[set[int], set[int]]:
        if self.helmet_model is None:
            return set(), set()
        names = self.helmet_model.names
        if isinstance(names, list):
            names = {idx: name for idx, name in enumerate(names)}

        helmet_ids: set[int] = set()
        no_helmet_ids: set[int] = set()
        for cls_id, raw_name in names.items():
            name = str(raw_name).replace("-", " ").replace("_", " ").lower()
            if "helmet" not in name:
                continue
            if "no" in name or "without" in name or "not" in name:
                no_helmet_ids.add(int(cls_id))
            else:
                helmet_ids.add(int(cls_id))
        return helmet_ids, no_helmet_ids

    def _extract_tracks(self, result) -> list[TrackObject]:
        tracks: list[TrackObject] = []
        if result.boxes is None or result.boxes.id is None:
            return tracks

        names = result.names
        if isinstance(names, list):
            names = {idx: name for idx, name in enumerate(names)}

        boxes = result.boxes.xyxy.detach().cpu().numpy().astype(int)
        confs = result.boxes.conf.detach().cpu().numpy()
        class_ids = result.boxes.cls.detach().cpu().numpy().astype(int)
        track_ids = result.boxes.id.detach().cpu().numpy().astype(int)

        for idx, box in enumerate(boxes):
            class_id = int(class_ids[idx])
            class_name = str(names.get(class_id, class_id))
            tracks.append(
                TrackObject(
                    track_id=int(track_ids[idx]),
                    class_id=class_id,
                    class_name=class_name,
                    bbox=(int(box[0]), int(box[1]), int(box[2]), int(box[3])),
                    conf=float(confs[idx]),
                )
            )
        return tracks

    def _detect_helmet_boxes(self, frame: np.ndarray, frame_index: int) -> Dict[str, list[BBox]]:
        if self.helmet_model is None:
            return {"helmet": [], "no_helmet": []}
        if frame_index % max(1, self.settings.helmet_inference_stride) != 0:
            return self._cached_helmet_boxes

        helmet_boxes: list[BBox] = []
        no_helmet_boxes: list[BBox] = []
        try:
            result = self.helmet_model.predict(frame, conf=self.settings.helmet_conf, verbose=False)[0]
            if result.boxes is None:
                self._cached_helmet_boxes = {"helmet": [], "no_helmet": []}
                return self._cached_helmet_boxes

            boxes = result.boxes.xyxy.detach().cpu().numpy().astype(int)
            class_ids = result.boxes.cls.detach().cpu().numpy().astype(int)
            for idx, box in enumerate(boxes):
                cls_id = int(class_ids[idx])
                target = None
                if cls_id in self.no_helmet_class_ids:
                    target = no_helmet_boxes
                elif cls_id in self.helmet_class_ids:
                    target = helmet_boxes
                if target is not None:
                    target.append((int(box[0]), int(box[1]), int(box[2]), int(box[3])))
        except Exception:
            pass

        self._cached_helmet_boxes = {"helmet": helmet_boxes, "no_helmet": no_helmet_boxes}
        return self._cached_helmet_boxes

    @staticmethod
    def _head_region(person_bbox: BBox) -> BBox:
        x1, y1, x2, y2 = person_bbox
        h = max(1, y2 - y1)
        head_y2 = y1 + int(h * 0.35)
        return (x1, y1, x2, head_y2)

    @staticmethod
    def _associate_people_to_motorcycles(
        people: list[TrackObject], motorcycles: list[TrackObject]
    ) -> dict[int, list[TrackObject]]:
        mapping: dict[int, list[TrackObject]] = {m.track_id: [] for m in motorcycles}
        for person in people:
            center = box_center(person.bbox)
            for bike in motorcycles:
                overlaps = box_iou(person.bbox, bike.bbox) > 0.03
                near = point_in_expanded_box(center, bike.bbox, x_margin=0.35, y_margin=0.45)
                if overlaps or near:
                    mapping[bike.track_id].append(person)
        return mapping

    def _is_no_helmet(
        self,
        riders: list[TrackObject],
        helmet_boxes: list[BBox],
        no_helmet_boxes: list[BBox],
    ) -> bool:
        if not riders:
            return False
        if not self.helmet_class_ids and not self.no_helmet_class_ids:
            return False

        without_helmet = 0
        with_helmet = 0
        explicit_nohelmet_available = bool(self.no_helmet_class_ids)
        for rider in riders:
            head = self._head_region(rider.bbox)
            has_no_helmet = any(box_iou(head, candidate) > 0.08 for candidate in no_helmet_boxes)
            has_helmet = any(box_iou(head, candidate) > 0.08 for candidate in helmet_boxes)
            if has_no_helmet:
                without_helmet += 1
            elif has_helmet:
                with_helmet += 1
            elif not explicit_nohelmet_available:
                without_helmet += 1

        if explicit_nohelmet_available:
            return without_helmet > 0
        return without_helmet > 0 and with_helmet < len(riders)

    def _create_violation_record(
        self,
        frame: np.ndarray,
        vehicle: TrackObject,
        violation_type: str,
        speed: float | None,
    ) -> Dict:
        plate_text, plate_bbox = self.anpr.read_plate(frame, vehicle.bbox)
        snapshot_path = capture_evidence(
            frame=frame,
            bbox=vehicle.bbox,
            violation_type=violation_type,
            speed=speed,
            plate_number=plate_text,
            track_id=vehicle.track_id,
            evidence_dir=self.settings.evidence_dir,
            plate_bbox=plate_bbox,
        )
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        record = ViolationRecord(
            violation_type=violation_type,
            vehicle_id=vehicle.track_id,
            speed=round(speed, 2) if speed is not None else None,
            plate_number=plate_text,
            timestamp=timestamp,
            snapshot_path=snapshot_path,
        )
        payload = {
            "violation_type": record.violation_type,
            "vehicle_id": record.vehicle_id,
            "speed": record.speed,
            "plate_number": record.plate_number,
            "timestamp": record.timestamp,
            "snapshot_path": record.snapshot_path,
            "speed_engine_version": "v2_hybrid_gate",
        }
        self.repository.insert(payload)
        return payload

    @staticmethod
    def _draw_label(frame: np.ndarray, text: str, top_left: tuple[int, int], color: tuple[int, int, int]) -> None:
        x, y = top_left
        cv2.rectangle(frame, (x, y - 18), (x + max(120, len(text) * 8), y + 4), (0, 0, 0), -1)
        cv2.putText(frame, text, (x + 3, y), cv2.FONT_HERSHEY_SIMPLEX, 0.52, color, 2, cv2.LINE_AA)

    def _draw_scene(
        self,
        frame: np.ndarray,
        tracks: list[TrackObject],
        speed_map: dict[int, float | None],
        violation_map: dict[int, list[str]],
        rider_map: dict[int, list[TrackObject]],
    ) -> np.ndarray:
        annotated = frame.copy()
        if self.settings.speed_method in {"gate", "hybrid"}:
            self._draw_speed_gates(annotated)
        class_colors = {
            "person": (255, 180, 30),
            "car": (86, 205, 255),
            "motorcycle": (0, 165, 255),
            "bus": (12, 245, 180),
            "truck": (255, 60, 120),
        }
        for track in tracks:
            x1, y1, x2, y2 = track.bbox
            color = class_colors.get(track.class_name, (180, 180, 180))
            if track.track_id in violation_map:
                color = (20, 20, 235)
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)

            label = f"{track.class_name.upper()} ID {track.track_id}"
            speed = speed_map.get(track.track_id)
            if speed is not None and track.class_name != "person":
                label += f" | {speed:.2f} km/h"
            if track.class_name == "motorcycle":
                label += f" | Riders {len(rider_map.get(track.track_id, []))}"
            self._draw_label(annotated, label, (x1, max(20, y1 - 5)), color=(255, 255, 255))

            if track.track_id in violation_map:
                violation_text = ", ".join(violation_map[track.track_id])
                self._draw_label(annotated, violation_text, (x1, min(y2 + 20, annotated.shape[0] - 10)), color=(0, 0, 255))
        return annotated

    def _draw_speed_gates(self, frame: np.ndarray) -> None:
        h, w = frame.shape[:2]
        y_entry, y_exit = self.speed_estimator.gate_lines(h)
        color_a = (46, 176, 255)
        color_b = (70, 228, 86)
        cv2.line(frame, (0, y_entry), (w - 1, y_entry), color_a, 2)
        cv2.line(frame, (0, y_exit), (w - 1, y_exit), color_b, 2)
        cv2.putText(
            frame,
            f"Gate A ({self.settings.speed_direction})",
            (12, max(18, y_entry - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            color_a,
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            frame,
            f"Gate B | Distance {self.settings.speed_gate_distance_m:.1f}m",
            (12, max(18, y_exit - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            color_b,
            2,
            cv2.LINE_AA,
        )

    def run(
        self,
        source: int | str,
        output_name: str,
        frame_callback: Optional[FrameCallback] = None,
        max_frames: Optional[int] = None,
    ) -> RunResult:
        cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            raise RuntimeError(f"Unable to open source: {source}")

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        if fps <= 0:
            fps = 25.0

        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 1280
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 720
        heatmap = TrafficHeatmap(width=width, height=height, decay=self.settings.heatmap_decay, radius=self.settings.heatmap_radius)

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_path = self.settings.outputs_dir / f"{output_name}_{timestamp}.mp4"
        temp_output_path = self.settings.outputs_dir / f"{output_name}_{timestamp}_raw.mp4"
        writer = cv2.VideoWriter(
            str(temp_output_path),
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps,
            (width, height),
        )

        processed_frames = 0
        violations: list[Dict] = []

        while True:
            ok, frame = cap.read()
            if not ok:
                break
            processed_frames += 1
            video_time_sec = processed_frames / fps

            result = self.vehicle_model.track(
                frame,
                persist=True,
                classes=self.TRAFFIC_CLASS_IDS,
                tracker="bytetrack.yaml",
                conf=self.settings.detection_conf,
                verbose=False,
            )[0]
            tracks = self._extract_tracks(result)

            people = [track for track in tracks if track.class_name == "person"]
            vehicles = [track for track in tracks if track.class_name in {"car", "motorcycle", "bus", "truck"}]
            motorcycles = [track for track in vehicles if track.class_name == "motorcycle"]
            riders_map = self._associate_people_to_motorcycles(people, motorcycles)

            helmet_results = self._detect_helmet_boxes(frame, processed_frames)
            helmet_boxes = helmet_results["helmet"]
            no_helmet_boxes = helmet_results["no_helmet"]

            speed_map: dict[int, float | None] = {}
            motion_points: list[tuple[int, int]] = []
            for vehicle in vehicles:
                center = box_center(vehicle.bbox)
                motion_points.append(center)
                speed_map[vehicle.track_id] = self.speed_estimator.update(
                    vehicle.track_id,
                    vehicle.bbox,
                    video_time_sec,
                    height,
                )

            heatmap.update(motion_points)

            violation_map: dict[int, list[str]] = {}
            for vehicle in vehicles:
                speed = speed_map.get(vehicle.track_id)
                is_overspeed = speed is not None and speed > self.settings.speed_limit_kmh
                if self.violation_state.mark_and_check(vehicle.track_id, OVERSPEED, is_overspeed, video_time_sec):
                    record = self._create_violation_record(frame, vehicle, OVERSPEED, speed)
                    violations.append(record)
                    violation_map.setdefault(vehicle.track_id, []).append(OVERSPEED)

                if vehicle.class_name == "motorcycle":
                    riders = riders_map.get(vehicle.track_id, [])
                    no_helmet = self._is_no_helmet(riders, helmet_boxes, no_helmet_boxes)
                    if self.violation_state.mark_and_check(vehicle.track_id, NO_HELMET, no_helmet, video_time_sec):
                        record = self._create_violation_record(frame, vehicle, NO_HELMET, speed)
                        violations.append(record)
                        violation_map.setdefault(vehicle.track_id, []).append(NO_HELMET)

                    triple_riders = len(riders) >= 3
                    if self.violation_state.mark_and_check(vehicle.track_id, TRIPLE_RIDERS, triple_riders, video_time_sec):
                        record = self._create_violation_record(frame, vehicle, TRIPLE_RIDERS, speed)
                        violations.append(record)
                        violation_map.setdefault(vehicle.track_id, []).append(TRIPLE_RIDERS)

            heatmap_frame = heatmap.overlay(frame, alpha=self.settings.heatmap_alpha)
            annotated = self._draw_scene(heatmap_frame, tracks, speed_map, violation_map, riders_map)
            writer.write(annotated)

            if frame_callback:
                frame_callback(annotated, processed_frames, total_frames)

            if max_frames is not None and processed_frames >= max_frames:
                break

        cap.release()
        writer.release()
        final_output_path = self._transcode_for_web(temp_output_path, output_path)
        return RunResult(
            output_video_path=str(final_output_path),
            violations=violations,
            total_frames=total_frames,
            processed_frames=processed_frames,
            fps=fps,
            model_status=self.model_status,
        )

    @staticmethod
    def _transcode_for_web(source_path: Path, target_path: Path) -> Path:
        ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
        if target_path.exists():
            target_path.unlink()

        commands = [
            [
                ffmpeg_exe,
                "-y",
                "-i",
                str(source_path),
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-crf",
                "23",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                "-an",
                str(target_path),
            ],
            [
                ffmpeg_exe,
                "-y",
                "-i",
                str(source_path),
                "-c:v",
                "h264",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                "-an",
                str(target_path),
            ],
        ]

        for command in commands:
            try:
                result = subprocess.run(command, capture_output=True, text=True, check=False)
                if result.returncode == 0 and target_path.exists() and target_path.stat().st_size > 0:
                    source_path.unlink(missing_ok=True)
                    return target_path
            except Exception:
                continue

        # Fallback to the raw file if transcoding is unavailable.
        source_path.replace(target_path)
        return target_path
