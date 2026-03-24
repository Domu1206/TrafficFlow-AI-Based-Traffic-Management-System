from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()


def _to_bool(value: str | None, default: bool = False) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "y", "on"}


@dataclass
class Settings:
    project_root: Path = field(default_factory=lambda: Path(__file__).resolve().parents[1])

    mongodb_uri: str = field(default_factory=lambda: os.getenv("MONGODB_URI", ""))
    mongodb_db: str = field(default_factory=lambda: os.getenv("MONGODB_DB", "trafficflow"))
    mongodb_collection: str = field(default_factory=lambda: os.getenv("MONGODB_COLLECTION", "violations"))

    vehicle_model: str = field(default_factory=lambda: os.getenv("VEHICLE_MODEL", "yolo11x.pt"))
    helmet_model: str = field(default_factory=lambda: os.getenv("HELMET_MODEL", "models/helmet_best.pt"))
    plate_model: str = field(default_factory=lambda: os.getenv("PLATE_MODEL", "models/license_plate_best.pt"))

    speed_limit_kmh: float = field(default_factory=lambda: float(os.getenv("SPEED_LIMIT_KMH", "60")))
    pixel_to_meter: float = field(default_factory=lambda: float(os.getenv("PIXEL_TO_METER", "0.08")))
    detection_conf: float = field(default_factory=lambda: float(os.getenv("DETECTION_CONF", "0.30")))
    helmet_conf: float = field(default_factory=lambda: float(os.getenv("HELMET_CONF", "0.25")))
    plate_conf: float = field(default_factory=lambda: float(os.getenv("PLATE_CONF", "0.25")))

    violation_stable_frames: int = field(default_factory=lambda: int(os.getenv("VIOLATION_STABLE_FRAMES", "4")))
    violation_cooldown_seconds: float = field(
        default_factory=lambda: float(os.getenv("VIOLATION_COOLDOWN_SECONDS", "12"))
    )
    helmet_inference_stride: int = field(default_factory=lambda: int(os.getenv("HELMET_INFERENCE_STRIDE", "2")))
    preview_stride: int = field(default_factory=lambda: int(os.getenv("PREVIEW_STRIDE", "3")))
    heatmap_alpha: float = field(default_factory=lambda: float(os.getenv("HEATMAP_ALPHA", "0.35")))
    heatmap_decay: float = field(default_factory=lambda: float(os.getenv("HEATMAP_DECAY", "0.985")))
    heatmap_radius: int = field(default_factory=lambda: int(os.getenv("HEATMAP_RADIUS", "22")))

    min_speed_displacement_px: float = field(
        default_factory=lambda: float(os.getenv("MIN_SPEED_DISPLACEMENT_PX", "3.5"))
    )
    speed_history_size: int = field(default_factory=lambda: int(os.getenv("SPEED_HISTORY_SIZE", "8")))
    speed_smoothing_alpha: float = field(default_factory=lambda: float(os.getenv("SPEED_SMOOTHING_ALPHA", "0.45")))
    speed_method: str = field(default_factory=lambda: os.getenv("SPEED_METHOD", "hybrid"))
    speed_gate_y1_ratio: float = field(default_factory=lambda: float(os.getenv("SPEED_GATE_Y1_RATIO", "0.58")))
    speed_gate_y2_ratio: float = field(default_factory=lambda: float(os.getenv("SPEED_GATE_Y2_RATIO", "0.78")))
    speed_gate_distance_m: float = field(default_factory=lambda: float(os.getenv("SPEED_GATE_DISTANCE_M", "18.0")))
    speed_direction: str = field(default_factory=lambda: os.getenv("SPEED_DIRECTION", "down"))
    pixel_to_meter_top: float = field(default_factory=lambda: float(os.getenv("PIXEL_TO_METER_TOP", "0.18")))
    pixel_to_meter_bottom: float = field(default_factory=lambda: float(os.getenv("PIXEL_TO_METER_BOTTOM", "0.07")))
    speed_min_track_age_frames: int = field(
        default_factory=lambda: int(os.getenv("SPEED_MIN_TRACK_AGE_FRAMES", "10"))
    )
    speed_max_kmh: float = field(default_factory=lambda: float(os.getenv("SPEED_MAX_KMH", "180")))
    speed_gate_min_dt: float = field(default_factory=lambda: float(os.getenv("SPEED_GATE_MIN_DT", "0.12")))
    speed_gate_max_dt: float = field(default_factory=lambda: float(os.getenv("SPEED_GATE_MAX_DT", "15.0")))
    artifact_retention_count: int = field(default_factory=lambda: int(os.getenv("ARTIFACT_RETENTION_COUNT", "30")))
    run_cache_size: int = field(default_factory=lambda: int(os.getenv("RUN_CACHE_SIZE", "30")))

    use_gpu: bool = field(default_factory=lambda: _to_bool(os.getenv("USE_GPU"), default=False))

    @property
    def models_dir(self) -> Path:
        return self.project_root / "models"

    @property
    def evidence_dir(self) -> Path:
        return self.project_root / "evidence"

    @property
    def outputs_dir(self) -> Path:
        return self.project_root / "outputs"

    @property
    def inputs_dir(self) -> Path:
        return self.project_root / "inputs"

    def resolve_path(self, value: str) -> str:
        path = Path(value)
        if path.is_absolute():
            return str(path)
        return str(self.project_root / path)

    def ensure_directories(self) -> None:
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.evidence_dir.mkdir(parents=True, exist_ok=True)
        self.outputs_dir.mkdir(parents=True, exist_ok=True)
        self.inputs_dir.mkdir(parents=True, exist_ok=True)
