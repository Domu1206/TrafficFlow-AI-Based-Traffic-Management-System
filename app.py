from __future__ import annotations

import os
import subprocess
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import cv2
import imageio_ffmpeg
from flask import Flask, jsonify, send_from_directory
from flask import request as flask_request

from src.config import Settings
from src.database import ViolationRepository
from src.pipeline import TrafficPipeline

BASE_DIR = Path(__file__).resolve().parent
FRONTEND_DIST_DIR = BASE_DIR / "frontend" / "dist"

settings = Settings()
settings.ensure_directories()
repository = ViolationRepository(settings)

app = Flask(__name__, static_folder=None)
app.config["MAX_CONTENT_LENGTH"] = 2 * 1024 * 1024 * 1024  # 2 GB upload cap
app.config["SEND_FILE_MAX_AGE_DEFAULT"] = 0

RUN_CACHE: dict[str, dict[str, Any]] = {}
JOB_CACHE: dict[str, dict[str, Any]] = {}
RUN_LOCK = threading.Lock()
JOB_LOCK = threading.Lock()
EXECUTOR = ThreadPoolExecutor(max_workers=1)
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


@app.after_request
def add_no_cache_headers(response):
    response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
    response.headers["Pragma"] = "no-cache"
    response.headers["Expires"] = "0"
    return response


def _safe_filename(filename: str) -> str:
    keep = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_.")
    cleaned = "".join(char if char in keep else "_" for char in filename)
    return cleaned or f"upload_{int(time.time())}.mp4"


def _is_image_upload(upload) -> bool:
    suffix = Path(upload.filename or "").suffix.lower()
    if suffix in IMAGE_EXTENSIONS:
        return True
    mime = (upload.mimetype or "").lower()
    return mime.startswith("image/")


def _image_to_video_clip(image_path: Path, fps: int = 25, seconds: int = 4) -> Path:
    image = cv2.imread(str(image_path))
    if image is None or image.size == 0:
        raise ValueError("Could not decode image. Use a valid JPG/PNG/WebP image.")
    h, w = image.shape[:2]
    clip_path = image_path.with_name(f"{image_path.stem}_imageclip.mp4")
    writer = cv2.VideoWriter(str(clip_path), cv2.VideoWriter_fourcc(*"mp4v"), float(fps), (w, h))
    if not writer.isOpened():
        raise ValueError("Could not create processing clip from image.")
    total_frames = max(1, int(fps * seconds))
    for _ in range(total_frames):
        writer.write(image)
    writer.release()
    return clip_path


def _prepare_upload_source(upload, source_path: Path) -> Path:
    if _is_image_upload(upload):
        return _image_to_video_clip(source_path)
    return _normalize_input_video(source_path)


def _normalize_input_video(source_path: Path) -> Path:
    """Convert uploaded videos to a broadly compatible MP4 for decoding robustness."""
    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    normalized_path = source_path.with_name(f"{source_path.stem}_normalized.mp4")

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
            "-an",
            str(normalized_path),
        ],
        [
            ffmpeg_exe,
            "-y",
            "-i",
            str(source_path),
            "-c:v",
            "mpeg4",
            "-q:v",
            "5",
            "-an",
            str(normalized_path),
        ],
    ]

    for command in commands:
        try:
            result = subprocess.run(command, capture_output=True, text=True, check=False)
            if result.returncode == 0 and normalized_path.exists() and normalized_path.stat().st_size > 0:
                return normalized_path
        except Exception:
            continue

    return source_path


def _normalize_violations(records: list[dict]) -> list[dict]:
    normalized: list[dict] = []
    for record in records:
        speed = record.get("speed")
        snapshot_path = str(record.get("snapshot_path", ""))
        snapshot_name = Path(snapshot_path).name if snapshot_path else "[NO EVIDENCE]"
        # Check if evidence file exists
        has_evidence = snapshot_path and (settings.evidence_dir / snapshot_name).exists()
        normalized.append(
            {
                "violation_type": str(record.get("violation_type", "-")),
                "speed_text": "--" if speed is None else f"{float(speed):.2f} km/h",
                "plate_number": str(record.get("plate_number", "UNREADABLE") or "UNREADABLE"),
                "timestamp": str(record.get("timestamp", "-")),
                "snapshot_name": snapshot_name,
                "has_evidence": has_evidence,
            }
        )
    return normalized


def _prune_directory_files(directory: Path, keep_count: int) -> None:
    if keep_count <= 0:
        keep_count = 1
    if not directory.exists():
        return
    files = [item for item in directory.iterdir() if item.is_file()]
    files.sort(key=lambda item: item.stat().st_mtime, reverse=True)
    for stale in files[keep_count:]:
        try:
            stale.unlink(missing_ok=True)
        except Exception:
            continue


def _prune_run_cache(keep_count: int) -> None:
    if keep_count <= 0:
        keep_count = 1
    with RUN_LOCK:
        items = list(RUN_CACHE.items())
        if len(items) <= keep_count:
            return
        items.sort(key=lambda pair: float(pair[1].get("created_at", 0.0)), reverse=True)
        for run_id, _ in items[keep_count:]:
            RUN_CACHE.pop(run_id, None)


def _apply_retention_policy() -> None:
    keep = max(20, min(30, settings.artifact_retention_count))
    _prune_directory_files(settings.inputs_dir, keep)
    _prune_directory_files(settings.outputs_dir, keep)
    _prune_directory_files(settings.evidence_dir, keep)
    _prune_run_cache(max(10, min(60, settings.run_cache_size)))


def _has_existing_evidence(record: dict[str, Any]) -> bool:
    """Check if evidence file still exists on disk"""
    snapshot_path = str(record.get("snapshot_path", "")).strip()
    if not snapshot_path:
        return False
    name = Path(snapshot_path).name
    return (settings.evidence_dir / name).exists()


def _get_evidence_path_if_exists(record: dict[str, Any]) -> str:
    """Get evidence path if file exists, otherwise return indicator"""
    snapshot_path = str(record.get("snapshot_path", "")).strip()
    if not snapshot_path:
        return "[EVIDENCE DELETED]"
    name = Path(snapshot_path).name
    if (settings.evidence_dir / name).exists():
        return name
    return f"[DELETED: {name}]"


def _set_job(job_id: str, **fields: Any) -> None:
    with JOB_LOCK:
        job = JOB_CACHE.get(job_id)
        if job is None:
            return
        job.update(fields)


def _save_run(result, run_id: str) -> None:
    with RUN_LOCK:
        RUN_CACHE[run_id] = {
            "violations": result.violations,
            "output_video_name": Path(result.output_video_path).name,
            "processed_frames": result.processed_frames,
            "fps": result.fps,
            "total_frames": result.total_frames,
            "model_status": result.model_status,
            "created_at": time.time(),
        }


def _run_pipeline_job(
    job_id: str,
    source: int | str,
    output_name: str,
    max_frames: int | None = None,
) -> None:
    try:
        _set_job(job_id, status="processing", message="Initializing models...")
        pipeline = TrafficPipeline(settings)

        def on_frame(_: Any, frame_idx: int, total_frames: int) -> None:
            if total_frames > 0:
                progress = max(0.0, min(100.0, (frame_idx / total_frames) * 100))
            elif max_frames and max_frames > 0:
                progress = max(0.0, min(99.0, (frame_idx / max_frames) * 100))
            else:
                progress = 0.0
            _set_job(
                job_id,
                processed_frames=frame_idx,
                total_frames=total_frames,
                progress=progress,
                message=f"Processing frame {frame_idx}" + (f" / {total_frames}" if total_frames > 0 else ""),
            )

        result = pipeline.run(source=source, output_name=output_name, frame_callback=on_frame, max_frames=max_frames)
        run_id = uuid.uuid4().hex
        _save_run(result, run_id)
        _apply_retention_policy()
        _set_job(
            job_id,
            status="done",
            progress=100.0,
            message="Completed",
            run_id=run_id,
            processed_frames=result.processed_frames,
            total_frames=result.total_frames,
        )
    except Exception as exc:  # noqa: BLE001
        _set_job(job_id, status="error", message=str(exc), error=str(exc))


def _run_payload(run_id: str, data: dict[str, Any]) -> dict[str, Any]:
    model_status = data.get("model_status", {})
    info_text = (
        f"Processed frames: {data.get('processed_frames', 0)}"
        f" | Source FPS: {float(data.get('fps', 0.0)):.2f}"
        f" | MongoDB: {str(model_status.get('mongodb', 'disabled'))}"
    )
    return {
        "run_id": run_id,
        "title": "Traffic Monitoring Dashboard",
        "info_text": info_text,
        "output_video_name": data.get("output_video_name"),
        "violations": _normalize_violations(data.get("violations", [])),
    }


@app.get("/api/health")
def health():
    return jsonify({"ok": True})


@app.post("/api/start-upload")
def start_upload():
    upload = flask_request.files.get("video")
    if upload is None or not upload.filename:
        return jsonify({"ok": False, "error": "Select a traffic video or image file before uploading."}), 400

    safe_name = _safe_filename(upload.filename)
    source_path = settings.inputs_dir / f"{int(time.time())}_{safe_name}"
    upload.save(str(source_path))
    try:
        normalized_source_path = _prepare_upload_source(upload, source_path)
    except ValueError as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400
    except Exception:
        return jsonify({"ok": False, "error": "Unable to process uploaded file."}), 400

    job_id = uuid.uuid4().hex
    with JOB_LOCK:
        JOB_CACHE[job_id] = {
            "status": "queued",
            "progress": 0.0,
            "message": "Queued",
            "processed_frames": 0,
            "total_frames": 0,
            "run_id": None,
            "error": None,
            "created_at": time.time(),
        }
    EXECUTOR.submit(_run_pipeline_job, job_id, str(normalized_source_path), normalized_source_path.stem, None)
    return jsonify({"ok": True, "job_id": job_id}), 202


@app.post("/api/start-live")
def start_live():
    job_id = uuid.uuid4().hex
    with JOB_LOCK:
        JOB_CACHE[job_id] = {
            "status": "queued",
            "progress": 0.0,
            "message": "Queued",
            "processed_frames": 0,
            "total_frames": 0,
            "run_id": None,
            "error": None,
            "created_at": time.time(),
        }
    EXECUTOR.submit(_run_pipeline_job, job_id, 0, "live_camera", 1800)
    return jsonify({"ok": True, "job_id": job_id}), 202


@app.get("/api/status/<job_id>")
def job_status(job_id: str):
    with JOB_LOCK:
        job = JOB_CACHE.get(job_id)
        if job is None:
            return jsonify({"ok": False, "error": "Job not found"}), 404
        payload = dict(job)
    return jsonify({"ok": True, **payload})


@app.get("/api/run/<run_id>")
def run_details(run_id: str):
    with RUN_LOCK:
        data = RUN_CACHE.get(run_id)
    if data is None:
        return jsonify({"ok": False, "error": "Run not found"}), 404
    return jsonify({"ok": True, **_run_payload(run_id, data)})


@app.get("/api/history")
def history():
    try:
        limit = int(flask_request.args.get("limit", "100"))
    except ValueError:
        limit = 100
    keep = max(20, min(30, settings.artifact_retention_count))
    limit = max(1, min(limit, keep))

    fetch_limit = max(limit * 10, 100)
    records = repository.recent(limit=fetch_limit, query={"speed_engine_version": {"$exists": True}})
    if not records:
        records = repository.recent(limit=fetch_limit)
    # FIXED: Show ALL records from MongoDB, even if evidence files are deleted
    # Evidence status is indicated in the snapshot_name (e.g., "[DELETED] filename.jpg")
    records = records[:limit]
    return jsonify(
        {
            "ok": True,
            "title": "Traffic Monitoring Dashboard",
            "info_text": "Showing all MongoDB violation history. Records with [DELETED] indicate missing evidence files.",
            "output_video_name": None,
            "violations": _normalize_violations(records),
        }
    )


@app.get("/evidence/<path:filename>")
def serve_evidence(filename: str):
    return send_from_directory(settings.evidence_dir, filename)


@app.get("/outputs/<path:filename>")
def serve_output(filename: str):
    return send_from_directory(settings.outputs_dir, filename)


@app.get("/", defaults={"path": ""})
@app.get("/<path:path>")
def serve_react(path: str):
    if not FRONTEND_DIST_DIR.exists():
        return (
            "Frontend build not found. Run: cd frontend && npm install && npm run build",
            500,
        )

    requested = FRONTEND_DIST_DIR / path
    if path and requested.exists() and requested.is_file():
        return send_from_directory(FRONTEND_DIST_DIR, path)
    return send_from_directory(FRONTEND_DIST_DIR, "index.html")


if __name__ == "__main__":
    host = os.getenv("HOST", "127.0.0.1")
    port = int(os.getenv("PORT", "5000"))
    app.run(host=host, port=port, debug=False)
