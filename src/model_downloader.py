from __future__ import annotations

import shutil
from pathlib import Path
from typing import Dict

from huggingface_hub import hf_hub_download

MODEL_SPECS = {
    "helmet": {
        "repo_id": "JarvanLee/yolov8-helmet-violation-detection",
        "filename": "weights/best.pt",
        "target_name": "helmet_best.pt",
    },
    "plate": {
        "repo_id": "orionwambert/yolov8-license-plate-detection",
        "filename": "best.pt",
        "target_name": "license_plate_best.pt",
    },
}


def download_required_models(models_dir: Path) -> Dict[str, str]:
    models_dir.mkdir(parents=True, exist_ok=True)
    status: Dict[str, str] = {}
    for key, spec in MODEL_SPECS.items():
        target = models_dir / spec["target_name"]
        try:
            downloaded = hf_hub_download(
                repo_id=spec["repo_id"],
                filename=spec["filename"],
            )
            shutil.copy2(downloaded, target)
            status[key] = str(target)
        except Exception as exc:  # noqa: BLE001
            status[key] = f"ERROR: {exc}"
    return status
