"""Ready models from model-server/models.yaml.

The API imports this module. Planned entries stay out of the load list.
There is no second hand-written catalogue.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parent.parent
MODEL_SERVER = ROOT / "model-server"
MODELS_YAML = MODEL_SERVER / "models.yaml"
SLOTS = ("stt", "tts", "llm")


@dataclass(frozen=True)
class ModelInfo:
    id: str
    name: str
    slot: str
    folder: Path
    runtime: str | None = None
    status: str = "ready"

    @property
    def env_key(self) -> str:
        return f"{self.slot.upper()}_MODEL"


def _load_yaml() -> dict[str, Any]:
    if not MODELS_YAML.is_file():
        raise FileNotFoundError(
            f"models catalogue missing at {MODELS_YAML}. "
            "Expected model-server/models.yaml at the repo root."
        )
    with MODELS_YAML.open(encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    if not isinstance(data, dict):
        raise ValueError(f"{MODELS_YAML} must be a mapping of slot -> list")
    return data


def list_ready_models() -> list[ModelInfo]:
    data = _load_yaml()
    out: list[ModelInfo] = []
    for slot in SLOTS:
        rows = data.get(slot) or []
        if not isinstance(rows, list):
            continue
        for row in rows:
            if not isinstance(row, dict):
                continue
            if row.get("status") != "ready":
                continue
            model_id = str(row.get("id") or "").strip()
            if not model_id:
                continue
            folder = MODEL_SERVER / slot / model_id
            out.append(
                ModelInfo(
                    id=model_id,
                    name=str(row.get("name") or model_id),
                    slot=slot,
                    folder=folder,
                    runtime=(str(row["runtime"]) if row.get("runtime") else None),
                    status="ready",
                )
            )
    return out


def get_model(model_id: str) -> ModelInfo | None:
    needle = model_id.strip()
    for model in list_ready_models():
        if model.id == needle:
            return model
    return None


def models_as_dicts() -> list[dict[str, Any]]:
    return [
        {
            "id": m.id,
            "name": m.name,
            "slot": m.slot,
            "folder": str(m.folder.relative_to(ROOT)),
            "runtime": m.runtime,
            "status": m.status,
            "folder_exists": m.folder.is_dir(),
            "has_dockerfile": (m.folder / "Dockerfile").is_file(),
        }
        for m in list_ready_models()
    ]
