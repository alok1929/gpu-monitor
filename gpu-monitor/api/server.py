"""FastAPI front for the GPU observer.

Serves the latest collector snapshot, the ready-model catalogue, and
load/stop for one model on one GPU. Launch rows carry lifecycle state
(loading / active / inactive / unloading) and NVIDIA insights.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from config import get_model, models_as_dicts
from insights import attach_to_snapshot, gather
from launcher import LAUNCHER

ROOT = Path(__file__).resolve().parent
STATIC = ROOT / "static"
SNAPSHOT = Path(os.environ.get("GPUOBS_SNAPSHOT", "/tmp/gpuobs.snapshot.json"))

app = FastAPI(title="gpuobs", version="0.1.0")


class LoadBody(BaseModel):
    model_id: str = Field(..., min_length=1)


class DeployBody(BaseModel):
    gpu_index: int = Field(..., ge=0)


def _launches_payload() -> dict[str, Any]:
    launches = {}
    for index, state in LAUNCHER.state().items():
        launches[str(index)] = state.as_dict()
    return launches


def _read_snapshot() -> dict[str, Any]:
    if not SNAPSHOT.is_file():
        data: dict[str, Any] = {"source": "gpuobs_collect", "gpus": [], "available": False}
    else:
        try:
            parsed = json.loads(SNAPSHOT.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise HTTPException(status_code=503, detail=f"snapshot unreadable: {exc}") from exc
        if not isinstance(parsed, dict):
            raise HTTPException(status_code=503, detail="snapshot is not an object")
        data = parsed
        data["available"] = True
    data["launches"] = _launches_payload()
    # nvidia-smi temp/power/util for every GPU, sampled continuously in-process.
    return attach_to_snapshot(data)


@app.get("/api/snapshot")
def api_snapshot() -> dict[str, Any]:
    return _read_snapshot()


@app.get("/api/models")
def api_models() -> dict[str, Any]:
    return {"object": "list", "data": models_as_dicts()}


@app.get("/api/gpus/{gpu_index}/insights")
def api_insights(gpu_index: int) -> dict[str, Any]:
    launch = LAUNCHER.state_for(gpu_index)
    payload = gather(gpu_index)
    return {
        "gpu_index": gpu_index,
        "launch": launch.as_dict() if launch else None,
        "insights": launch.insights if launch and launch.insights else payload,
    }


def _launch_response(state: Any) -> dict[str, Any]:
    out = state.as_dict()
    out["log_tail"] = state.last_log[-2000:]
    return out


@app.post("/api/models/{model_id}/deploy")
def api_deploy_model(model_id: str, body: DeployBody) -> dict[str, Any]:
    """Deploy one catalogue model onto the GPU the caller picked."""
    model = get_model(model_id)
    if model is None:
        raise HTTPException(status_code=404, detail=f"unknown or not-ready model: {model_id}")
    try:
        state = LAUNCHER.load(body.gpu_index, model)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    return _launch_response(state)


@app.post("/api/gpus/{gpu_index}/load")
def api_load(gpu_index: int, body: LoadBody) -> dict[str, Any]:
    model = get_model(body.model_id)
    if model is None:
        raise HTTPException(status_code=404, detail=f"unknown or not-ready model: {body.model_id}")
    try:
        state = LAUNCHER.load(gpu_index, model)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    return _launch_response(state)


@app.post("/api/gpus/{gpu_index}/stop")
def api_stop(gpu_index: int) -> dict[str, Any]:
    state = LAUNCHER.stop(gpu_index)
    if state is None:
        return {"gpu_index": gpu_index, "status": "inactive"}
    return _launch_response(state)


@app.get("/")
def index() -> FileResponse:
    page = STATIC / "index.html"
    if not page.is_file():
        raise HTTPException(status_code=404, detail="index.html missing")
    return FileResponse(page)


app.mount("/static", StaticFiles(directory=str(STATIC)), name="static")


def main() -> None:
    import uvicorn

    host = os.environ.get("GPUOBS_API_HOST", "0.0.0.0")
    port = int(os.environ.get("GPUOBS_API_PORT", "8200"))
    uvicorn.run("server:app", host=host, port=port, reload=False)


if __name__ == "__main__":
    main()
