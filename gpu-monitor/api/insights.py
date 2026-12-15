"""NVIDIA insights for every GPU, all the time.

A background sampler runs nvidia-smi on a fixed interval for every card
(power, temperature, util, memory, clocks, PCIe). CUPTI probe rows are
joined from the collector snapshot when present. This is not an nsys/ncu
capture — those are offline traces.
"""

from __future__ import annotations

import csv
import io
import json
import os
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

SNAPSHOT = Path(os.environ.get("GPUOBS_SNAPSHOT", "/tmp/gpuobs.snapshot.json"))
SAMPLE_INTERVAL_S = float(os.environ.get("GPUOBS_INSIGHTS_INTERVAL", "1.0"))

_QUERY = (
    "index,name,utilization.gpu,utilization.memory,"
    "memory.used,memory.total,temperature.gpu,"
    "power.draw,power.limit,"
    "clocks.sm,clocks.mem,"
    "pcie.link.gen.gpucurrent,pcie.link.width.current,"
    "clocks_event_reasons.gpu_idle,clocks_event_reasons.sw_power_cap,"
    "clocks_event_reasons.hw_slowdown"
)

_lock = threading.Lock()
_by_index: dict[int, dict[str, Any]] = {}
_last_error: str | None = None
_updated_at: float = 0.0
_started = False


def _parse_number(raw: str) -> float | int | None:
    text = (raw or "").strip()
    if not text or text.upper() in {"N/A", "[N/A]", "NOT SUPPORTED"}:
        return None
    text = text.replace(" MiB", "").replace(" W", "").replace(" %", "").replace(" MHz", "")
    try:
        if "." in text:
            return float(text)
        return int(text)
    except ValueError:
        return None


def _row_to_sample(row: list[str]) -> dict[str, Any]:
    def cell(i: int) -> str:
        return row[i].strip() if i < len(row) else ""

    idle = cell(13).lower()
    sw_cap = cell(14).lower()
    hw_slow = cell(15).lower()
    return {
        "source": "nvidia-smi",
        "ok": True,
        "index": _parse_number(cell(0)),
        "name": cell(1),
        "utilization": {
            "gpu_percent": _parse_number(cell(2)),
            "memory_percent": _parse_number(cell(3)),
        },
        "memory": {
            "used_mib": _parse_number(cell(4)),
            "total_mib": _parse_number(cell(5)),
        },
        "temperature_c": _parse_number(cell(6)),
        "power": {
            "draw_w": _parse_number(cell(7)),
            "limit_w": _parse_number(cell(8)),
        },
        "clocks": {
            "sm_mhz": _parse_number(cell(9)),
            "memory_mhz": _parse_number(cell(10)),
        },
        "pcie": {
            "gen": _parse_number(cell(11)),
            "width": _parse_number(cell(12)),
        },
        "throttle": {
            "gpu_idle": idle == "active",
            "sw_power_cap": sw_cap == "active",
            "hw_slowdown": hw_slow == "active",
        },
    }


def sample_all_gpus() -> dict[int, dict[str, Any]]:
    """One nvidia-smi pass over every GPU. Returns map of NVML index -> sample."""
    global _last_error
    result = subprocess.run(
        [
            "nvidia-smi",
            f"--query-gpu={_QUERY}",
            "--format=csv,noheader,nounits",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        _last_error = (result.stderr or result.stdout or "nvidia-smi failed").strip()[-500:]
        return {}

    out: dict[int, dict[str, Any]] = {}
    reader = csv.reader(io.StringIO(result.stdout.strip()))
    for row in reader:
        if not row:
            continue
        sample = _row_to_sample(row)
        index = sample.get("index")
        if isinstance(index, (int, float)):
            out[int(index)] = sample
    _last_error = None
    return out


def sample_gpu(gpu_index: int) -> dict[str, Any]:
    """Latest cached sample for one GPU, or a live one-shot if the cache is empty."""
    ensure_sampler()
    with _lock:
        cached = _by_index.get(gpu_index)
        if cached is not None:
            return dict(cached)
    # First request before the sampler has ticked.
    all_samples = sample_all_gpus()
    with _lock:
        _by_index.update(all_samples)
    sample = all_samples.get(gpu_index)
    if sample is not None:
        return sample
    return {
        "source": "nvidia-smi",
        "ok": False,
        "error": _last_error or f"GPU {gpu_index} not reported by nvidia-smi",
    }


def probe_for_gpu(gpu_index: int) -> dict[str, Any]:
    """CUPTI probe summary for processes currently on this GPU."""
    if not SNAPSHOT.is_file():
        return {"allocations": [], "kernels_recent": [], "process_count": 0}
    try:
        data = json.loads(SNAPSHOT.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {"allocations": [], "kernels_recent": [], "process_count": 0}

    gpus = data.get("gpus") or []
    target = next((g for g in gpus if g.get("index") == gpu_index), None)
    if not target:
        return {"allocations": [], "kernels_recent": [], "process_count": 0}

    allocations: list[dict[str, Any]] = []
    kernels: list[dict[str, Any]] = []
    for proc in target.get("processes") or []:
        probe = proc.get("probe") or {}
        for alloc in probe.get("allocations") or []:
            row = dict(alloc)
            row["pid"] = proc.get("pid")
            allocations.append(row)
        for kern in probe.get("kernels_recent") or []:
            row = dict(kern)
            row["pid"] = proc.get("pid")
            kernels.append(row)

    kernels.sort(key=lambda k: k.get("end_ns") or 0, reverse=True)
    return {
        "process_count": len(target.get("processes") or []),
        "allocations": allocations[:40],
        "kernels_recent": kernels[:30],
        "nvml_used_bytes": (target.get("memory") or {}).get("used_bytes"),
        "nvml_util_gpu": (target.get("utilization") or {}).get("gpu_percent"),
    }


def gather(gpu_index: int) -> dict[str, Any]:
    smi = sample_gpu(gpu_index)
    probe = probe_for_gpu(gpu_index)
    util = ((smi.get("utilization") or {}).get("gpu_percent")) if smi.get("ok") else None
    busy = bool(
        (isinstance(util, (int, float)) and util >= 5)
        or probe.get("kernels_recent")
    )
    return {
        "nvidia_smi": smi,
        "cupti": probe,
        "busy": busy,
    }


def all_insights() -> dict[str, Any]:
    """Snapshot of every GPU's latest nvidia-smi sample."""
    ensure_sampler()
    with _lock:
        samples = {str(k): dict(v) for k, v in _by_index.items()}
        return {
            "source": "nvidia-smi",
            "updated_at": _updated_at,
            "error": _last_error,
            "gpus": samples,
        }


def attach_to_snapshot(data: dict[str, Any]) -> dict[str, Any]:
    """Merge continuous nvidia-smi samples onto each GPU row in the collector snapshot."""
    ensure_sampler()
    with _lock:
        samples = dict(_by_index)
        err = _last_error
        updated = _updated_at
    gpus = data.get("gpus")
    if isinstance(gpus, list):
        for gpu in gpus:
            if not isinstance(gpu, dict):
                continue
            index = gpu.get("index")
            if isinstance(index, int) and index in samples:
                gpu["nvidia_smi"] = samples[index]
            elif isinstance(index, int):
                gpu["nvidia_smi"] = {
                    "source": "nvidia-smi",
                    "ok": False,
                    "error": err or "not sampled yet",
                }
    data["insights_updated_at"] = updated
    if err:
        data["insights_error"] = err
    return data


def _sampler_loop() -> None:
    global _updated_at
    while True:
        samples = sample_all_gpus()
        with _lock:
            if samples:
                _by_index.clear()
                _by_index.update(samples)
            _updated_at = time.time()
        time.sleep(max(0.5, SAMPLE_INTERVAL_S))


def ensure_sampler() -> None:
    global _started
    if _started:
        return
    with _lock:
        if _started:
            return
        _started = True
        thread = threading.Thread(target=_sampler_loop, name="gpuobs-nvidia-smi", daemon=True)
        thread.start()


# Start as soon as the module is imported by the API.
ensure_sampler()
