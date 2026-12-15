"""Start or stop one model-server slot on a chosen GPU.

Lifecycle states for a UI-managed launch:

  loading    deployed, but no successful model request yet
  active     a real serve request returned 200, and the GPU is busy
  inactive   a real serve request returned 200, and the GPU is idle
  unloading  compose down in progress
  error      deploy or runtime failure (kept until replaced)

"/health" alone never marks a model loaded. Loading ends only after a
slot request (speech / chat / transcription) returns HTTP 200.

Uses docker/podman compose the way model-server/compose-files.sh builds the
file list, limited to a single slot. A generated override mounts the CUPTI
probe and pins NVIDIA_VISIBLE_DEVICES to the chosen index.
"""

from __future__ import annotations

import os
import stat
import subprocess
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from config import MODEL_SERVER, ModelInfo, ROOT
from insights import gather

BUILD_DIR = ROOT / "build"
INJECT_SO = BUILD_DIR / "libgpuobs_inject.so"
OVERRIDE_DIR = ROOT / "api" / ".runtime"
DEFAULT_SINK = os.environ.get("GPUOBS_SINK", "/tmp/gpuobs.sock")

SLOT_PORTS = {"stt": 8001, "tts": 8002, "llm": 8003}
LIFECYCLE = ("loading", "active", "inactive", "unloading", "error")


def _compose_bin() -> list[str]:
    """Prefer docker compose; fall back to podman compose on hosts without docker."""
    for candidate in (("docker", "compose"), ("podman", "compose")):
        result = subprocess.run(
            [candidate[0], "compose", "version"],
            capture_output=True,
            check=False,
        )
        if result.returncode == 0:
            return list(candidate)
    raise RuntimeError("neither `docker compose` nor `podman compose` is available")


def _container_runtime() -> str:
    compose = _compose_bin()
    return "podman" if compose[0] == "podman" or "podman" in compose[0] else "docker"


@dataclass
class LaunchState:
    gpu_index: int
    model_id: str
    slot: str
    project: str
    container_name: str
    status: str = "loading"
    error: str | None = None
    last_log: str = ""
    health_code: int | None = None
    serve_code: int | None = None
    served_ok: bool = False
    last_serve_at: float = 0.0
    insights: dict[str, Any] = field(default_factory=dict)
    updated_at: float = field(default_factory=time.time)

    def as_dict(self) -> dict[str, Any]:
        return {
            "gpu_index": self.gpu_index,
            "model_id": self.model_id,
            "slot": self.slot,
            "project": self.project,
            "container_name": self.container_name,
            "status": self.status,
            "error": self.error,
            "health_code": self.health_code,
            "serve_code": self.serve_code,
            "served_ok": self.served_ok,
            "insights": self.insights,
            "updated_at": self.updated_at,
        }


@dataclass
class Launcher:
    _lock: threading.Lock = field(default_factory=threading.Lock)
    _by_gpu: dict[int, LaunchState] = field(default_factory=dict)
    _watcher_started: bool = False

    def __post_init__(self) -> None:
        self._adopt_existing()
        self._ensure_watcher()

    def _ensure_watcher(self) -> None:
        if self._watcher_started:
            return
        self._watcher_started = True
        thread = threading.Thread(target=self._watch_loop, name="gpuobs-watch", daemon=True)
        thread.start()

    def _adopt_existing(self) -> None:
        """Re-attach to gpuobs-gpuN-slot containers left from a previous API process."""
        runtime = _container_runtime()
        result = subprocess.run(
            [runtime, "ps", "--format", "{{.Names}}"],
            capture_output=True,
            text=True,
            check=False,
        )
        if result.returncode != 0:
            return
        for name in (result.stdout or "").splitlines():
            name = name.strip()
            if not name.startswith("gpuobs-gpu") or name.count("-") < 2:
                continue
            # gpuobs-gpu0-tts
            try:
                _, gpu_part, slot = name.split("-", 2)
                gpu_index = int(gpu_part.removeprefix("gpu"))
            except ValueError:
                continue
            if slot not in SLOT_PORTS:
                continue
            model_id = self._model_id_from_container(runtime, name) or f"unknown-{slot}"
            state = LaunchState(
                gpu_index=gpu_index,
                model_id=model_id,
                slot=slot,
                project=f"gpuobs-gpu{gpu_index}",
                container_name=name,
                status="loading",
            )
            with self._lock:
                self._by_gpu[gpu_index] = state

    @staticmethod
    def _model_id_from_container(runtime: str, name: str) -> str | None:
        result = subprocess.run(
            [runtime, "inspect", "-f", "{{range .Config.Env}}{{println .}}{{end}}", name],
            capture_output=True,
            text=True,
            check=False,
        )
        if result.returncode != 0:
            return None
        for line in (result.stdout or "").splitlines():
            for key in ("TTS_MODEL=", "STT_MODEL=", "LLM_MODEL=", "MAYA_MODEL_NAME="):
                if line.startswith(key) and line.split("=", 1)[1].strip():
                    return line.split("=", 1)[1].strip()
        # Fall back to image tag voicera/model-tts:maya2-native
        img = subprocess.run(
            [runtime, "inspect", "-f", "{{.Config.Image}}", name],
            capture_output=True,
            text=True,
            check=False,
        )
        image = (img.stdout or "").strip()
        if ":" in image:
            return image.rsplit(":", 1)[-1]
        return None

    def state(self) -> dict[int, LaunchState]:
        with self._lock:
            return dict(self._by_gpu)

    def state_for(self, gpu_index: int) -> LaunchState | None:
        with self._lock:
            return self._by_gpu.get(gpu_index)

    def load(self, gpu_index: int, model: ModelInfo) -> LaunchState:
        if gpu_index < 0:
            raise ValueError("gpu_index must be >= 0")
        if not model.folder.is_dir():
            raise FileNotFoundError(f"model folder missing: {model.folder}")
        if not (model.folder / "Dockerfile").is_file():
            raise FileNotFoundError(f"Dockerfile missing in {model.folder}")
        self._require_weights(model)

        project = f"gpuobs-gpu{gpu_index}"
        container_name = f"{project}-{model.slot}"
        with self._lock:
            existing = self._by_gpu.get(gpu_index)
            if existing is not None and existing.status in (
                "loading",
                "active",
                "inactive",
            ):
                self._stop_locked(existing)
            state = LaunchState(
                gpu_index=gpu_index,
                model_id=model.id,
                slot=model.slot,
                project=project,
                container_name=container_name,
                status="loading",
            )
            self._by_gpu[gpu_index] = state

        try:
            self._compose_up(state, model)
            with self._lock:
                state.status = "loading"
                state.error = None
                state.updated_at = time.time()
            self._refresh_one(state)
        except Exception as exc:  # noqa: BLE001 - surface any compose failure to the card
            with self._lock:
                state.status = "error"
                state.error = str(exc)
                state.updated_at = time.time()
            raise
        return state

    def stop(self, gpu_index: int) -> LaunchState | None:
        with self._lock:
            state = self._by_gpu.get(gpu_index)
            if state is None:
                return None
            state.status = "unloading"
            state.updated_at = time.time()
            self._stop_locked(state)
            # Finished unloading — drop from the live map so the card goes idle.
            self._by_gpu.pop(gpu_index, None)
            state.status = "inactive"
            state.updated_at = time.time()
            return state

    def _watch_loop(self) -> None:
        while True:
            try:
                launches = list(self.state().values())
                for state in launches:
                    if state.status in ("unloading", "error"):
                        continue
                    self._refresh_one(state)
            except Exception:  # noqa: BLE001 - watcher must not die
                pass
            time.sleep(1.5)

    def _refresh_one(self, state: LaunchState) -> None:
        if state.status == "unloading":
            return
        if not self._container_running(state):
            with self._lock:
                if self._by_gpu.get(state.gpu_index) is state and state.status != "unloading":
                    state.status = "loading"
                    state.health_code = None
                    state.updated_at = time.time()
            return

        insights = gather(state.gpu_index)
        health = self._http_code(state, "GET", "/health", None, timeout_s=3)

        # Stay in loading until a real model request returns 200. Do not trust /health.
        serve_code = state.serve_code
        if not state.served_ok:
            now = time.time()
            # Back off while weights load so we do not stack inference probes.
            if now - state.last_serve_at >= 5.0:
                serve_code = self._serve_probe(state)
                with self._lock:
                    if self._by_gpu.get(state.gpu_index) is state:
                        state.last_serve_at = now
                        state.serve_code = serve_code
                        if serve_code == 200:
                            state.served_ok = True
                            state.error = None

        with self._lock:
            current = self._by_gpu.get(state.gpu_index)
            if current is None or current is not state:
                return
            if state.status == "unloading":
                return
            state.health_code = health
            state.insights = insights
            state.updated_at = time.time()
            if state.served_ok:
                state.status = "active" if insights.get("busy") else "inactive"
                state.error = None
            else:
                state.status = "loading"

    def _container_running(self, state: LaunchState) -> bool:
        runtime = _container_runtime()
        inspect = subprocess.run(
            [runtime, "inspect", "-f", "{{.State.Running}}", state.container_name],
            capture_output=True,
            text=True,
            check=False,
        )
        return inspect.returncode == 0 and inspect.stdout.strip().lower() in {"true", "1"}

    @staticmethod
    def _require_weights(model: ModelInfo) -> None:
        """Fail deploy early when the bind-mounted weights tree is empty."""
        if model.id != "maya2-native":
            return
        models_root = model.folder / "models"
        required = [
            models_root / "maya2-native" / "maya3_config.json",
            models_root / "mimi" / "model.safetensors",
            models_root / "ecapa" / "embedding_model.ckpt",
        ]
        missing = [str(p) for p in required if not p.is_file()]
        if missing:
            raise FileNotFoundError(
                "maya2-native weights missing under models/. Run "
                "model-server/tts/maya2-native/fetch.sh before deploy. "
                f"Missing: {', '.join(missing)}"
            )

    def _serve_probe(self, state: LaunchState) -> int | None:
        """Hit the slot's real serve endpoint. Only HTTP 200 means loaded."""
        port = SLOT_PORTS.get(state.slot, 8002)
        model = state.model_id
        if state.slot == "tts":
            # OpenAI speech shape. Voice omitted so the slot's default applies
            # (Maya maps blank/OpenAI names to MAYA_DEFAULT_VOICE).
            body = {
                "model": model,
                "input": "ok",
                "language": "en",
                "response_format": "pcm",
            }
            code, err = self._http_code_detail(state, "POST", "/v1/audio/speech", body, timeout_s=120)
            if err and code != 200:
                with self._lock:
                    if self._by_gpu.get(state.gpu_index) is state:
                        state.error = err[:500]
            return code
        if state.slot == "llm":
            body = {
                "model": model,
                "messages": [{"role": "user", "content": "ok"}],
                "max_tokens": 1,
            }
            code, err = self._http_code_detail(state, "POST", "/v1/chat/completions", body, timeout_s=120)
            if err and code != 200:
                with self._lock:
                    if self._by_gpu.get(state.gpu_index) is state:
                        state.error = err[:500]
            return code
        if state.slot == "stt":
            return self._stt_probe(state, port)
        code, _ = self._http_code_detail(state, "GET", "/health", None, timeout_s=3)
        return code

    def _stt_probe(self, state: LaunchState, port: int) -> int | None:
        runtime = _container_runtime()
        # 44-byte WAV header + a few zero frames of silence.
        script = f"""
import io, wave, urllib.request
buf = io.BytesIO()
with wave.open(buf, 'wb') as w:
    w.setnchannels(1); w.setsampwidth(2); w.setframerate(16000)
    w.writeframes(b'\\x00\\x00' * 1600)
audio = buf.getvalue()
boundary = 'gpuobsboundary'
body = b''.join([
    b'--' + boundary.encode() + b'\\r\\n',
    b'Content-Disposition: form-data; name="file"; filename="probe.wav"\\r\\n',
    b'Content-Type: audio/wav\\r\\n\\r\\n',
    audio, b'\\r\\n',
    b'--' + boundary.encode() + b'\\r\\n',
    b'Content-Disposition: form-data; name="model"\\r\\n\\r\\n',
    b'{state.model_id}\\r\\n',
    b'--' + boundary.encode() + b'--\\r\\n',
])
req = urllib.request.Request(
    'http://127.0.0.1:{port}/v1/audio/transcriptions',
    data=body,
    headers={{'Content-Type': 'multipart/form-data; boundary=' + boundary}},
    method='POST',
)
try:
    r = urllib.request.urlopen(req, timeout=60)
    print(r.status)
except Exception as e:
    code = getattr(e, 'code', None)
    print(code if code else 0)
"""
        return self._exec_python(state.container_name, script)

    def _http_code(
        self,
        state: LaunchState,
        method: str,
        path: str,
        body: dict[str, Any] | None,
        timeout_s: int,
    ) -> int | None:
        code, _ = self._http_code_detail(state, method, path, body, timeout_s)
        return code

    def _http_code_detail(
        self,
        state: LaunchState,
        method: str,
        path: str,
        body: dict[str, Any] | None,
        timeout_s: int,
    ) -> tuple[int | None, str | None]:
        port = SLOT_PORTS.get(state.slot, 8002)
        if body is None:
            script = f"""
import urllib.request
try:
    r = urllib.request.urlopen('http://127.0.0.1:{port}{path}', timeout={timeout_s})
    print(r.status)
    print('')
except Exception as e:
    code = getattr(e, 'code', None)
    print(code if code else 0)
    try:
        print(e.read().decode('utf-8', 'replace')[:800])
    except Exception:
        print(str(e)[:800])
"""
        else:
            import json as _json

            payload = _json.dumps(body)
            script = f"""
import urllib.request
data = {payload!r}.encode()
req = urllib.request.Request(
    'http://127.0.0.1:{port}{path}',
    data=data,
    headers={{'Content-Type': 'application/json'}},
    method='{method}',
)
try:
    r = urllib.request.urlopen(req, timeout={timeout_s})
    print(r.status)
    print('')
except Exception as e:
    code = getattr(e, 'code', None)
    print(code if code else 0)
    try:
        print(e.read().decode('utf-8', 'replace')[:800])
    except Exception:
        print(str(e)[:800])
"""
        return self._exec_python_detail(state.container_name, script)

    def _exec_python(self, container_name: str, script: str) -> int | None:
        code, _ = self._exec_python_detail(container_name, script)
        return code

    def _exec_python_detail(
        self, container_name: str, script: str
    ) -> tuple[int | None, str | None]:
        runtime = _container_runtime()
        for py in ("python", "python3"):
            result = subprocess.run(
                [runtime, "exec", container_name, py, "-c", script],
                capture_output=True,
                text=True,
                check=False,
            )
            # First line = status code; remainder = optional error body.
            out_lines = (result.stdout or "").splitlines()
            if not out_lines and result.returncode != 0:
                continue
            try:
                code = int(out_lines[0].strip())
            except (ValueError, IndexError):
                continue
            detail = "\n".join(out_lines[1:]).strip() or None
            if detail and "FileNotFoundError" in detail:
                # Pull the human message out of the OpenAI-shaped error JSON if present.
                try:
                    import json as _json

                    parsed = _json.loads(detail)
                    msg = ((parsed.get("error") or {}).get("message")) or detail
                    detail = str(msg)
                except Exception:
                    pass
            return code, detail
        return None, None

    def _stop_locked(self, state: LaunchState) -> None:
        compose = _compose_bin()
        files = self._compose_files(state.slot, state.model_id, state.gpu_index)
        # Include the override if it still exists so compose can resolve the project.
        override = OVERRIDE_DIR / f"inject-gpu{state.gpu_index}.yml"
        if override.is_file():
            files.extend(["-f", str(override.resolve())])
        cmd = [
            *compose,
            *files,
            "-p",
            state.project,
            "down",
            "--remove-orphans",
        ]
        result = subprocess.run(
            cmd,
            cwd=str(MODEL_SERVER),
            capture_output=True,
            text=True,
            check=False,
            env=self._env(state.gpu_index, state.slot, state.model_id),
        )
        state.last_log = (result.stdout or "") + (result.stderr or "")

    def _compose_up(self, state: LaunchState, model: ModelInfo) -> None:
        OVERRIDE_DIR.mkdir(parents=True, exist_ok=True)
        override = OVERRIDE_DIR / f"inject-gpu{state.gpu_index}.yml"
        override.write_text(
            self._override_yaml(model.slot, state.gpu_index, state.project),
            encoding="utf-8",
        )

        files = self._compose_files(model.slot, model.id, state.gpu_index)
        files.extend(["-f", str(override.resolve())])

        env = self._env(state.gpu_index, model.slot, model.id)
        compose = _compose_bin()
        cmd = [
            *compose,
            *files,
            "-p",
            state.project,
            "--profile",
            model.slot,
            "up",
            "-d",
            "--build",
            model.slot,
        ]
        result = subprocess.run(
            cmd,
            cwd=str(MODEL_SERVER),
            capture_output=True,
            text=True,
            check=False,
            env=env,
        )
        state.last_log = (result.stdout or "") + (result.stderr or "")
        if result.returncode != 0:
            raise RuntimeError(
                f"compose failed ({result.returncode}): {state.last_log[-4000:]}"
            )

    def _compose_files(self, slot: str, model_id: str, gpu_index: int) -> list[str]:
        files = ["-f", "compose.model-server.yml"]
        extra = Path(slot) / model_id / "compose.extra.yml"
        if (MODEL_SERVER / extra).is_file():
            files.extend(["-f", str(extra)])

        mps_pipe = Path(f"/tmp/nvidia-mps-gpu{gpu_index}")
        if (mps_pipe / "control").exists() or self._mps_daemon_running():
            files.extend(["-f", "compose.mps.yml"])
            slot_mps = Path(slot) / model_id / "compose.mps.yml"
            if (MODEL_SERVER / slot_mps).is_file():
                files.extend(["-f", str(slot_mps)])
        return files

    @staticmethod
    def _mps_daemon_running() -> bool:
        result = subprocess.run(
            ["pgrep", "-x", "nvidia-cuda-mps-control"],
            capture_output=True,
            check=False,
        )
        return result.returncode == 0

    def _env(self, gpu_index: int, slot: str, model_id: str) -> dict[str, str]:
        env = os.environ.copy()
        env["GPU_DEVICE_IDS"] = str(gpu_index)
        env[f"{slot.upper()}_GPU_DEVICE_IDS"] = str(gpu_index)
        env[f"{slot.upper()}_MODEL"] = model_id
        env["COMPOSE_PROFILES"] = slot
        for other in ("stt", "tts", "llm"):
            if other == slot:
                continue
            env[f"{other.upper()}_MODEL"] = ""
        env["GPUOBS_SINK"] = DEFAULT_SINK
        return env

    def _override_yaml(self, slot: str, gpu_index: int, project: str) -> str:
        inject = INJECT_SO.resolve()
        sink = Path(DEFAULT_SINK)
        volume_lines: list[str] = []
        env_lines = [
            f"      NVIDIA_VISIBLE_DEVICES: \"{gpu_index}\"\n",
            f"      GPUOBS_SINK: {sink}\n",
        ]
        if inject.is_file():
            volume_lines.append(f"      - {inject}:/gpuobs/libgpuobs_inject.so:ro\n")
            env_lines.insert(0, "      CUDA_INJECTION64_PATH: /gpuobs/libgpuobs_inject.so\n")
        if sink.exists() and stat.S_ISSOCK(sink.stat().st_mode):
            volume_lines.append(f"      - {sink}:{sink}\n")
        volumes_block = ("    volumes:\n" + "".join(volume_lines)) if volume_lines else ""
        return (
            f"# Generated by gpu-monitor API. Do not edit.\n"
            f"services:\n"
            f"  {slot}:\n"
            f"    container_name: {project}-{slot}\n"
            f"    environment:\n"
            f"{''.join(env_lines)}"
            f"{volumes_block}"
        )


LAUNCHER = Launcher()
