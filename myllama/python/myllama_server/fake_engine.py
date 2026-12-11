"""Deterministic in-process fake engine for API tests (no GGUF)."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class _Job:
    id: int
    messages: List[Dict[str, str]]
    max_tokens: int
    stream: bool
    text: str = ""
    done: bool = False
    ok: bool = True
    error: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cancel: bool = False
    stream_chunks: List[str] = field(default_factory=list)
    stream_idx: int = 0
    stream_closed: bool = False


class FakeEngineProxy:
    """Drop-in stand-in for EngineProxy used by FastAPI tests."""

    def __init__(self, alias: str = "gemma3:1b", *, fail_submit: bool = False):
        self._alias = alias
        self._loaded = True
        self._fail_submit = fail_submit
        self._lock = threading.Lock()
        self._jobs: Dict[int, _Job] = {}
        self._next = 1
        self._metrics = {
            "total_requests": 0,
            "active_requests": 0,
            "queued_requests": 0,
            "completed_requests": 0,
            "failed_requests": 0,
            "cancelled_requests": 0,
            "peak_batch_size": 1,
            "last_batch_size": 1,
            "prefix_hits": 0,
            "prefix_misses": 0,
            "prefix_tokens_reused": 0,
            "prefix_publishes": 0,
            "prefix_evictions": 0,
            "prefill_ms": 0.0,
            "decode_ms": 0.0,
            "kv_blocks_allocated": 0,
            "kv_blocks_free": 0,
            "kv_bytes": 0,
            "kv_alloc_failures": 0,
            "model_loaded": True,
            "prefix_cache_enabled": False,
            "model_alias": alias,
        }

    def load_model(self) -> None:
        self._loaded = True

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    @property
    def model_alias(self) -> str:
        return self._alias

    def submit(
        self,
        messages: List[Dict[str, str]],
        *,
        model: str = "",
        max_tokens: int = 0,
        temperature: float = 0.0,
        top_p: float = 1.0,
        stop: Optional[List[str]] = None,
        stream: bool = False,
    ) -> int:
        del temperature, top_p, stop
        if self._fail_submit:
            raise RuntimeError("engine unavailable")
        if model and model != self._alias:
            raise RuntimeError(f"unknown model alias: {model}")
        user = " ".join(m["content"] for m in messages if m.get("role") == "user")
        reply = f"echo:{user}"[: max(1, max_tokens or 64)]
        with self._lock:
            jid = self._next
            self._next += 1
            job = _Job(
                id=jid,
                messages=messages,
                max_tokens=max_tokens or 64,
                stream=stream,
                text=reply,
                prompt_tokens=max(1, len(user.split())),
                completion_tokens=max(1, len(reply.split())),
            )
            if stream:
                # Incremental chunks (word-ish).
                words = reply.split(" ")
                job.stream_chunks = [(w + (" " if i < len(words) - 1 else "")) for i, w in enumerate(words)]
            self._jobs[jid] = job
            self._metrics["total_requests"] += 1
            self._metrics["last_batch_size"] = 1
            self._metrics["peak_batch_size"] = max(self._metrics["peak_batch_size"], 1)

        def _finish():
            time.sleep(0.02)
            with self._lock:
                j = self._jobs[jid]
                if j.cancel:
                    j.ok = False
                    j.error = "cancelled"
                    j.done = True
                    j.stream_closed = True
                    self._metrics["cancelled_requests"] += 1
                    return
                j.done = True
                j.stream_closed = True
                self._metrics["completed_requests"] += 1

        threading.Thread(target=_finish, daemon=True).start()
        return jid

    def wait(self, request_id: int, timeout_ms: int = -1) -> Any:
        deadline = None if timeout_ms < 0 else time.time() + timeout_ms / 1000.0
        while True:
            with self._lock:
                j = self._jobs.get(request_id)
                if j is None:
                    return _Result(False, "", "unknown request_id", 0, 0, "error")
                if j.done:
                    return _Result(
                        j.ok, j.text, j.error, j.prompt_tokens, j.completion_tokens,
                        "stop" if j.ok else "error",
                    )
            if deadline is not None and time.time() >= deadline:
                return _Result(False, "", "timeout", 0, 0, "error")
            time.sleep(0.005)

    def poll_stream(self, request_id: int, timeout_ms: int = 50) -> Any:
        end = time.time() + max(0, timeout_ms) / 1000.0
        while True:
            with self._lock:
                j = self._jobs.get(request_id)
                if j is None:
                    return None
                if j.stream_idx < len(j.stream_chunks):
                    t = j.stream_chunks[j.stream_idx]
                    j.stream_idx += 1
                    return _Chunk(t, False, "")
                if j.stream_closed or j.done:
                    return _Chunk("", True, "stop" if j.ok else "error")
            if time.time() >= end:
                return None
            time.sleep(0.005)

    def cancel(self, request_id: int) -> bool:
        with self._lock:
            j = self._jobs.get(request_id)
            if not j or j.done:
                return False
            j.cancel = True
            return True

    def metrics(self) -> Dict[str, Any]:
        with self._lock:
            return dict(self._metrics)

    def shutdown(self) -> None:
        self._loaded = False


@dataclass
class _Result:
    ok: bool
    text: str
    error: str
    prompt_tokens: int
    completion_tokens: int
    finish_reason: str


@dataclass
class _Chunk:
    text: str
    done: bool
    finish_reason: str
