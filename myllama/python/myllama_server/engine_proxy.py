"""Thin wrapper around the pybind11 myllama_engine module."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

try:
    import myllama_engine as _native
except ImportError as e:  # pragma: no cover
    raise ImportError(
        "myllama_engine native module not found. Build with: "
        "cmake -S myllama -B myllama/build -DMYLLAMA_BUILD_PYTHON=ON && "
        "cmake --build myllama/build -j --target myllama_engine"
    ) from e


def make_config(**kwargs: Any) -> Any:
    cfg = _native.EngineConfig()
    for k, v in kwargs.items():
        if v is None:
            continue
        if not hasattr(cfg, k):
            raise AttributeError(f"unknown EngineConfig field: {k}")
        setattr(cfg, k, v)
    return cfg


class EngineProxy:
    def __init__(self, config: Any):
        self._eng = _native.MyLlamaEngine(config)
        self._alias = config.model_alias

    def load_model(self) -> None:
        self._eng.load_model()

    @property
    def is_loaded(self) -> bool:
        return bool(self._eng.is_loaded())

    @property
    def model_alias(self) -> str:
        return str(self._eng.model_alias())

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
        opts = _native.EngineSubmitOptions()
        opts.model = model or ""
        opts.max_tokens = int(max_tokens or 0)
        opts.temperature = float(temperature)
        opts.top_p = float(top_p)
        opts.stop = list(stop or [])
        opts.stream = bool(stream)
        chat = [_native.ChatMessage(m["role"], m["content"]) for m in messages]
        return int(self._eng.submit(chat, opts))

    def wait(self, request_id: int, timeout_ms: int = -1) -> Any:
        return self._eng.wait(request_id, timeout_ms)

    def poll_stream(self, request_id: int, timeout_ms: int = 50) -> Any:
        return self._eng.poll_stream(request_id, timeout_ms)

    def cancel(self, request_id: int) -> bool:
        return bool(self._eng.cancel(request_id))

    def metrics(self) -> Dict[str, Any]:
        m = self._eng.metrics()
        return {
            "total_requests": m.total_requests,
            "active_requests": m.active_requests,
            "queued_requests": m.queued_requests,
            "completed_requests": m.completed_requests,
            "failed_requests": m.failed_requests,
            "cancelled_requests": m.cancelled_requests,
            "peak_batch_size": m.peak_batch_size,
            "last_batch_size": m.last_batch_size,
            "prefix_hits": m.prefix_hits,
            "prefix_misses": m.prefix_misses,
            "prefix_tokens_reused": m.prefix_tokens_reused,
            "prefix_publishes": m.prefix_publishes,
            "prefix_evictions": m.prefix_evictions,
            "prefill_ms": m.prefill_ms,
            "decode_ms": m.decode_ms,
            "kv_blocks_allocated": m.kv_blocks_allocated,
            "kv_blocks_free": m.kv_blocks_free,
            "kv_bytes": m.kv_bytes,
            "kv_alloc_failures": m.kv_alloc_failures,
            "model_loaded": m.model_loaded,
            "prefix_cache_enabled": m.prefix_cache_enabled,
            "model_alias": m.model_alias,
        }

    def shutdown(self) -> None:
        self._eng.shutdown()
