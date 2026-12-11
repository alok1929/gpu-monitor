"""CLI entry: python -m myllama_server ..."""

from __future__ import annotations

import argparse
import os
import signal
import sys


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="myllama OpenAI-compatible FastAPI server")
    p.add_argument("--host", default=os.environ.get("MYLLAMA_HOST", "127.0.0.1"))
    p.add_argument("--port", type=int, default=int(os.environ.get("MYLLAMA_PORT", "8080")))
    p.add_argument(
        "--model",
        default=os.environ.get("MYLLAMA_MODEL", "models/gemma-3-1b-it-Q4_K_M.gguf"),
        help="Path to GGUF model",
    )
    p.add_argument(
        "--model-alias",
        default=os.environ.get("MYLLAMA_MODEL_ALIAS", "gemma3:1b"),
    )
    p.add_argument("--n-ctx", type=int, default=int(os.environ.get("MYLLAMA_N_CTX", "4096")))
    p.add_argument(
        "--n-threads",
        type=int,
        default=int(os.environ.get("MYLLAMA_N_THREADS", "8")),
    )
    p.add_argument("--prefill-chunk", type=int, default=1024)
    p.add_argument("--max-slots", type=int, default=16)
    p.add_argument("--max-active", type=int, default=8)
    p.add_argument("--kv-initial-blocks", type=int, default=0)
    p.add_argument("--kv-grow-blocks", type=int, default=32)
    p.add_argument("--kv-max-blocks", type=int, default=0)
    p.add_argument(
        "--prefix-cache",
        action="store_true",
        default=_env_bool("MYLLAMA_PREFIX_CACHE", False),
    )
    p.add_argument("--prefix-cache-max-entries", type=int, default=64)
    p.add_argument("--max-new-default", type=int, default=400)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    from myllama_server.app import create_app
    from myllama_server.engine_proxy import EngineProxy, make_config
    import myllama_server.app as app_mod

    cfg = make_config(
        model_path=args.model,
        model_alias=args.model_alias,
        n_ctx=args.n_ctx,
        n_threads=args.n_threads,
        prefill_chunk=args.prefill_chunk,
        max_slots=args.max_slots,
        max_active=args.max_active,
        kv_initial_blocks=args.kv_initial_blocks,
        kv_grow_blocks=args.kv_grow_blocks,
        kv_max_blocks=args.kv_max_blocks,
        prefix_cache=bool(args.prefix_cache),
        prefix_cache_max_entries=args.prefix_cache_max_entries,
        max_new_default=args.max_new_default,
    )

    print(
        f"myllama_server: loading {args.model} as {args.model_alias} "
        f"(prefix_cache={'on' if args.prefix_cache else 'off'})",
        flush=True,
    )
    engine = EngineProxy(cfg)
    engine.load_model()
    app_mod._engine = engine
    app = create_app(engine)

    def _shutdown(*_a):
        app_mod._shutting_down = True
        engine.shutdown()
        sys.exit(0)

    signal.signal(signal.SIGINT, _shutdown)
    signal.signal(signal.SIGTERM, _shutdown)

    import uvicorn

    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    engine.shutdown()
    return 0
