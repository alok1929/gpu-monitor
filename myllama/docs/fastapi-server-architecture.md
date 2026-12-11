# myllama FastAPI serving architecture

## Existing C++ baseline (before FastAPI)

| Piece | Role |
|-------|------|
| `ModelRunner` + `gemma3_model` | Single loaded GGUF, fused forward |
| `PagedKvPool` | Refcounted KV blocks |
| `ContinuousScheduler` | FIFO admit → chunked prefill → batch decode |
| `ReusablePrefixCache` | Exact token-prefix reuse across requests |
| `server/openai_server.cpp` (`--serve`) | Minimal POSIX HTTP; concurrent accept, scheduler-owned batch |

CLI `--serve` remains available. FastAPI is the preferred production HTTP layer.

## Target layout

```text
Clients (DHARA / OpenAI SDK / curl)
        |  HTTP
        v
  myllama_server (FastAPI + Uvicorn)
        |  in-process pybind11
        v
  MyLlamaEngine (C++)
        |  dedicated worker thread
        v
  ContinuousScheduler + PagedKvPool + ReusablePrefixCache + ModelRunner
```

- One engine / model instance per process.
- HTTP handlers only submit and await; they never touch the KV pool.
- Scheduler thread owns admission, prefill, decode, cache, completion.
- Batching happens in the scheduler when multiple jobs are pending — not in FastAPI.

## Python ↔ C++

`python/myllama_engine*.so` — pybind11 module wrapping `MyLlamaEngine`:

- `load_model` / `shutdown`
- `submit` / `wait` / `poll_stream` / `cancel` / `metrics`
- GIL released on blocking calls; FastAPI uses `asyncio.to_thread`

Build: `cmake -DMYLLAMA_BUILD_PYTHON=ON` → target `myllama_engine`.

## Thread safety

- One `MyLlamaEngine` per process.
- Dedicated worker thread owns `ContinuousScheduler` + `ModelRunner` + KV.
- HTTP/Python only enqueue job IDs and wait / poll chunks.
- Streaming uses `ContinuousScheduler::run_stream_step` (one decode token per step).

## DHARA

Uses existing env (verified in `llm_client.py`):

```env
LLM_BASE_URL=http://127.0.0.1:8080/v1
DHARA_SELF_HOSTED_MODEL=gemma3:1b
```

Optional Stage 4 pytest: `MYLLAMA_BASE_URL=http://127.0.0.1:8080/v1 pytest -m real_llm ...`

## Endpoints

| Method | Path | Notes |
|--------|------|-------|
| GET | `/health` | server + model ready |
| GET | `/v1/models` | configured alias |
| POST | `/v1/chat/completions` | sync + SSE `stream=true` |
| GET | `/metrics` | JSON serving + KV + prefix-cache |

## Limitations

- Sampling is greedy; `temperature` / `top_p` / `stop` are accepted but not fully applied yet.
- Prefill/decode ms on `/metrics` reflect the **last** scheduler batch, not lifetime sums.
- C++ `--serve` remains a separate non-streaming HTTP path.