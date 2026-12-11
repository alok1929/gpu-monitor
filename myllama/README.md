# myllama

A small, readable inference engine for **Gemma 3 1B IT** (GGUF, Q4_K_M) built directly on
[ggml](https://github.com/ggml-org/ggml), CPU only. It loads the model weights, runs the full
26-layer transformer forward pass, and supports:

- **Greedy chat** with an optional step-by-step trace (tokenization, per-layer stats, top-k logits).
- **Paged KV cache**: per-layer memory in fixed **16-token pages** (blocks), up to **8 slots** (sequences). Pages are allocated from a pool and indexed by a per-slot page table (vLLM-style, CPU).
- **Fused multi-sequence forward** (building block for continuous batching): one graph over multiple
  sequences with a block-diagonal attention mask — see `docs/IMPLEMENTATION_STATUS.md` for what is and
  is not implemented yet vs git remote `kvcachewithcontinousbatching`.
- **Prefix caching**: compute the K/V for a shared prompt prefix once, then score many short
  suffixes against it. This is built for batch classification, such as a data harmonization tool
  asking "does this column need review?" for every column of a file.
- **OpenAI-compatible HTTP serving** via a FastAPI layer (`python -m myllama_server`) over the same
  C++ engine (`ContinuousScheduler` + `PagedKvPool` + `ReusablePrefixCache`), so DHARA and any
  OpenAI SDK client can talk to myllama without a custom integration.

myllama is both:

1. A standalone C++ inference engine (`./build/myllama`, including `--serve`).
2. An OpenAI-compatible model-serving runtime through FastAPI + pybind11.

## Requirements

- Linux (primary) or macOS, a C++17 compiler, CMake 3.18 or newer
- About 1.5 GB of free RAM (around 0.8 GB of weights plus a KV cache of about 200 MB at 4096 context)
- The `hf` CLI to download the model (`pip install -U huggingface_hub`)
- For the API server: Python 3.10+, `pybind11`, FastAPI, Uvicorn

## Setup

```bash
cd myllama

# 1. Download the model (about 800 MB) into models/
hf download unsloth/gemma-3-1b-it-GGUF gemma-3-1b-it-Q4_K_M.gguf --local-dir models

# 2. Configure and build (CPU only; CUDA is forced off in CMakeLists.txt)
#    Also builds the pybind11 module myllama_engine when pybind11 is installed.
pip install -r python/requirements.txt
cmake -S . -B build -DMYLLAMA_BUILD_PYTHON=ON
cmake --build build -j
```

The binary is `build/myllama`. The Python extension lands at
`python/myllama_engine*.so`. Run from the `myllama/` directory so the default model path
`models/gemma-3-1b-it-Q4_K_M.gguf` resolves, or pass the model path as an argument.

# Running myllama as an API Server

Architecture:

```text
Clients (DHARA / OpenAI SDK / curl)
        |  HTTP
        v
  myllama_server (FastAPI + Uvicorn)
        |  in-process pybind11
        v
  MyLlamaEngine (C++ worker thread)
        |
        v
  ContinuousScheduler + PagedKvPool + ReusablePrefixCache + ModelRunner
```

One shared engine per process. HTTP handlers only submit and await; the scheduler owns admission,
prefill, decode, KV, and prefix cache. Concurrent HTTP clients can enqueue work; batching is decided
by `ContinuousScheduler` (check `/metrics` `peak_batch_size` / `last_batch_size` — do not assume
HTTP concurrency alone means `batch_peak > 1`).

## Python environment

```bash
cd myllama
pip install -r python/requirements.txt
# After cmake --build, the .so is in python/
export PYTHONPATH="$(pwd)/python:${PYTHONPATH}"
```

## Start the server

```bash
cd myllama
PYTHONPATH=python python -m myllama_server \
  --host 127.0.0.1 \
  --port 8080 \
  --model ./models/gemma-3-1b-it-Q4_K_M.gguf \
  --model-alias gemma3:1b \
  --prefix-cache
```

Useful flags / env vars:

| Flag / env | Meaning |
|------------|---------|
| `--host` / `MYLLAMA_HOST` | Bind address (default `127.0.0.1`) |
| `--port` / `MYLLAMA_PORT` | Port (default `8080`) |
| `--model` / `MYLLAMA_MODEL` | GGUF path |
| `--model-alias` / `MYLLAMA_MODEL_ALIAS` | Alias returned by `/v1/models` (default `gemma3:1b`) |
| `--n-ctx` / `MYLLAMA_N_CTX` | Context length |
| `--n-threads` / `MYLLAMA_N_THREADS` | CPU threads |
| `--prefix-cache` / `MYLLAMA_PREFIX_CACHE` | Enable reusable prefix cache |
| `--max-active` | Max sequences per scheduler batch |
| `--kv-initial-blocks` | KV pool warm size |

The C++ CLI `--serve` path remains available for a minimal POSIX HTTP server without Python.

## Health / models / metrics

```bash
curl http://127.0.0.1:8080/health
curl http://127.0.0.1:8080/v1/models
curl http://127.0.0.1:8080/metrics
```

## Chat completion (curl)

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "gemma3:1b",
    "max_tokens": 64,
    "temperature": 0,
    "messages": [
      {
        "role": "user",
        "content": "Reply with JSON only: {\"ok\": true}"
      }
    ]
  }'
```

Streaming: set `"stream": true` and read SSE (`text/event-stream`, ends with `data: [DONE]`).

## Python OpenAI SDK

```python
from openai import OpenAI

client = OpenAI(
    base_url="http://127.0.0.1:8080/v1",
    api_key="not-needed"
)

response = client.chat.completions.create(
    model="gemma3:1b",
    messages=[
        {"role": "user", "content": "Explain KV caching"}
    ],
    max_tokens=128,
    temperature=0
)

print(response.choices[0].message.content)
```

## DHARA integration

DHARA already speaks OpenAI-compatible HTTP via `llm_client.py`. Point it at myllama with the
existing env vars (no DHARA code changes):

```env
LLM_BASE_URL=http://127.0.0.1:8080/v1
DHARA_SELF_HOSTED_MODEL=gemma3:1b
```

Optional: `LLM_MODEL` overrides the model id when set. The alias must match `--model-alias`.

## Concurrent requests

Multiple clients may POST `/v1/chat/completions` at once. Requests enter a thread-safe queue; a
dedicated C++ worker feeds `ContinuousScheduler`. Use `/metrics` to inspect `peak_batch_size`,
prefix-cache hits, and KV pool stats.

## Prefix cache

With `--prefix-cache`, identical token prefixes can reuse KV blocks across requests
(`ReusablePrefixCache`). Metrics: `prefix_hits`, `prefix_misses`, `prefix_tokens_reused`.

## Tests

```bash
cd myllama/python
PYTHONPATH=. pytest -q
```

API tests use a deterministic fake engine. Real Gemma checks: start the server against
`models/gemma-3-1b-it-Q4_K_M.gguf` and exercise `/health`, chat, and concurrent curls as above.

## Troubleshooting

- **`ImportError: myllama_engine`**: rebuild with `-DMYLLAMA_BUILD_PYTHON=ON` and set `PYTHONPATH` to
  `myllama/python` (where `myllama_engine*.so` is written).
- **Unknown model**: alias must match `--model-alias` / `DHARA_SELF_HOSTED_MODEL`.
- **`batch_peak` stays 1**: CPU waves may still serialize decode; HTTP concurrency alone is not proof
  of fused batching — trust scheduler metrics.
- **Port in use**: change `--port` or stop the existing `./build/myllama --serve` process.

## Commands

Run all commands from the `myllama/` directory. In chat modes, type a message and press Enter;
an empty line quits. Flags can be combined (for example `--quiet --log run.txt`).

### Chat

Full trace on screen, also saved to `myllama-trace.txt`:

```bash
./build/myllama
```

Quiet: only `you>` / `model>` on screen; the trace is still saved to `myllama-trace.txt`:

```bash
./build/myllama --quiet
```

Quiet with no trace file at all (fastest, cleanest output):

```bash
./build/myllama --quiet --no-log-file
```

### Logs

Save the trace to a different file:

```bash
./build/myllama --log run.txt
```

Quiet on screen, trace in a custom file:

```bash
./build/myllama --quiet --log run.txt
```

Trace all 26 layers instead of only the first, last, and detail layer:

```bash
./build/myllama --trace-all-layers
```

The log file is overwritten on each message. It contains the tokenization, the per-layer stats,
the top-k logits for every generated token, and the decoded reply.

### Benchmarks

Generation speed: times the prompt prefill, then decodes exactly N tokens and reports tokens/s:

```bash
./build/myllama --bench 128
```

```
prompt  : 23 tokens
prefill :    120.2 ms    191.4 tokens/s
decode  :   2924.3 ms     43.4 tokens/s  (127 tokens, 23.03 ms/token)
```

Prefix caching vs full re-prefill on 12 sample CSV columns (timings plus per-item probabilities):

```bash
./build/myllama --bench-prefix
```

Paged KV + continuous batching (3 prefills in one fused forward vs 3 separate):

```bash
./build/myllama --bench-batch
```

### Debugging and inspection

Per-layer Q/K after RoPE for each prompt you type:

```bash
./build/myllama --trace
```

Print GGUF metadata and the tensor list without running the model:

```bash
./build/myllama --inspect
```

Help:

```bash
./build/myllama --help
```

### Different model file

Pass a path as the last argument to any mode:

```bash
./build/myllama --quiet path/to/model.gguf
```

### Quick reference

| Flag | Effect |
|------|--------|
| *(none)* | Chat with the full trace on screen and in `myllama-trace.txt` |
| `--quiet` | Hide the trace on screen; still write it to the log file |
| `--no-log-file` | Do not write a trace file |
| `--log FILE` | Write the trace to `FILE` instead of `myllama-trace.txt` |
| `--trace-all-layers` | Trace every layer on the first forward pass |
| `--bench N` | Time prefill and decode of N tokens (prefill and decode tokens/s), then exit |
| `--bench-prefix` | Run the prefix-cache benchmark, then exit |
| `--trace` | RoPE debug trace mode |
| `--inspect` | Dump GGUF metadata and tensors, then exit |
| `-h`, `--help` | Show usage |

Example `--bench-prefix` output (8 threads):

```
prefix tokens: 487 | avg item tokens: 86.6 | items: 12 | review needed: 12
full re-prefill :  32493.4 ms total  ( 2707.8 ms/item)
prefix cache    :   7502.5 ms total  (  625.2 ms/item, incl. one-time prefix 2298.1 ms)
  per item after prefix: 433.7 ms
speedup: 4.33x | max |p_full - p_cached| = 0.03109
```

Thread count and context size are set in `config.h` (`ContextParams`: `n_threads = 8`, `n_ctx = 4096`).

## Repository layout

```
myllama/
  main.cpp                    CLI: argument parsing and dispatch to chat / trace / inspect / bench
  config.h                    ModelParams (model path), ContextParams (n_ctx, n_threads)
  common.h                    Logging macros, GGUF key names, Gemma 3 constants
  inspect.cpp/h               --inspect: dump GGUF metadata and tensors

  engine/                     Runs the model
    model_runner.cpp/h        Backend + graph allocator; generate_greedy, append_tokens,
                              kv_rollback; educational trace paths
    runtime/myllama_engine.*  Shared engine + worker thread for FastAPI / pybind
    generate_options.h        Options for generation (verbosity, max tokens, log file)
    tensor_debug.cpp/h        Print tensor stats and slices for traces
    services/
      kv_cache/               PagedKvPool (block pages + slots), KvCache facade, continuous batch API
      scheduler/              ContinuousScheduler (admit / prefill / decode / stream step)
      batch_inference/        BatchInference: N requests, auto concurrency, label logits
      prefix_cache/           PrefixClassifier + ReusablePrefixCache (cross-request KV reuse)
      log_sink/               trace_printf: send trace lines to stdout and/or the log file
  server/openai_server.*      Minimal C++ `--serve` OpenAI HTTP (no Python)
  python/myllama_server/      FastAPI OpenAI API; pybind module `myllama_engine`

  layers/                     Graph building blocks
    attention/
      attention.cpp/h         Attention over K/V: build_attention_prefill, build_attention_cached
                              (writes new K/V into the cache with ggml_set_rows)
      attention_mask.cpp/h    Causal and sliding-window (512) masks for global/local layers
    lm_head.cpp/h             Final RMSNorm + vocab projection, greedy argmax, top-k logging
    ops.h                     rms_norm, linear, rope_neox, gelu_glu helpers

  models/
    model.cpp/h               Model base type and load_model() dispatch
    gemma3.cpp/h              Gemma 3: weight loading, decoder block, full forward graph

  tokenizer/vocab.cpp/h       Longest-prefix tokenizer over the GGUF vocab, Gemma chat wrapper
  utils/gguf.cpp/h            GGUF reader: metadata, tensor loading
  tools/bench.cpp/h           --bench, --bench-prefix, --bench-requests, --bench-batch
  docs/IMPLEMENTATION_STATUS.md  Remote HEAD vs local; scheduler gaps

  ggml/                       Vendored ggml (only the CPU backend is built)
  models/*.gguf               Model weights (gitignored)
```

## How a forward pass works

1. **Tokenize** the text (`tokenizer/vocab.cpp`) and look up token embeddings, scaled by sqrt(1152).
2. For each of the 26 decoder layers (`models/gemma3.cpp`):
   RMSNorm, Q/K/V projections, Q/K norm, RoPE, attention, output projection, post-norm residual,
   then a GELU-gated FFN with its own post-norm residual.
   Every 6th layer (5, 11, 17, 23) uses global attention; the others use a 512-token sliding window.
3. **Paged attention** (`build_attention_paged`): scatter new K/V rows into the page pool with
   `ggml_set_rows`, gather keys with `ggml_get_rows`, then softmax attention with the mask.
4. **LM head** (`layers/lm_head.cpp`): final RMSNorm and projection to the 262k vocab, computed for
   the last position only.

Generation runs one prefill over the whole prompt, then one-token decode steps. Prefix
caching adds a checkpoint: `kv_rollback(n)` resets the cache length to `n` so the next suffix
overwrites the slots after the shared prefix.

## Harmonization app API (simple)

The desktop tool builds prompts (file context + per-column text). The engine only runs the model:

```cpp
#include "engine/services/batch_inference/batch_inference.h"

BatchInference infer(runner, vocab, {"Yes", "No"});
infer.set_shared_prefix(file_context);  // once per CSV / job

std::vector<InferenceRequest> requests;
for (const auto & col : columns) {
    requests.push_back({col.prompt_suffix});  // e.g. column stats + "Answer Yes or No..."
}

// max_concurrency=0 → auto: one file prefix, suffixes one-at-a-time (fastest on CPU today)
const auto results = infer.run(requests, /*max_concurrency=*/0);

// Optional: force parallel slots (e.g. independent contexts / GPU later)
// infer.run(requests, 5);

for (size_t i = 0; i < results.size(); i++) {
    float p_review = results[i].label_probs[0];  // P(Yes)
}
```

- **No slots, batches, or page tables** in app code — pass N requests, get N answers in order.
- Work is sliced into **waves** of at most `choose_concurrency(N, max_concurrency)` fused forwards.
- Override concurrency if you want (e.g. `run(requests, 2)` on a memory-tight machine).
- Labels must be **single vocab tokens** (`"Yes"`, `"No"` for Gemma).

Benchmark (5 sample columns):

```bash
./build/myllama --bench-requests
```

Single-request / serial path (prefix cache on slot 0) remains available via `PrefixClassifier` in
`engine/services/prefix_cache/`.

## Branch note (`kvcachewithcontinousbatching`)

Remote commit `37657264` is still a **single-slot KV cache** and has **stale CMake/include paths**
(`engine/kv_cache.h` vs `engine/services/kv_cache/`). The **paged pool, fused batch forward,
prefix cache, and BatchInference** described in this README live in the **local tree** until that work
is committed and pushed. Full capability table: `docs/IMPLEMENTATION_STATUS.md`.

## Notes

- `.env` (Hugging Face token), model weights, `build/`, and trace logs are gitignored.
- The `ggml/src/ggml-cuda` sources are not compiled; `GGML_CUDA` is forced `OFF`.
