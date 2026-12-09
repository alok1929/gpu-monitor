# Implementation status: KV cache and continuous batching

This document reconciles what is on **git remote** `kvcachewithcontinousbatching` with what exists in a
**full local working tree** (build + benchmarks), and what is still **not** a production continuous-batching server.

## Remote HEAD (`37657264`)

An inspection of commit `37657264` on `alok1929/gpu-monitor` (`kvcachewithcontinousbatching`) is **correct**:

| Area | At remote HEAD |
|------|----------------|
| KV layout | Single contiguous `[n_embd_kv, n_ctx]` K/V per layer, one `n_past` |
| Multi-sequence | Not supported |
| Paged KV / slots | Not present |
| `forward_continuous_batch` | Not present |
| Includes / CMake | **Broken for a clean build**: `model_runner.h` includes `engine/kv_cache.h` (removed); `CMakeLists.txt` still lists `engine/kv_cache.cpp`, `engine/log_sink.cpp`, `layers/attention.cpp` while files live under `engine/services/…` and `layers/attention/…` |
| Commit message | Says model_runner / gemma3 were removed; **`engine/model_runner.cpp` and `models/gemma3.cpp` still exist** — reorganization only partially applied |

Treat **remote HEAD as a single-request KV baseline + folder move**, not a finished continuous-batching branch.

## Local working tree (ahead of remote)

The intended milestone work lives **locally** (modified + untracked files until pushed). After `cmake --build build`, you should see:

```
runner: CPU backend, threads=8 | paged KV slots=8 block=16 layers=26 ctx=4096
```

### Implemented

| Capability | Where |
|------------|--------|
| **Paged KV pool** | `engine/services/kv_cache/paged_kv_pool.*` — 16-token pages, page table per slot, up to 8 slots |
| **KvCache facade** | `engine/services/kv_cache/kv_cache.*` — default slot for chat / prefix cache; `clear()` reuses slot |
| **Per-slot KV state** | `PagedKvPool::Slot` (`seq_len`, `page_blocks`); scatter/gather row indices |
| **Single-stream prefix cache** | `engine/services/prefix_cache/` — one prefix checkpoint, `kv_rollback`, suffix-only forwards |
| **Fused multi-sequence forward** | `ModelRunner::forward_continuous_batch` — one graph, block-diagonal masks (`layers/attention/attention_mask.cpp`) |
| **Wave batching API** | `engine/services/batch_inference/` — `BatchInference::run`; auto concurrency **1** for shared prefix on CPU |
| **Benchmarks** | `tools/bench.cpp` — `--bench`, `--bench-prefix`, `--bench-requests`, `--bench-batch` |

Includes use `engine/services/kv_cache/…` consistently (e.g. `model_runner.h`).

### Not implemented yet (real “continuous batching” product)

These match what a vLLM-style **scheduler** would add on top of fused forwards:

| Capability | Status |
|------------|--------|
| **Request scheduler** | No queue, priorities, or admission control |
| **Continuous admission / finish** | No adding/removing sequences between decode steps of a long-running batch |
| **Batched decode loop** | `generate_greedy` is still **one sequence**; no shared decode step across N requests at different lengths |
| **Hardware-aware concurrency** | `choose_concurrency(0)→1` is a fixed policy, not perf counters or thread budget |
| **HTTP / Dhara adapter** | Out of scope for myllama binary; needs a thin localhost service later |

So: we have **multi-sequence forward primitives** and a **simple wave scheduler** for classification-style workloads, not a full **continuous batching runtime**.

## Target ownership model (recommended next architecture)

```
ModelRunner
  ├── Shared model weights + ggml backend (global n_threads)
  ├── Scheduler (future)
  │     ├── Request A: logical positions, decode state, slot id
  │     ├── Request B: …
  │     └── Request C: …
  └── KvCache / PagedKvPool
        ├── slot 0 … slot N-1 (independent page tables)
```

Execution stays **one `ggml_backend_graph_compute` at a time** on CPU today; concurrency means **fused batch size**, not overlapping graphs.

## Policy lessons (from `--bench-requests`)

- **Shared prefix + short suffix** (one CSV, many columns): serial prefix cache (`max_concurrency=0`) wins on CPU.
- **`max_concurrency=5`**: duplicates prefix across slots and widens batched attention — much slower, not parallel graphs.
- **KV slot count ≠ safe CPU concurrency**; schedulers should separate **capacity** (slots, `n_ctx`) from **fuse width**.

## What to push next

To make the branch name match reality on GitHub:

1. Stage all of `engine/services/kv_cache/paged_*`, `continuous_batch.*`, `batch_inference/`, `prefix_cache/`, `layers/attention/attention_mask.*`, `tools/`, updated `CMakeLists.txt`, `README.md`, and fixed `model_runner` / `gemma3` / attention paths.
2. Avoid committing unrelated trees (e.g. `Dhara-Toolkit/` under `gpu-shit`).
3. Optionally revert or fix the misleading “Remove gemma3…” commit message in the new commit body.

After push, re-run:

```bash
./build/myllama --bench-requests
./build/myllama --bench-batch
```