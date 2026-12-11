# Plan 1: Phase A + B — Dynamic KV allocator and scheduler foundation

**Status:** Implemented (verify, then proceed to Plan 2).  
**Prerequisite for:** [Plan 2: Phase C + D](phase-cd-continuous-execution-and-dhara-bench.md)

## Goal

Demand-driven KV block allocation with safe growth, memory budgets, and observability; plus scheduler types, FIFO admission scaffolding, `forward_slot_chunk`, and shared decode-step helper — **without** full continuous execution loop or DHARA bench extensions yet.

## Phase A — Dynamic KV allocator

- [`config.h`](../config.h): `kv_initial_blocks`, `kv_grow_blocks`, `kv_max_blocks`, `kv_max_bytes` (0 = unset).
- [`paged_kv_pool.h/cpp`](../engine/services/kv_cache/paged_kv_pool.h): `PoolStats`, `AllocStatus`, `try_alloc_block`, `grow_pool`, `seq_commit` → `bool`, `ensure_private` → `bool`.
- Default backward compatibility: if `kv_initial_blocks <= 0`, use legacy `ceil(n_ctx * max_slots / kBlockSize)`.
- Append-only `grow_pool`: copy old rows, preserve block id offsets.
- [`kv_cache.cpp`](../engine/services/kv_cache/kv_cache.cpp), [`model_runner.cpp`](../engine/model_runner.cpp): propagate alloc failures; optional rollback on batch forward failure.
- [`main.cpp`](../main.cpp): CLI for KV limits.
- [`tests/test_paged_kv_pool.cpp`](../tests/test_paged_kv_pool.cpp): growth, budget, reuse, non-invalidating grow.

## Phase B — Scheduler abstraction

- **New** [`engine/services/scheduler/continuous_scheduler.h/cpp`](../engine/services/scheduler/continuous_scheduler.h)
- States: `Waiting`, `Prefilling`, `Decoding`, `Completed`, `Cancelled`, `WaitingForKv`.
- `ContinuousScheduler`: `submit`, `cancel`, `try_admit` (FIFO), `run_step` **minimal** (admit only + placeholder or decode-only stub for tests), `stats`.
- [`batch_decode.cpp`](../engine/services/batch_decode/batch_decode.cpp): extract `decode_batch_step` reused by `decode_batch`.
- [`model_runner.h/cpp`](../engine/model_runner.h): `forward_slot_chunk`.
- [`CMakeLists.txt`](../CMakeLists.txt): add scheduler sources to `myllama`; optional `test_continuous_scheduler_stub` if small unit tests without full model.

## Verification gate (before Plan 2)

- `ctest` passes: `test_paged_kv_pool`, `test_prompt_integrity`, existing builds.
- `./build/myllama --bench-dhara` correctness checks unchanged.
- `PoolStats` printed via small helper or `--kv-stats` smoke.
- Scheduler can queue/admit requests; full staggered decode deferred to Plan 2.

## Out of scope (Plan 2)

- `run_step` prefill/decode interleaving, `WaitingForKv` recovery loop.
- DHARA 1–41 seq sweep, stagger, three-mode comparison.