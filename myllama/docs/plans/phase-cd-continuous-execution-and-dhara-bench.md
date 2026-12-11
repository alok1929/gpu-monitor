# Plan 2: Phase C + D — Continuous execution and DHARA benchmark

**Status:** Deferred until Plan 1 is verified.  
**Depends on:** [Plan 1: Phase A + B](phase-ab-dynamic-kv-scheduler-foundation.md)

## Goal

Complete continuous decode scheduling (admit while others decode), allocator cooperation under pressure, numerical regression tests, and extended DHARA benchmark comparing fixed batch vs dynamic KV vs continuous scheduler.

## Phase C — Continuous execution

- Implement full `ContinuousScheduler::run_step`:
  1. FIFO admit (slot + KV estimate).
  2. Prefill chunks via `forward_slot_chunk` → transition to `Decoding`.
  3. `decode_batch_step` for all active decode sequences.
  4. Completion → `close_sequence`; `WaitingForKv` → retry admit.
- Shared `prefix_id` lifecycle (DHARA path).
- Optional: single-forward prefill+decode merge (follow-up if not in v1).
- **New** [`tests/test_continuous_scheduler.cpp`](../tests/test_continuous_scheduler.cpp): parity with independent runs, staggered admission, cancel, shared-prefix.

## Phase D — DHARA benchmark extension

- Extend [`dhara_bench.cpp`](../tools/dhara_bench.cpp): seq counts 1, 2, 4, 8, 16, 32, 41; staggered arrivals.
- Modes: fixed batch | dynamic KV only | continuous scheduler.
- Metrics: batch size, scheduler iterations, admission latency, KV wait, pool stats.
- CLI: `--dhara-seq`, `--dhara-stagger-ms`, KV flags from Plan 1.

## Verification gate

- Staggered test: sequence D joins while A,B,C decode; outputs match independent execution.
- Benchmark report before/after peak KV memory and wall time.
- Deliverables §8 from original spec.