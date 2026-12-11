#!/usr/bin/env python3
"""
Concurrent DHARA Stage 4 group autofill benchmarks (Plan 2 Parts 7–9).

Uses real ``_fill_empty_group_metadata`` + ``nmds_llm`` prompt construction.
Default: fake completions (CI-safe). Real myllama: ``--base-url http://127.0.0.1:8080/v1``.

Reports DHARA worker count vs whether requests can hit the server concurrently.
Does NOT claim continuous batching from a single Python list alone.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import statistics
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[2]
DHARA_BACKEND = ROOT / "Dhara-Toolkit" / "backend"
MYLLAMA = Path(__file__).resolve().parents[1]
FIXTURE = (
    DHARA_BACKEND
    / "tests"
    / "fixtures"
    / "stage4_multi_group"
    / "groups.json"
)


def _setup_path() -> None:
    sys.path.insert(0, str(DHARA_BACKEND))
    os.environ.setdefault("JWT_SECRET", "bench-jwt")
    os.environ.setdefault(
        "DATABASE_URL",
        "postgresql://dhara:dhara_local_password@localhost:5432/dhara",
    )


def load_fixture() -> Dict[str, Any]:
    return json.loads(FIXTURE.read_text(encoding="utf-8"))


def groups_n(n: int, *, independent_kyds: bool = False) -> Tuple[List[dict], Any]:
    doc = load_fixture()
    base = copy.deepcopy(doc["groups"])
    # Repeat / cycle to reach n.
    out = []
    while len(out) < n:
        out.append(copy.deepcopy(base[len(out) % len(base)]))
        out[-1]["file_name"] = f"{out[-1]['file_name']} #{len(out)}"
    kyds = doc["kyds_shared"]
    if independent_kyds:
        # Distinct department strings → different dataset_context in prompts.
        kyds = {
            **doc["kyds_shared"],
            "department": f"Agency-{n}-{time.time_ns() % 10000}",
            "dataset_name": f"Dataset-{n}",
        }
    return out[:n], kyds


class FakeExtractor:
    def __init__(self):
        self.skip_llm = False
        self.calls = 0
        self._self_hosted = True
        self.base_url = "http://127.0.0.1:9/v1"
        self.model_override = "gemma3:1b"
        self._raw_provider = "self-hosted"
        self._last_complete_stats: Dict[str, Any] = {}
        self._lock = threading.Lock()
        self.prompt_lens: List[int] = []

    def _complete(self, prompt, max_tokens, **kwargs):
        with self._lock:
            self.calls += 1
            self.prompt_lens.append(len(prompt))
        # Compact prose-only JSON.
        return json.dumps({
            "description": "Bench description grounded in table facts.",
            "key_statistics": "n=1",
            "remarks": "Bench remarks",
            "title": None,
            "product": None,
            "category": None,
            "geography": None,
            "frequency": None,
            "time_period": None,
            "data_source": None,
            "last_updated": None,
            "future_release": None,
        })


def make_real_extractor(base_url: str):
    from app.services.ingestion.wizard.extractor import TableExtractor

    return TableExtractor(
        api_key="ollama",
        provider="self-hosted",
        base_url=base_url.rstrip("/"),
        model="gemma3:1b",
    )


def run_once(
    n: int,
    *,
    workers: int,
    independent: bool,
    base_url: Optional[str],
    stagger_ms: int = 0,
) -> Dict[str, Any]:
    from app.services.metadata.metadata_fill import _fill_empty_group_metadata

    os.environ["DHARA_SELF_HOSTED_METADATA_WORKERS"] = str(max(1, min(2, workers)))
    groups, kyds = groups_n(n, independent_kyds=independent)
    if base_url:
        ex = make_real_extractor(base_url)
    else:
        ex = FakeExtractor()

    # Patch busy gate.
    import app.services.metadata.metadata_fill as mf

    mf._pdf_or_nco_busy = lambda: False  # type: ignore

    t0 = time.perf_counter()
    if stagger_ms > 0:
        # Staggered separate invocations (true multi-arrival), not one list.
        errors: List[dict] = []
        filled = 0
        lock = threading.Lock()

        def one(i: int, delay: float):
            nonlocal filled
            time.sleep(delay)
            g = [copy.deepcopy(groups[i])]
            _, err = _fill_empty_group_metadata(g, {}, kyds, ex, standard="nmds")
            with lock:
                errors.extend(err)
                if g[0].get("_llm_filled"):
                    filled += 1

        threads = []
        for i in range(n):
            th = threading.Thread(target=one, args=(i, (i * stagger_ms) / 1000.0))
            threads.append(th)
            th.start()
        for th in threads:
            th.join()
        wall = (time.perf_counter() - t0) * 1000.0
        return {
            "n": n,
            "workers_env": os.environ["DHARA_SELF_HOSTED_METADATA_WORKERS"],
            "mode": "staggered",
            "stagger_ms": stagger_ms,
            "wall_ms": wall,
            "filled": filled,
            "errors": len(errors),
            "fake": base_url is None,
            "calls": getattr(ex, "calls", None),
        }

    skipped, errors = _fill_empty_group_metadata(
        groups, {}, kyds, ex, standard="nmds"
    )
    wall = (time.perf_counter() - t0) * 1000.0
    filled = sum(1 for g in groups if g.get("_llm_filled"))
    return {
        "n": n,
        "workers_env": os.environ["DHARA_SELF_HOSTED_METADATA_WORKERS"],
        "mode": "batch_list",
        "independent_kyds": independent,
        "wall_ms": wall,
        "filled": filled,
        "errors": len(errors),
        "skipped": skipped,
        "fake": base_url is None,
        "calls": getattr(ex, "calls", None),
        "dhara_submits_concurrently": int(os.environ["DHARA_SELF_HOSTED_METADATA_WORKERS"]) > 1,
        "note": (
            "workers=1 → DHARA serializes HTTP; myllama sees one request at a time. "
            "workers=2 → up to two overlapping completions; check server /metrics batch_peak."
        ),
    }


def fetch_metrics(base_url: str) -> Optional[dict]:
    try:
        import urllib.request

        root = base_url.rstrip("/").removesuffix("/v1")
        with urllib.request.urlopen(root + "/metrics", timeout=5) as resp:
            return json.loads(resp.read().decode())
    except Exception:
        return None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base-url", default="", help="myllama OpenAI base e.g. http://127.0.0.1:8080/v1")
    ap.add_argument("--out", default=str(MYLLAMA / "docs" / "dhara-concurrent-benchmark-report.md"))
    ap.add_argument("--iters", type=int, default=1)
    ap.add_argument("--real", action="store_true", help="Require --base-url and real model")
    args = ap.parse_args()
    _setup_path()

    base = (args.base_url or os.environ.get("MYLLAMA_BASE_URL") or "").strip() or None
    if args.real and not base:
        print("--real requires --base-url or MYLLAMA_BASE_URL", file=sys.stderr)
        return 1

    counts = [1, 2, 4, 8]
    rows: List[Dict[str, Any]] = []

    for n in counts:
        for workers in (1, 2):
            for independent in (False, True):
                samples = []
                for _ in range(max(1, args.iters)):
                    samples.append(
                        run_once(
                            n,
                            workers=workers,
                            independent=independent,
                            base_url=base,
                        )
                    )
                med = statistics.median(s["wall_ms"] for s in samples)
                row = dict(samples[-1])
                row["wall_ms_median"] = med
                row["workload"] = "W1" if independent else "W2/W3"
                rows.append(row)
                print(
                    f"n={n} workers={workers} indep={independent} "
                    f"wall_med={med:.1f}ms filled={row['filled']} fake={row['fake']}"
                )

    # Staggered W5 for 4 and 8
    for n in (4, 8):
        row = run_once(n, workers=1, independent=False, base_url=base, stagger_ms=250)
        row["workload"] = "W5"
        rows.append(row)
        print(f"stagger n={n} wall={row['wall_ms']:.1f}ms filled={row['filled']}")

    metrics = fetch_metrics(base) if base else None

    lines = [
        "# DHARA concurrent group benchmark report",
        "",
        "Generated by `myllama/tools/dhara_concurrent_bench.py`.",
        "",
        f"- Fake completions: **{base is None}**",
        f"- Base URL: `{base or '(none)'}`",
        f"- Model target: `gemma3:1b` compact Stage 4 via `_fill_empty_group_metadata`",
        "",
        "## Concurrency attribution",
        "",
        "- `DHARA_SELF_HOSTED_METADATA_WORKERS=1` (default): DHARA **serializes** group LLM calls.",
        "- `=2`: up to two overlapping HTTP completions to myllama.",
        "- myllama batching is only evidenced by server `/metrics` `batch_peak` > 1 while workers>1.",
        "- A single Python list of N groups with workers=1 does **not** test continuous batching.",
        "",
        "## Results (median wall ms)",
        "",
        "| N | workers | workload | wall_ms_median | filled | errors | fake |",
        "|--:|--------:|----------|---------------:|-------:|-------:|:----:|",
    ]
    for r in rows:
        lines.append(
            f"| {r['n']} | {r.get('workers_env', '')} | {r.get('workload', r.get('mode'))} | "
            f"{r.get('wall_ms_median', r['wall_ms']):.1f} | {r['filled']} | {r['errors']} | "
            f"{'Y' if r['fake'] else 'N'} |"
        )

    lines += [
        "",
        "## Server metrics snapshot",
        "",
        "```json",
        json.dumps(metrics, indent=2) if metrics else "null (no server / fake run)",
        "```",
        "",
        "## Baselines A–D",
        "",
        "| ID | Meaning | Status |",
        "|----|---------|--------|",
        "| A | Prefix cache off | Run server without `--prefix-cache` |",
        "| B | Prefix cache on | `--prefix-cache` |",
        "| C | B + chunk 1024 | Plan 1 default |",
        "| D | Instruction-first compact | **Not applied** in production; see prefix analysis |",
        "",
        "## Honesty matrix",
        "",
        "| Item | Ran? |",
        "|------|------|",
        f"| Fake Stage 4 concurrent grid | yes (this script) |",
        f"| Real Gemma via myllama server | {'yes' if base else 'no — start python -m myllama_server'} |",
        "| pytest harness A–J (fake) | see `tests/test_stage4_metadata_autofill_harness.py` |",
        "| DB/API TestClient | not required for this script |",
        "",
        "## Remaining bottlenecks",
        "",
        "1. Compact data-first prompts → low exact prefix reuse (Plan 1 analysis).",
        "2. Self-hosted workers capped at 2.",
        "3. Prefill matmul cost on CPU (Plan 1 profiling).",
        "",
    ]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
