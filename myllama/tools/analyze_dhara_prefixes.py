#!/usr/bin/env python3
"""
DHARA prompt prefix analysis for myllama (Plan 1 Part 2).

Builds real compact/full NMDS prompts via Dhara-Toolkit nmds_llm helpers,
tokenizes with myllama --dump-tokens, reports exact common-prefix token stats.

Does NOT change DHARA production prompt ordering. Optionally measures an
instruction-first compact variant for recommendation only.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[2]
MYLLAMA = Path(__file__).resolve().parents[1]
DHARA_BACKEND = ROOT / "Dhara-Toolkit" / "backend"
BLOCK_SIZE = 16  # PagedKvPool::kBlockSize

# Representative groups (same themes as Stage 4 fixtures).
GROUPS = [
    {
        "id": "g1",
        "title": "D-8 - Deaths By Age, Occupation And Sex",
        "facts": {
            "filename": "D-8_rural_deaths.pdf",
            "source_kind": "tables",
            "sheets": [{
                "sheet_name": "D-8",
                "tables": [{
                    "title_context": "D-8 - Deaths By Age, Occupation And Sex",
                    "column_names": ["Age group", "Occupation", "Sex", "Deaths"],
                    "sample_rows": [
                        ["Under 15", "PROFESSIONAL / TECHNICAL RELATED WORKERS", "MALE", "12"],
                        ["70 and above", "PROFESSIONAL / TECHNICAL RELATED WORKERS", "FEMALE", "6"],
                    ],
                    "row_count": 120,
                }],
            }],
        },
    },
    {
        "id": "g2",
        "title": "Population by Age and Sex",
        "facts": {
            "filename": "population_age_sex.xlsx",
            "source_kind": "tables",
            "sheets": [{
                "sheet_name": "Table 1",
                "tables": [{
                    "title_context": "Population by Age and Sex",
                    "column_names": ["District", "Age group", "Male", "Female", "Total"],
                    "sample_rows": [["MCD", "0-4", "10234", "9871", "20105"]],
                    "row_count": 48,
                }],
            }],
        },
    },
    {
        "id": "g3",
        "title": "Births by District and Sex",
        "facts": {
            "filename": "births_district.csv",
            "source_kind": "tables",
            "sheets": [{
                "sheet_name": "S-1",
                "tables": [{
                    "title_context": "Births by District and Sex",
                    "column_names": ["District", "Male", "Female", "Total"],
                    "sample_rows": [["MCD", "786", "594", "1380"]],
                    "row_count": 12,
                }],
            }],
        },
    },
    {
        "id": "g4",
        "title": "Causes of Death by Geography",
        "facts": {
            "filename": "causes_geo.pdf",
            "source_kind": "tables",
            "sheets": [{
                "sheet_name": "Causes",
                "tables": [{
                    "title_context": "Causes of Death by Geography",
                    "column_names": ["Geography", "ICD chapter", "Deaths"],
                    "sample_rows": [
                        ["Urban MCD", "Diseases of the circulatory system", "410"],
                    ],
                    "row_count": 64,
                }],
            }],
        },
    },
]

SHARED_KYDS = {
    "dataset_name": "Delhi Vital Statistics 2024",
    "department": "Directorate of Economics and Statistics",
    "modality": "Tables from PDF and Excel",
    "update_frequency": "Annual",
    "notes": "Shared KYDS for prefix-reuse measurement.",
}

ALT_KYDS = {
    "dataset_name": "National Sample Survey Round 79",
    "department": "Ministry of Statistics and Programme Implementation",
    "modality": "Unit-level survey",
    "update_frequency": "Periodic",
    "notes": "Different dataset context (cache isolation).",
}


def import_dhara():
    sys.path.insert(0, str(DHARA_BACKEND))
    from app.services.metadata.nmds_llm import (  # type: ignore
        COMPACT_INSTRUCTIONS,
        generate_metadata_with_llm,
        use_compact_metadata_prompt,
    )
    from app.services.metadata.excel_facts import (  # type: ignore
        prepare_kyds_for_compact_llm,
        prepare_kyds_for_llm,
        shrink_facts_for_compact_llm,
    )
    return {
        "COMPACT_INSTRUCTIONS": COMPACT_INSTRUCTIONS,
        "generate_metadata_with_llm": generate_metadata_with_llm,
        "use_compact_metadata_prompt": use_compact_metadata_prompt,
        "prepare_kyds_for_compact_llm": prepare_kyds_for_compact_llm,
        "prepare_kyds_for_llm": prepare_kyds_for_llm,
        "shrink_facts_for_compact_llm": shrink_facts_for_compact_llm,
    }


def build_compact_prompt(dhara: dict, facts: dict, kyds: dict, *, instruction_first: bool) -> str:
    kyds_llm = dhara["prepare_kyds_for_compact_llm"](kyds)
    shrunk = dhara["shrink_facts_for_compact_llm"](facts)
    data_blob = json.dumps(
        {"excel_facts": shrunk, "dataset_context": kyds_llm},
        default=str,
    )
    instr = dhara["COMPACT_INSTRUCTIONS"]
    if instruction_first:
        return f"{instr}\n\n{data_blob}"
    return f"{data_blob}\n\n{instr}"


def build_full_prompt(dhara: dict, facts: dict, kyds: dict) -> str:
    # Mirror generate_metadata_with_llm full branch without calling the LLM.
    captured: List[str] = []

    def complete_fn(prompt: str, max_tokens: int, **kwargs: Any) -> str:
        captured.append(prompt)
        return "{}"

    dhara["generate_metadata_with_llm"](
        facts, kyds=kyds, complete_fn=complete_fn, compact=False
    )
    if not captured:
        raise RuntimeError("full prompt capture failed")
    return captured[0]


def tokenize_with_myllama(binary: Path, model: Path, text: str) -> List[int]:
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as f:
        f.write(text)
        path = f.name
    try:
        proc = subprocess.run(
            [str(binary), str(model), "--dump-tokens", path],
            cwd=str(MYLLAMA),
            capture_output=True,
            text=True,
            check=True,
        )
    finally:
        Path(path).unlink(missing_ok=True)
    lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
    # Find the ids line (after n_tokens=...).
    ids: List[int] = []
    for ln in lines:
        if ln.startswith("n_tokens="):
            continue
        if ln and ln[0].isdigit() or (ln.startswith("-") and len(ln) > 1 and ln[1].isdigit()):
            ids = [int(x) for x in ln.split()]
            break
        # tolerate leading spaces
        parts = ln.split()
        if parts and all(p.lstrip("-").isdigit() for p in parts):
            ids = [int(x) for x in parts]
            break
    if not ids:
        raise RuntimeError(f"tokenize failed:\nstdout={proc.stdout}\nstderr={proc.stderr}")
    return ids


def common_prefix_len(a: Sequence[int], b: Sequence[int]) -> int:
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


def all_groups_lcp(token_lists: Sequence[Sequence[int]]) -> int:
    if not token_lists:
        return 0
    prefix = list(token_lists[0])
    for other in token_lists[1:]:
        n = common_prefix_len(prefix, other)
        prefix = prefix[:n]
        if not prefix:
            break
    return len(prefix)


def complete_kv_blocks(n_tokens: int) -> int:
    return n_tokens // BLOCK_SIZE


def report(
    title: str,
    mode: str,
    prompts: List[Tuple[str, str]],
    token_lists: List[List[int]],
) -> str:
    lines = [
        "DHARA PREFIX ANALYSIS",
        "",
        f"Groups: {len(prompts)}",
        f"Prompt mode: {mode}",
        f"Scenario: {title}",
        "",
        "Prompt tokens:",
    ]
    for (gid, _), toks in zip(prompts, token_lists):
        lines.append(f"  {gid}: {len(toks)}")
    lcp = all_groups_lcp(token_lists)
    blocks = complete_kv_blocks(lcp)
    total = sum(len(t) for t in token_lists)
    # Theoretical savings if first group pays full prefill and others reuse LCP.
    avoided = lcp * max(0, len(token_lists) - 1)
    pct = (100.0 * lcp / max(1, min(len(t) for t in token_lists))) if token_lists else 0.0
    lines += [
        "",
        "Common prefix:",
        f"  Tokens: {lcp}",
        f"  Complete KV blocks: {blocks}",
        f"  Reusable token percentage (vs shortest prompt): {pct:.1f}%",
        "",
        f"Potential prefill savings (N-1 groups reuse LCP): {avoided} tokens",
        f"Total prompt tokens across groups: {total}",
        "",
        "Pairwise common-prefix tokens:",
    ]
    for i in range(len(token_lists)):
        for j in range(i + 1, len(token_lists)):
            c = common_prefix_len(token_lists[i], token_lists[j])
            lines.append(f"  {prompts[i][0]} vs {prompts[j][0]}: {c}")
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--binary", default=str(MYLLAMA / "build" / "myllama"))
    ap.add_argument("--model", default=str(MYLLAMA / "models" / "gemma-3-1b-it-Q4_K_M.gguf"))
    ap.add_argument(
        "--out",
        default=str(MYLLAMA / "docs" / "dhara-prefix-analysis.md"),
        help="Markdown report path",
    )
    args = ap.parse_args()

    binary = Path(args.binary)
    model = Path(args.model)
    if not binary.is_file():
        print(f"error: myllama binary not found: {binary}", file=sys.stderr)
        print("Build first: cmake --build build -j", file=sys.stderr)
        return 1
    if not model.is_file():
        print(f"error: model not found: {model}", file=sys.stderr)
        return 1

    dhara = import_dhara()
    assert dhara["use_compact_metadata_prompt"](self_hosted=True, model="gemma3:1b")

    sections: List[str] = [
        "# DHARA prefix analysis",
        "",
        "Generated by `tools/analyze_dhara_prefixes.py` using real `nmds_llm` builders",
        "and myllama tokenization (`--dump-tokens`). Desktop target: **gemma3:1b** compact.",
        "",
        f"Block size: {BLOCK_SIZE}",
        "",
    ]

    def run_case(
        title: str,
        mode: str,
        kyds_per_group: List[dict],
        *,
        instruction_first: bool = False,
    ) -> None:
        prompts: List[Tuple[str, str]] = []
        for g, kyds in zip(GROUPS, kyds_per_group):
            if mode == "compact":
                text = build_compact_prompt(
                    dhara, g["facts"], kyds, instruction_first=instruction_first
                )
            else:
                text = build_full_prompt(dhara, g["facts"], kyds)
            # Chat-style wrap similar to TableExtractor user message (raw prompt).
            prompts.append((g["id"], text))
        token_lists = [tokenize_with_myllama(binary, model, t) for _, t in prompts]
        label = mode + (" instruction-first" if instruction_first else "")
        body = report(title, label, prompts, token_lists)
        print(body)
        sections.append(f"## {title} ({label})")
        sections.append("")
        sections.append("```text")
        sections.append(body.rstrip())
        sections.append("```")
        sections.append("")

    shared = [SHARED_KYDS] * len(GROUPS)
    mixed = [SHARED_KYDS, SHARED_KYDS, ALT_KYDS, ALT_KYDS]

    run_case("Shared KYDS, different table facts", "compact", shared)
    run_case("Shared KYDS, different table facts", "full", shared)
    run_case("Mixed KYDS contexts", "compact", mixed)
    run_case(
        "Instruction-first compact experiment (NOT production)",
        "compact",
        shared,
        instruction_first=True,
    )

    sections += [
        "## Recommendation",
        "",
        "Production DHARA compact prompts put **group-specific `excel_facts` first**, then",
        "`COMPACT_INSTRUCTIONS`. Exact common-prefix reuse across groups with shared KYDS is",
        "therefore often **minimal** on the compact path.",
        "",
        "The instruction-first experiment moves static instructions (and optionally shared",
        "KYDS wrapping) before facts. Adopt that ordering in production **only** if Plan 2",
        "real-model runs show better prefill time **without** lower JSON parse success or",
        "metadata quality. Do not change `nmds_llm.py` automatically from this report.",
        "",
    ]

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(sections), encoding="utf-8")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
