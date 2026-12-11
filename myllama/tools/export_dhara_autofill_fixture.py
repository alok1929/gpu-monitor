#!/usr/bin/env python3
"""Export DHARA-shaped autofill tasks for myllama (run from repo root or myllama/)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DHARA = ROOT / "Dhara-Toolkit" / "backend"
MYLLAMA = Path(__file__).resolve().parents[1]
OUT_JSON = MYLLAMA / "tools" / "dhara_autofill" / "dataset_fixture.json"
OUT_H = MYLLAMA / "tools" / "dhara_autofill_tasks.gen.h"

TASK_B_FIELDS = [
    "domain", "subject", "entity", "table_type",
    "geography", "time_period", "frequency", "unit",
]

GROUPS = [
    {
        "id": "g1",
        "title": "D-8 - Deaths By Age, Occupation And Sex",
        "table_facts": {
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
        "table_facts": {
            "filename": "population_age_sex.xlsx",
            "source_kind": "tables",
            "sheets": [{
                "sheet_name": "Table 1",
                "tables": [{
                    "title_context": "Population by Age and Sex",
                    "column_names": ["District", "Age group", "Male", "Female", "Total"],
                    "sample_rows": [
                        ["MCD", "0-4", "10234", "9871", "20105"],
                    ],
                    "row_count": 48,
                }],
            }],
        },
    },
    {
        "id": "g3",
        "title": "Births by District and Sex",
        "table_facts": {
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
        "table_facts": {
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

KYDS = {
    "dataset_name": "Delhi Vital Statistics 2024",
    "department": "Directorate of Economics and Statistics",
    "modality": "Tables from PDF and Excel",
    "update_frequency": "Annual",
    "notes": "Representative multi-group fixture for myllama autofill harness.",
}


def mode_b_suffix(field: str) -> str:
    return (
        f'\n\nNow return ONLY the classification for the single field "{field}". '
        f'Respond with a JSON object: {{"{field}": {{"value": ..., '
        '"human_review_needed": false, "input_type": null, '
        '"input_options": null, "human_review_reason": null}}}}. Valid JSON only.\n'
    )


def catalogue_prompt_blob(group: dict) -> str:
    """Compact catalogue-style user JSON (mirrors nmds_llm compact data-first layout)."""
    user = {
        "excel_facts": group["table_facts"],
        "dataset_context": KYDS,
    }
    return json.dumps(user, indent=0)


def load_dhara_fixture_shared() -> str:
    for p in (
        MYLLAMA / "tools" / "dhara_prompt_fixture.txt",
        ROOT / "myllama" / "tools" / "dhara_prompt_fixture.txt",
    ):
        if p.is_file():
            return p.read_text(encoding="utf-8")
    return ""


def main() -> int:
    sys.path.insert(0, str(DHARA))
    shared_pdf = load_dhara_fixture_shared()
    try:
        from app.services.metadata.nmds_llm import COMPACT_INSTRUCTIONS, METADATA_FIELDS
        compact_instructions = COMPACT_INSTRUCTIONS.strip()
        catalogue_fields = list(METADATA_FIELDS)
    except ImportError:
        compact_instructions = (
            'Return JSON with keys: description, key_statistics, remarks (see nmds_llm COMPACT).'
        )
        catalogue_fields = [
            "title", "product", "category", "geography", "frequency", "time_period",
            "data_source", "description", "last_updated", "future_release",
            "key_statistics", "remarks",
        ]

    tasks = []
    for g in GROUPS:
        cat = {
            "type": "catalogue_nmds",
            "group_id": g["id"],
            "field_id": "_catalogue",
            "user_blob": catalogue_prompt_blob(g),
            "instructions": compact_instructions,
        }
        tasks.append(cat)
        for f in TASK_B_FIELDS:
            tasks.append({
                "type": "task_b_field",
                "group_id": g["id"],
                "field_id": f,
                "suffix": mode_b_suffix(f),
            })

    doc = {
        "kyds": KYDS,
        "shared_pdf_context": shared_pdf[:8000] if shared_pdf else "",
        "groups": GROUPS,
        "tasks": tasks,
        "catalogue_fields": catalogue_fields,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(doc, indent=2), encoding="utf-8")
    print(f"wrote {OUT_JSON} ({len(tasks)} tasks)")

    # C++ header for embedded fallback
    lines = [
        "// Auto-generated by export_dhara_autofill_fixture.py — do not edit.",
        "#pragma once",
        "namespace myllama { namespace dhara_autofill_gen {",
        f"inline constexpr int kNumGroups = {len(GROUPS)};",
        f"inline constexpr int kNumTasks = {len(tasks)};",
        "} }",
    ]
    OUT_H.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {OUT_H}")

    embed = MYLLAMA / "tools" / "dhara_autofill_embed.cpp"
    esc = lambda s: s.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")
    parts = [
        "// Auto-generated by export_dhara_autofill_fixture.py",
        '#include "tools/dhara_autofill_bench.h"',
        "namespace myllama {",
        f"const char kSharedPdfContext[] = R\"DHARA({shared_pdf[:12000]})DHARA\";",
        f"const int kSharedPdfContextLen = (int)sizeof(kSharedPdfContext) - 1;",
    ]
    parts.append("const DharaAutofillTask kAutofillTasks[] = {")
    for t in tasks:
        if t["type"] == "task_b_field":
            suf = esc(t["suffix"] + "<end_of_turn>\n<start_of_turn>model\n")
            parts.append(
                f'  {{"{t["group_id"]}", "{t["field_id"]}", "{t["type"]}", "", "{suf}"}},'
            )
        else:
            blob = esc(t["user_blob"][:4000])
            ins = esc(t["instructions"][:2000])
            parts.append(
                f'  {{"{t["group_id"]}", "{t["field_id"]}", "{t["type"]}", "{blob}", "{ins}"}},'
            )
    parts.append("};")
    parts.append(f"const int kNumAutofillTasks = {len(tasks)};")
    for i, g in enumerate(GROUPS):
        parts.append(f'static const char kGroupTitle{i}[] = "{esc(g["title"])}";')
    parts.append("const DharaAutofillGroup kAutofillGroups[] = {")
    for i, g in enumerate(GROUPS):
        parts.append(f'  {{"{g["id"]}", kGroupTitle{i}}},')
    parts.append("};")
    parts.append(f"const int kNumAutofillGroups = {len(GROUPS)};")
    parts.append("} // namespace myllama")
    embed.write_text("\n".join(parts), encoding="utf-8")
    print(f"wrote {embed}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())