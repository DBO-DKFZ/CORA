"""Convert Data/pubmed_cases/gastroenterology/generated/paired_items.jsonl into the MedQA-style JSON that
run_agentic_retrieval.py / run_answerer.py expect.

Each row in paired_items.jsonl is ONE case report holding a shared vignette
plus TWO single-best-answer questions (diagnosis_item, investigation_item).
run_answerer.py has no notion of a pair -- it answers one question per record
-- so each kept question becomes its own MedQA entry: same vignette text,
different lead_in/options, sharing pair_id (= source_pmcid) and
question_type in metadata so downstream analysis can identify and, if
needed, cluster/exclude on the pair.

    python -m item_generation.pubmed_cases.exports.export_medqa_schema \
        --input Data/pubmed_cases/gastroenterology/generated/paired_items.jsonl \
        --method diagnosis_only

--method mirrors item_generation/medqa/exports/export_medqa_schema.py's option
of the same name (that script's "combined" mode has no equivalent here):
  diagnosis_only  One entry per pair: just the diagnosis question.
  separate        (default) Two independent entries per pair, one for
                  diagnosis and one for investigation, sharing pair_id and
                  tagged by question_type so downstream analysis can regroup.

In diagnosis_only mode the id is the source_pmcid itself (one entry per row,
so no collision risk) -- matching how the medqa export keys diagnosis_only
entries by source_question_id, and traceable without going through metadata.
separate mode keeps the existing sequential id (0, 1, 2, ...); a diagnosis
and its paired investigation still share pair_id in metadata, but the id
itself is NOT the source_pmcid there -- join on metadata.source_pmcid, not id.

Default keeps only rows where pair_kept=true (both questions independently
verified) -- see generate_paired_items.py: "THE PAIR IS THE UNIT... a case is
kept only if BOTH questions survive verification." Pass --include-singles to
also emit the diagnosis-only / investigation-only survivors from rows whose
pair was rejected (real signal exists there too: e.g. 15 diagnosis_kept and
111 investigation_kept rows in the current file that are not part of a kept
pair), each still tagged with its own pair_id for traceability even though
its partner question is absent. include_singles has no effect in
diagnosis_only mode's OWN survivors (a diagnosis_kept row with no kept pair
is still emitted either way) -- it only matters for whether an
investigation-only survivor could ever be emitted, which diagnosis_only mode
never does regardless.
"""

import json
import os
import argparse

METHODS = ("diagnosis_only", "separate")

ITEM_KINDS = (
    ("diagnosis_item", "diagnosis_kept", "diagnosis"),
    ("investigation_item", "investigation_kept", "investigation"),
)


def convert(input_jsonl: str, output_json: str, include_singles: bool, method: str = "separate") -> None:
    questions = {}
    n_rows = n_pairs = n_singles = 0
    kinds = ITEM_KINDS if method == "separate" else ITEM_KINDS[:1]

    with open(input_jsonl, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            n_rows += 1
            row = json.loads(line)

            pair_kept = row.get("pair_kept", False)
            if pair_kept:
                n_pairs += 1
            elif not include_singles:
                continue

            vignette = (row.get("vignette") or "").strip()
            pair_id = row.get("source_pmcid")

            for item_key, kept_key, question_type in kinds:
                item = row.get(item_key)
                if not item:
                    continue
                kept = pair_kept or item.get(kept_key, False)
                if not kept:
                    continue
                if not pair_kept:
                    n_singles += 1

                lead_in = (item.get("lead_in") or "").strip()
                question = f"{vignette}\n\n{lead_in}".strip()
                correct_choice = item["correct_choice"]

                q_id = str(pair_id) if method == "diagnosis_only" else str(len(questions))
                questions[q_id] = {
                    "id": q_id,
                    "question": question,
                    "answer_options": item["options"],
                    "correct_choice": [correct_choice],
                    "correct_answer": item["options"].get(correct_choice),
                    "explanation": item.get("explanation"),
                    "metadata": {
                        "source": "pubmed_paired_item",
                        "pair_id": pair_id,
                        "paired": pair_kept,
                        "source_pmcid": row.get("source_pmcid"),
                        "source_pmid": row.get("source_pmid"),
                        "source_doi": row.get("source_doi"),
                        "question_type": question_type,
                        "owning_discipline": item.get("owning_discipline"),
                        "requires_image": row.get("requires_image"),
                        "diagnosis_basis": row.get("diagnosis_basis"),
                    },
                }

    with open(output_json, "w", encoding="utf-8") as f:
        json.dump({"questions": questions}, f, indent=2, ensure_ascii=False)

    print(f"Read {n_rows} paired-item rows ({n_pairs} with pair_kept=true).")
    print(f"Wrote {len(questions)} MedQA-style questions -> {output_json}")
    if include_singles:
        print(f"  of which {n_singles} are singleton survivors from a rejected pair")


def _infer_specialty(input_path: str) -> str:
    parts = input_path.replace(os.sep, "/").split("/")
    if "pubmed_cases" in parts:
        idx = parts.index("pubmed_cases")
        if idx + 1 < len(parts):
            return parts[idx + 1]
    return "unknown"


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--input", default="Data/pubmed_cases/gastroenterology/generated/paired_items.jsonl")
    p.add_argument("--output", default=None,
                   help="Defaults to /home/t252a/data/<specialty>/medqa_<specialty>_pubmed_<method>.json")
    p.add_argument("--method", choices=METHODS, default="separate",
                   help="diagnosis_only | separate (default)")
    p.add_argument("--include-singles", action="store_true",
                   help="Also emit diagnosis-only/investigation-only survivors "
                        "from rows whose pair was not fully kept.")
    args = p.parse_args()

    output = args.output
    if output is None:
        specialty = _infer_specialty(args.input)
        output = f"/home/t252a/data/{specialty}/medqa_{specialty}_pubmed_{args.method}.json"

    convert(args.input, output, args.include_singles, args.method)
