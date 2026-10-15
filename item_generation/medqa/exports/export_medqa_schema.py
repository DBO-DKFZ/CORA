"""Convert Data/medqa/<specialty>/generated/paired_items_full.jsonl into the MedQA-style
JSON that run_agentic_retrieval.py / run_answerer.py expect.

Each row in paired_items_full.jsonl is ONE source MedQA question holding a shared
vignette plus TWO questions (diagnosis_item, investigation_item). --method controls
how a kept pair turns into MedQA entries:

  diagnosis_only  One entry per pair: just the diagnosis question. Investigation
                  is dropped.
  separate        (default) Two independent entries per pair, one for diagnosis
                  and one for investigation, each retrieved/answered on its own.
                  Same as diagnosis_only plus a second entry, sharing pair_id and
                  tagged by question_type so downstream analysis can regroup them.
  combined        One entry per pair that merges both questions into a single
                  retrieval unit: the question text carries both lead-ins, and
                  answer_options carries both option sets under "Dx-"/"Inv"-
                  prefixed keys (plain A-D would collide between the two
                  sub-questions). correct_choice is a two-element list
                  ["Dx-<letter>", "Inv-<letter>"]; run_agentic_retrieval.py's own
                  output record only keeps correct_choice[0] (the diagnosis
                  answer), so both answers are additionally written out
                  unprefixed in metadata (diagnosis_correct_choice /
                  investigation_correct_choice) for lossless downstream grading.

    python -m item_generation.medqa.exports.export_medqa_schema \
        --input Data/medqa/gastroenterology/generated/paired_items_full.jsonl \
        --method combined

Only rows with pair_kept=true are emitted. Unlike the pubmed_cases pipeline,
pair_kept here is defined as diagnosis_kept AND investigation_kept (see
generate_paired_items.py), so there are no independent single-question survivors
to optionally include.

item['diagnosis_item']['lead_in'] itself asks the reader to rank the options
-- see [[project_reader_study_format_split]] -- but correct_choice is still
the single top-ranked letter. This script replaces that ranking lead_in with
DIAGNOSIS_LEAD_IN ("What is the most likely diagnosis?") since the output
here is single-best-answer schema for an LLM answerer, not the reader study;
the ranking lead_in is applied separately when building the reader study.
"""

import json
import os
import argparse

METHODS = ("diagnosis_only", "separate", "combined")

# item['lead_in'] for diagnosis questions is the reader-study ranking prompt
# ("Rank the diagnoses from most to least likely.") -- not appropriate for an
# LLM answerer, which should just pick one answer. The ranking lead-in is
# reader-study-specific and is applied separately when building that study.
DIAGNOSIS_LEAD_IN = "What is the most likely diagnosis?"


def _add_single(questions: dict, vignette: str, item: dict, question_type: str,
                 source_question_id, specialty, owning_discipline, row: dict) -> None:
    if question_type == "diagnosis":
        lead_in = DIAGNOSIS_LEAD_IN
    else:
        lead_in = (item.get("lead_in") or "").strip()
    question = f"{vignette}\n\n{lead_in}".strip()
    correct_choice = item["correct_choice"]

    # Keep the original pool question_id so retrieval results/categories_csv
    # entries keyed by it still line up. diagnosis and investigation share a
    # source_question_id, so investigation gets a suffix to stay unique.
    q_id = str(source_question_id) if question_type == "diagnosis" \
        else f"{source_question_id}_investigation"
    questions[q_id] = {
        "id": q_id,
        "question": question,
        "answer_options": item["options"],
        "correct_choice": [correct_choice],
        "correct_answer": item["options"].get(correct_choice),
        "explanation": item.get("explanation"),
        "metadata": {
            "source": "medqa_paired_item",
            "pair_id": source_question_id,
            "paired": True,
            "source_question_id": source_question_id,
            "specialty": specialty,
            "question_type": question_type,
            "owning_discipline": item.get("owning_discipline") or owning_discipline,
            "gen_model": row.get("gen_model"),
            "verifier_model": row.get("verifier_model"),
        },
    }


def _add_combined(questions: dict, vignette: str, dx: dict, inv: dict,
                   source_question_id, specialty, owning_discipline, row: dict) -> None:
    dx_lead_in = DIAGNOSIS_LEAD_IN
    inv_lead_in = (inv.get("lead_in") or "").strip()
    question = f"{vignette}\n\n{dx_lead_in}\n\n{inv_lead_in}".strip()

    dx_correct = dx["correct_choice"]
    inv_correct = inv["correct_choice"]
    answer_options = {f"Dx-{k}": v for k, v in dx["options"].items()}
    answer_options.update({f"Inv-{k}": v for k, v in inv["options"].items()})

    q_id = str(source_question_id)
    questions[q_id] = {
        "id": q_id,
        "question": question,
        "answer_options": answer_options,
        "correct_choice": [f"Dx-{dx_correct}", f"Inv-{inv_correct}"],
        "correct_answer": (
            f"Diagnosis: {dx['options'].get(dx_correct)} | "
            f"Investigation: {inv['options'].get(inv_correct)}"
        ),
        "explanation": (
            f"Diagnosis: {dx.get('explanation') or ''}\n\n"
            f"Investigation: {inv.get('explanation') or ''}"
        ),
        "metadata": {
            "source": "medqa_paired_item",
            "pair_id": source_question_id,
            "paired": True,
            "source_question_id": source_question_id,
            "specialty": specialty,
            "question_type": "combined",
            "owning_discipline": dx.get("owning_discipline") or owning_discipline,
            "gen_model": row.get("gen_model"),
            "verifier_model": row.get("verifier_model"),
            "diagnosis_correct_choice": dx_correct,
            "investigation_correct_choice": inv_correct,
        },
    }


def convert(input_jsonl: str, output_json: str, method: str) -> None:
    questions = {}
    n_rows = n_pairs = 0

    with open(input_jsonl, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            n_rows += 1
            row = json.loads(line)

            if not row.get("pair_kept", False):
                continue
            n_pairs += 1

            vignette = (row.get("vignette") or "").strip()
            source_question_id = row.get("source_question_id")
            specialty = row.get("specialty")
            owning_discipline = (row.get("prepared") or {}).get("owning_discipline")
            dx = row.get("diagnosis_item")
            inv = row.get("investigation_item")

            if method == "combined":
                if dx and inv:
                    _add_combined(questions, vignette, dx, inv, source_question_id,
                                  specialty, owning_discipline, row)
                continue

            if dx:
                _add_single(questions, vignette, dx, "diagnosis", source_question_id,
                            specialty, owning_discipline, row)
            if method == "separate" and inv:
                _add_single(questions, vignette, inv, "investigation", source_question_id,
                            specialty, owning_discipline, row)

    with open(output_json, "w", encoding="utf-8") as f:
        json.dump({"questions": questions}, f, indent=2, ensure_ascii=False)

    print(f"Read {n_rows} paired-item rows ({n_pairs} with pair_kept=true).")
    print(f"Wrote {len(questions)} MedQA-style questions (method={method}) -> {output_json}")


def _infer_specialty(input_path: str) -> str:
    parts = input_path.replace(os.sep, "/").split("/")
    if "medqa" in parts:
        idx = parts.index("medqa")
        if idx + 1 < len(parts):
            return parts[idx + 1]
    return "unknown"


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--input", default="Data/medqa/gastroenterology/generated/paired_items_full.jsonl")
    p.add_argument("--output", default=None,
                   help="Defaults to /home/t252a/data/<specialty>/medqa_<specialty>_generated_paired_<method>.json")
    p.add_argument("--method", choices=METHODS, default="separate",
                   help="diagnosis_only | separate (default) | combined")
    args = p.parse_args()

    output = args.output
    if output is None:
        specialty = _infer_specialty(args.input)
        output = f"/home/t252a/data/{specialty}/medqa_{specialty}_generated_paired_{args.method}.json"

    convert(args.input, output, args.method)
