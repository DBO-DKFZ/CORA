"""
generate_diagnosis_items.py

Turn open-access gastroenterology case reports into USMLE / MedQA-style
single-best-answer multiple-choice vignettes.

For each case report we run two LLM passes:
  1. GENERATE  — propose 1-2 candidate diagnosis questions the case
                 actually supports,
                 each with a leakage-free stem, 5 options, a keyed answer, and an
                 explanation grounded in the source.
  2. VERIFY    — an adversarial reviewer independently solves each item and checks
                 for answer leakage, multiple-correct options, groundedness, and
                 image dependence. An item is KEPT only if the reviewer's answer
                 matches the key and all checks pass.

Both kept and rejected items are written to the output (with the verifier's
verdict) so quality can be eyeballed. The script is resumable: source PMCIDs
already present in the output JSONL are skipped.

Usage:
    python -m item_generation.pubmed_cases.generate_diagnosis_items --config configs/item_generation/generate_vignettes_gastroenterology.yaml
"""

import argparse
import json
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import tqdm
import yaml
from item_generation.common.llm import call_llm, make_client, parse_json, retry

_parse_json = parse_json
_retry = retry


REQUIRED_KEYS = ("model", "provider", "input_jsonl", "output_jsonl")

QUESTION_TYPES = ("diagnosis",)

GENERATOR_SYSTEM = """You are a medical board-exam question writer. From a single published gastroenterology case report, write USMLE / MedQA-style single-best-answer multiple-choice questions.

Generate ONLY diagnosis questions the case genuinely supports — usually 1, occasionally 2. Write ONLY diagnosis questions (the most likely diagnosis given the clinical findings). Do NOT write any other type of question (no next_step, treatment, association, epidemiology, mechanism, prognosis, etc.). Do NOT force a question the case does not clearly support.

Most case reports support exactly ONE diagnosis question — default to a single question. Write a second question ONLY when the case presents a genuinely distinct diagnosis (e.g. two separate, independent conditions in the same patient). If you write two questions, they MUST target different diagnoses: the two questions may not share the same keyed answer, and neither may be a reworded restatement of the other.

Rules for every question:
- The vignette (stem) is a self-contained clinical scenario built ONLY from the case's clinical facts: demographics, history, examination, laboratory and histopathology findings described in the text.
- CRITICAL — NO ANSWER LEAKAGE. The stem must not state the final diagnosis or the name of the entity being asked about. Describe findings and never name the disease.
- Exactly 5 options labelled A–E: one unambiguously correct, four plausible distractors drawn from the differentials or alternative managements discussed in the case or otherwise clinically reasonable.
- The keyed correct answer must be supported by, and verifiable from, the case text.
- If the item can only be answered by viewing an actual image, clinical photograph, or histology slide (i.e. the morphology is not described in words), set requires_image to true; otherwise false.
- difficulty is one of: easy, medium, hard.

Output ONLY a JSON object, no markdown and no surrounding text:
{
  "questions": [
    {
      "question_type": "diagnosis",
      "vignette": "<clinical stem, no answer leakage>",
      "lead_in": "<the question sentence, e.g. 'Which is the most likely diagnosis?'>",
      "options": {"A": "...", "B": "...", "C": "...", "D": "...", "E": "..."},
      "correct_choice": "A|B|C|D|E",
      "explanation": "<why the answer is correct, grounded in the case>",
      "requires_image": true|false,
      "difficulty": "easy|medium|hard"
    }
  ]
}"""

VERIFIER_SYSTEM = """You are a strict, adversarial medical exam-item reviewer. You are given the SOURCE case report and ONE candidate multiple-choice item. Evaluate it and return ONLY JSON.

Perform these checks:
- predicted_answer: independently solve the item using clinical reasoning and the source. Give the single letter (A-E) you believe is correct.
- single_correct: true if exactly one option is defensibly correct (not two equally valid, not none).
- has_leakage: true if the stem reveals the answer (e.g. it names the diagnosis that the question asks the test-taker to identify).
- grounded: true if the item's keyed correct answer is supported by the source case text.
- answerable_without_image: true if the item can be answered from the text alone, with no figure, photograph, or slide required.
- verdict: "keep" only if single_correct AND (not has_leakage) AND grounded AND answerable_without_image; otherwise "reject".
- reason: one short sentence.

Output ONLY this JSON object, no markdown or extra text:
{"predicted_answer":"A","single_correct":true,"has_leakage":false,"grounded":true,"answerable_without_image":true,"verdict":"keep","reason":"..."}"""


def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    missing = [k for k in REQUIRED_KEYS if k not in cfg]
    if missing:
        raise KeyError(f"Missing required config keys: {missing}")
    return cfg


def format_case(record: dict, body_char_limit: int) -> str:
    body = record.get("body", "") or ""
    if len(body) > body_char_limit:
        body = body[:body_char_limit] + "\n[...truncated...]"
    return (
        f"TITLE: {record.get('title','')}\n"
        f"JOURNAL: {record.get('journal','')} ({record.get('year','')})\n\n"
        f"ABSTRACT:\n{record.get('abstract','')}\n\n"
        f"FULL TEXT:\n{body}"
    )


def verify_item(client, cfg, item, case_text, verbose):
    vmodel = cfg.get("verifier_model", cfg["model"])
    vprovider = cfg.get("verifier_provider", cfg["provider"])
    user = (
        f"SOURCE CASE REPORT:\n{case_text}\n\n"
        f"CANDIDATE ITEM:\n{json.dumps(item, ensure_ascii=False)}"
    )
    raw = _retry(
        lambda: call_llm(client, vmodel, vprovider, VERIFIER_SYSTEM, user, max_tokens=600),
        verbose=verbose, what="verify",
    )
    if raw is None:
        return None
    try:
        return _parse_json(raw)
    except Exception:
        return None


def process_case(record, gen_client, ver_client, cfg, verbose):
    case_text = format_case(record, cfg.get("body_char_limit", 14000))
    raw = _retry(
        lambda: call_llm(gen_client, cfg["model"], cfg["provider"], GENERATOR_SYSTEM, case_text, max_tokens=4096),
        verbose=verbose, what="generate",
    )
    if raw is None:
        return None
    try:
        questions = _parse_json(raw).get("questions", [])
    except Exception:
        if verbose:
            tqdm.tqdm.write(f"  parse fail for {record.get('pmcid')}: {raw[:200]!r}")
        return []

    rows = []
    # Enforce distinct diagnoses within a single case report: two kept questions
    # from the same article must not share the same keyed answer (the verifier
    # checks each item independently and cannot catch a duplicate sibling).
    seen_answers = set()
    for item in questions:
        # Restrict to the allowed question types regardless of what the model returns.
        if item.get("question_type") not in QUESTION_TYPES:
            continue
        verdict = verify_item(ver_client, cfg, item, case_text, verbose) or {}
        key = str(item.get("correct_choice", "")).strip().upper()[:1]
        pred = str(verdict.get("predicted_answer", "")).strip().upper()[:1]
        kept = (
            verdict.get("verdict") == "keep"
            and pred == key
            and key in {"A", "B", "C", "D", "E"}
        )
        # Drop same-answer duplicate questions from the same case report.
        answer_text = str((item.get("options") or {}).get(key, "")).strip().lower()
        if kept and answer_text:
            if answer_text in seen_answers:
                kept = False
                verdict["reason"] = "duplicate diagnosis: same answer as another question from this case report"
            else:
                seen_answers.add(answer_text)
        rows.append({
            "source_pmcid": record.get("pmcid"),
            "source_pmid": record.get("pmid"),
            "source_doi": record.get("doi"),
            "source_title": record.get("title"),
            "source_journal": record.get("journal"),
            "question_type": item.get("question_type"),
            "difficulty": item.get("difficulty"),
            "requires_image": item.get("requires_image"),
            "vignette": item.get("vignette"),
            "lead_in": item.get("lead_in"),
            "options": item.get("options"),
            "correct_choice": key,
            "explanation": item.get("explanation"),
            "verifier_predicted": pred,
            "verifier_verdict": verdict.get("verdict"),
            "verifier_reason": verdict.get("reason"),
            "single_correct": verdict.get("single_correct"),
            "has_leakage": verdict.get("has_leakage"),
            "grounded": verdict.get("grounded"),
            "answerable_without_image": verdict.get("answerable_without_image"),
            "kept": kept,
            "gen_model": cfg["model"],
        })
    return rows


def load_records(path, sample_size):
    records = [json.loads(l) for l in open(path, encoding="utf-8")]
    if sample_size and sample_size < len(records):
        step = max(1, len(records) // sample_size)
        records = records[::step][:sample_size]   # spread across the corpus
    return records


def load_done_pmcids(path: Path) -> set:
    if not path.exists():
        return set()
    done = set()
    with open(path, encoding="utf-8") as f:
        for line in f:
            try:
                done.add(json.loads(line)["source_pmcid"])
            except Exception:
                continue
    return done


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    cfg = load_config(args.config)
    verbose = cfg.get("verbose", True)
    output_path = Path(cfg["output_jsonl"])
    output_path.parent.mkdir(parents=True, exist_ok=True)

    records = load_records(cfg["input_jsonl"], cfg.get("sample_size"))
    done = load_done_pmcids(output_path)
    remaining = [r for r in records if r.get("pmcid") not in done]
    print(f"Cases: {len(records)} | done: {len(done)} | remaining: {len(remaining)}")
    if not remaining:
        print("Nothing to do.")
        return

    gen_client = make_client(cfg["provider"])
    ver_client = make_client(cfg.get("verifier_provider", cfg["provider"]))

    n_items = n_kept = 0
    out = open(output_path, "a", encoding="utf-8")
    bar = tqdm.tqdm(total=len(remaining), desc="Generating", unit="case")
    with ThreadPoolExecutor(max_workers=cfg.get("max_workers", 4)) as pool:
        futures = {pool.submit(process_case, r, gen_client, ver_client, cfg, verbose): r for r in remaining}
        for fut in as_completed(futures):
            r = futures[fut]
            try:
                rows = fut.result()
            except Exception as e:
                tqdm.tqdm.write(f"  error on {r.get('pmcid')}: {e}")
                rows = None
            if rows:
                for row in rows:
                    out.write(json.dumps(row, ensure_ascii=False) + "\n")
                    n_items += 1
                    n_kept += bool(row["kept"])
                out.flush()
                if verbose:
                    kept = sum(x["kept"] for x in rows)
                    types = ",".join(x["question_type"] or "?" for x in rows)
                    tqdm.tqdm.write(f"  [{r.get('pmcid')}] {len(rows)} items, {kept} kept ({types})")
            bar.update(1)
            bar.set_postfix(items=n_items, kept=n_kept)
    bar.close()
    out.close()
    print(f"\nDone. {n_kept}/{n_items} items kept across {len(remaining)} cases → {output_path}")


if __name__ == "__main__":
    main()
