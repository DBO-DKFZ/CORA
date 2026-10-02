"""
Attach the Q2 investigation question to ranked-choice manifest cases.

The ranked-choice arm shows each case twice-ranked diagnosis options (Q1, which
went through retrieval/answering) plus a next-investigation question (Q2, which
deliberately did NOT -- there is no AI answer for it). The results CSVs that
01_sample_questions.py / 01b_ranking_add_pubmed_cases.py sample from only carry Q1,
so Q2 is joined back in here from the paired-items files the two questions were
generated in:

  MedQA cases   question_id == source_question_id  in the MedQA paired items
  PubMed cases  question_id == source_pmcid (PMC...) in the PubMed paired items

Also swaps the stem's closing lead-in. The CSV stem ends with the single-best
lead-in the LLM answerer was given ("What is the most likely diagnosis?"),
which contradicts asking the reader to rank; it is replaced with the ranking
lead-in, and the original stem is kept in question_llm.

Run after 01 (and 01b --merge-into), before 02:

    python scripts/reader_study/01c_ranking_add_investigation.py \\
        --manifests-dir reader_studies/gastroenterology/manifests_ranked_choice

Idempotent: re-running leaves already-attached cases unchanged.
"""

import argparse
import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]

# Closing lead-ins the answerer stems end with (MedQA export / PubMed export).
LLM_LEAD_INS = (
    "What is the most likely diagnosis?",
    "Which is the most likely diagnosis?",
)
RANKING_LEAD_IN = "Rank the diagnoses from most to least likely."


def load_index(path: Path, id_key: str) -> dict[str, dict]:
    index = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            if row.get("pair_kept"):
                index[str(row[id_key])] = row
    return index


def swap_lead_in(question: str) -> str | None:
    """Return the stem with its closing LLM lead-in replaced, or None if it
    doesn't end with a known one (left alone rather than guessed at)."""
    stripped = question.rstrip()
    for lead in LLM_LEAD_INS:
        if stripped.endswith(lead):
            return stripped[: -len(lead)] + RANKING_LEAD_IN
    return None


def investigation_of(row: dict, question_id: str) -> dict:
    inv = row.get("investigation_item") or {}
    options = inv.get("options") or {}
    correct = inv.get("correct_choice")
    if not inv.get("lead_in") or not options or correct not in options:
        raise SystemExit(f"question_id={question_id}: paired item has no usable investigation_item")
    return {"lead_in": inv["lead_in"].strip(), "options": options, "correct_choice": correct}


def main() -> None:
    ap = argparse.ArgumentParser(description="Attach Q2 investigation questions to ranked-choice manifests.")
    ap.add_argument("--manifests-dir", type=Path, required=True,
                    help="Directory with group_XX/group_XX.json (after 01 + 01b --merge-into)")
    ap.add_argument("--medqa-paired", type=Path,
                    default=REPO_ROOT / "Data/medqa/gastroenterology/generated/paired_items_full.jsonl")
    ap.add_argument("--pubmed-paired", type=Path,
                    default=REPO_ROOT / "Data/pubmed_cases/gastroenterology/generated/paired_items_lengthfix_full.jsonl")
    ap.add_argument("--dry-run", action="store_true", help="Report what would change without writing")
    args = ap.parse_args()

    medqa = load_index(args.medqa_paired, "source_question_id")
    pubmed = load_index(args.pubmed_paired, "source_pmcid")
    print(f"Indexed {len(medqa)} MedQA and {len(pubmed)} PubMed kept pairs")

    group_files = sorted(args.manifests_dir.glob("group_*/group_*.json"))
    if not group_files:
        raise SystemExit(f"No group_*/group_*.json under {args.manifests_dir}")

    missing, no_lead_in, attached, already = [], [], 0, 0
    loaded = {path: json.loads(path.read_text(encoding="utf-8")) for path in group_files}
    for path, cases in loaded.items():
        for case in cases:
            qid = str(case["question_id"])
            if "investigation" in case:
                already += 1
                continue
            row = (pubmed if qid.startswith("PMC") else medqa).get(qid)
            if row is None:
                missing.append(f"{path.parent.name}/case {case['case_index']} ({qid})")
                continue
            case["investigation"] = investigation_of(row, qid)
            new_q = swap_lead_in(case["question"])
            if new_q is None:
                no_lead_in.append(f"{path.parent.name}/case {case['case_index']} ({qid})")
            else:
                case["question_llm"] = case["question"]
                case["question"] = new_q
            attached += 1

    # Check before writing anything, so a bad join never leaves some groups
    # updated and others not; listing every miss at once, not one per run.
    if missing:
        raise SystemExit("No paired item found for (nothing written):\n  " + "\n  ".join(missing))
    if not args.dry_run:
        for path, cases in loaded.items():
            path.write_text(json.dumps(cases, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"{attached} case(s) given a Q2 investigation question, {already} already had one"
          f"{' (dry run, nothing written)' if args.dry_run else ''}")
    if no_lead_in:
        print(f"  WARNING: stem lead-in not recognised, left unchanged for {len(no_lead_in)} case(s):\n    "
              + "\n    ".join(no_lead_in))


if __name__ == "__main__":
    main()
