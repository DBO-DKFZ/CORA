"""
Sample PMC case-report cases for the ranked-choice arm.

Deliberately simpler than 01_sample_questions.py: plain random sampling with no
category/difficulty metadata and no stratification, because the PMC items have
none (they were never part of the MedQA categorization pool). Each group gets a
fixed number of AI-correct and AI-incorrect cases.

Writes one JSON per group in the same case format 01_sample_questions.py emits,
so the files can be concatenated into that script's manifests.

Usage:
    python scripts/reader_study/01b_ranking_add_pubmed_cases.py --dry-run
    python scripts/reader_study/01b_ranking_add_pubmed_cases.py \\
        --merge-into reader_studies/gastroenterology/manifests_ranked_choice
"""

import argparse
import glob
import importlib.util
import json
import random
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]

# 01_sample_questions.py can't be imported by name (leading digit), so load it by
# path and reuse its case-building and source-cleaning logic rather than copying it.
_spec = importlib.util.spec_from_file_location(
    "_sample_questions", Path(__file__).with_name("01_sample_questions.py")
)
_sq = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_sq)


def load_exclude_ids(patterns: list[str]) -> set[str]:
    """Question ids listed in JSON exclusion files (same format as 01's exclude_ids_from)."""
    ids: set[str] = set()
    for pattern in patterns:
        path_pattern = pattern if Path(pattern).is_absolute() else str(REPO_ROOT / pattern)
        paths = glob.glob(path_pattern, recursive=True)
        if not paths:
            raise SystemExit(f"--exclude-ids-from: no file matches {pattern}")
        for path in paths:
            with open(path, encoding="utf-8") as f:
                items = json.load(f)
            if isinstance(items, dict):
                items = next((v for v in items.values() if isinstance(v, list)), [])
            for item in items:
                if isinstance(item, dict):
                    for key in ("question_id", "id", "qid", "ID"):
                        if key in item:
                            ids.add(str(item[key]))
                            break
    return ids


def load_usable(input_csv: Path, exclude_ids: set[str] | None = None) -> tuple[list[dict], list[dict]]:
    """Return (correct, incorrect) rows that are complete enough to build a case from."""
    import csv

    with open(input_csv, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    print(f"Loading {input_csv} ...\n  {len(rows)} total rows")

    usable = [
        r for r in rows
        if _sq.parse_doc_ids(r.get("used_sources", ""))
        and _sq.DataLoader._has_valid_llm_answer(r)
        and _sq.DataLoader._has_parseable_retrieved_documents(r)
        and _sq.DataLoader._citations_resolve(r)
    ]
    print(f"  {len(usable)} usable (parseable citations, valid answer, parseable documents)")

    if exclude_ids:
        before = len(usable)
        usable = [r for r in usable if r["question_id"] not in exclude_ids]
        print(f"  {before - len(usable)} excluded by --exclude-ids-from ({len(usable)} remaining)")

    correct = [r for r in usable if r["llm_response"].strip() == r["correct_choice"].strip()]
    incorrect = [r for r in usable if r["llm_response"].strip() != r["correct_choice"].strip()]
    print(f"  {len(correct)} AI-correct  |  {len(incorrect)} AI-incorrect")
    return correct, incorrect


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input-csv", type=Path,
                   default=REPO_ROOT / "results/gastroenterology/results_llama4_gastroenterology_pubmed_ranked_choice.csv")
    p.add_argument("--output-dir", type=Path,
                   default=REPO_ROOT / "reader_studies/gastroenterology/manifests_ranked_choice_pubmed")
    # Must match n_groups in gastroenterology_ranking_sample_questions.yaml (00_pipeline.py passes it), or
    # --merge-into will fail on the groups that don't exist there.
    p.add_argument("--n-groups", type=int, default=3)
    p.add_argument("--n-correct", type=int, default=1, help="AI-correct cases per group")
    p.add_argument("--n-incorrect", type=int, default=1, help="AI-incorrect cases per group")
    p.add_argument("--random-seed", type=int, default=42)
    p.add_argument("--clean-sources", action="store_true", default=True)
    p.add_argument("--no-clean-sources", dest="clean_sources", action="store_false")
    p.add_argument("--provider", default="fireworks")
    p.add_argument("--model", default="accounts/fireworks/models/minimax-m3")
    p.add_argument("--local-base-url", default="http://localhost:8080/v1")
    p.add_argument("--max-workers", type=int, default=8)
    p.add_argument("--merge-into", type=Path, default=None,
                   help="Existing manifests dir (group_XX/group_XX.json) to append these cases "
                        "into, renumbering case_index. Omit to only write --output-dir.")
    p.add_argument("--exclude-ids-from", nargs="+", default=[],
                   help="JSON files (globs, relative to the repo root) whose question_ids are left out "
                        "of sampling, same format as exclude_ids_from in the sampling configs.")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()

    random.seed(args.random_seed)
    correct, incorrect = load_usable(args.input_csv, load_exclude_ids(args.exclude_ids_from))

    need_c = args.n_groups * args.n_correct
    need_i = args.n_groups * args.n_incorrect
    for label, pool, need in (("correct", correct, need_c), ("incorrect", incorrect, need_i)):
        if len(pool) < need:
            raise SystemExit(f"Not enough AI-{label} cases: need {need}, have {len(pool)}")

    picked_c = random.sample(correct, need_c)
    picked_i = random.sample(incorrect, need_i)
    print(f"\n  Sampled {need_c} correct + {need_i} incorrect "
          f"({args.n_correct}+{args.n_incorrect} per group, seed={args.random_seed})")

    groups: list[list[dict]] = []
    for g in range(args.n_groups):
        rows = (picked_c[g * args.n_correct:(g + 1) * args.n_correct]
                + picked_i[g * args.n_incorrect:(g + 1) * args.n_incorrect])
        random.shuffle(rows)
        groups.append(rows)

    for g, rows in enumerate(groups, start=1):
        ids = ", ".join(r["question_id"] for r in rows)
        n_inc = sum(1 for r in rows if r["llm_response"].strip() != r["correct_choice"].strip())
        print(f"  group_{g:02d}: {len(rows)} cases ({n_inc} incorrect)  {ids}")

    if args.dry_run:
        print("\nDry run complete — no files written.")
        return

    # Collect unique source texts so each chunk is cleaned once, mirroring 01's behavior.
    sampled = [r for g in groups for r in g]
    unique_texts: dict[str, str] = {}
    for row in sampled:
        docs = json.loads(row["retrieved_documents"])
        for doc_id in _sq.parse_doc_ids(row.get("used_sources", "")):
            idx = doc_id - 1
            if 0 <= idx < len(docs):
                unique_texts.setdefault(_sq.text_cache_key(str(docs[idx])), str(docs[idx]))

    if args.clean_sources:
        print(f"\n  {len(unique_texts)} unique source chunks to clean")
        cache = _sq.SourceCleaner(
            args.provider, args.model, args.local_base_url,
            _CLEANING_SYSTEM_PROMPT, args.max_workers,
        ).clean(unique_texts)
    else:
        print("\n  Skipping LLM cleaning")
        cache = {}

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for g, rows in enumerate(groups, start=1):
        cases = [_sq.build_case(i + 1, row, {}, cache) for i, row in enumerate(rows)]
        group_dir = args.output_dir / f"group_{g:02d}"
        group_dir.mkdir(parents=True, exist_ok=True)
        with open(group_dir / f"group_{g:02d}.json", "w", encoding="utf-8") as f:
            json.dump(cases, f, indent=2, ensure_ascii=False)
    print(f"\nSaved {args.n_groups} groups -> {args.output_dir}/group_XX/group_XX.json")

    if args.merge_into:
        for g in range(1, args.n_groups + 1):
            target = args.merge_into / f"group_{g:02d}" / f"group_{g:02d}.json"
            if not target.exists():
                raise SystemExit(f"--merge-into target missing: {target}")
            existing = json.loads(target.read_text(encoding="utf-8"))
            added = json.loads((args.output_dir / f"group_{g:02d}" / f"group_{g:02d}.json").read_text(encoding="utf-8"))
            # Shuffle so the PMC cases don't always sit at the end of the form,
            # where position (fatigue, practice with the AI) would be confounded
            # with case source.
            merged = existing + added
            random.shuffle(merged)
            for i, case in enumerate(merged, start=1):
                case["case_index"] = i
            target.write_text(json.dumps(merged, indent=2, ensure_ascii=False), encoding="utf-8")
            print(f"  merged -> {target}  ({len(existing)} + {len(added)} = {len(merged)} cases)")


_CLEANING_SYSTEM_PROMPT = """You are a medical text editor. You receive raw extracted text from a medical textbook or clinical guideline. The text may contain:
- Markdown headers (# Header, ## Subheader, ### Subsubheader)
- LaTeX-style expressions ($^{x}$, $_{y}$, $$...$$)
- HTML tags (<sup>, </sup>, <sub>, </sub>, <br>, etc.)
- Incomplete sentences at the start or end from mid-chunk extraction
- Excessive whitespace, line breaks, or repeated blank lines
- Reference markers like [1], [2], (Table 5-3), (Fig. 12), footnote numbers
- Inline image references: ![caption](path)

Your task: rewrite the text as clean, readable markdown that a human reader can easily evaluate.

Rules:
- KEEP all markdown headers (## and ###) — they are essential for navigation. If the text has no headers but contains clearly distinct sections, add appropriate ## or ### headers to label them.
- KEEP bullet lists (- item) and numbered lists for enumerated content such as symptoms, signs, or treatment steps
- KEEP **bold** for key medical terms, drug names, and diagnoses
- Remove all inline image references (![...](...)  lines) and their captions
- Remove all citation/reference markers ([1], [2], (Table 5-3), (Fig. 12), etc.)
- Fix spacing: one blank line between paragraphs, no trailing spaces
- Do NOT add new medical information or change existing content
- Do NOT add disclaimers, commentary, or preamble — output ONLY the cleaned markdown"""


if __name__ == "__main__":
    main()
