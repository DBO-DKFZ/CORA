"""
Combine the per-group reader-study result CSVs into a single long-format CSV,
enriched with per-question metadata from results/dermatology/question_categories_cleaned.csv.

Each results CSV (one per group, exported from Jotform) is matched to its
ground-truth group_XX.json (the file 07_create_jotform_survey.py built the form
from). The JSON gives, per case, the question_id, correct choice, the LLM's
chosen answer, the prevalence, and how many sources were cited -- the source
count is what lets us slice the repeated CSV columns back into cases.

Per case the form (and therefore each CSV row) records, in order:
  1. "Select your answer."                      -> initial answer (pre-LLM)
  2. one "...supports the LLM's answer?" column  -> per cited source
     ... (as many as the case has sources)
  3. "Having seen the LLM's answer ..."          -> final answer (post-LLM)

Two long-format CSVs are written, both enriched with the metadata columns
(merged on question_id):
  --out          one row per participant x case          (responses.csv)
  --out-sources  one row per participant x cited document (source_ratings.csv),
                 holding that participant's support rating for the document

Usage:
  python scripts/reader_study/12_combine_results.py
  python scripts/reader_study/12_combine_results.py \
      --results-dir results/dermatology/reader_study \
      --truth-dir reader_studies/dermatology/materials/en \
      --metadata results/dermatology/question_categories_cleaned.csv \
      --out results/dermatology/reader_study/responses.csv \
      --out-sources results/dermatology/reader_study/source_ratings.csv
"""

import argparse
import csv
import json
import re
from pathlib import Path

import pandas as pd

# ---------------------------------------------------------------------------
# Metadata columns to attach to every response, taken from the metadata CSV
# (results/dermatology/question_categories_cleaned.csv) and joined on question_id.
# Edit this list to change which metadata appears in the combined output.
# ---------------------------------------------------------------------------
METADATA_COLUMNS = [
    "question_type",        # question type
    "disease_category",     # disease category
    "disease_prevalence",   # disease prevalence
    "original_disease",     # original disease
    "canonical_disease",    # canonical disease
    "disease_subcategory",  # disease subcategory
    "question_structure",   # question structure
]

# Fixed leading columns Jotform exports before the per-case blocks.
LEAD_COLS = 8  # Submission Date, PID, role, derm yrs, GP yrs, board cert, consent, AI tools
DERM_YEARS_COL = 3
GP_YEARS_COL = 4

# Physicians reporting one of these roles are outside the study's target
# population (dermatologists / dermatology residents) and are dropped from
# both output CSVs by default -- this is the single point that decides who
# is "in the cohort" for every downstream script and notebook. Pass
# --include-excluded-roles to keep them in for a full-sample sensitivity run.
EXCLUDED_ROLES = ("rheumatologist",)


def letter(value: str) -> str | None:
    """'B. Cushing's syndrome' -> 'B'. Returns None for blank/unparseable cells."""
    if value is None:
        return None
    m = re.match(r"\s*([A-Z])\.", value.strip())
    return m.group(1) if m else None


def find_truth(truth_dir: Path, group: str) -> list[dict]:
    path = truth_dir / group / f"{group}.json"
    if not path.exists():
        raise FileNotFoundError(f"Ground-truth file not found: {path}")
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def parse_csv(csv_path: Path, cases: list[dict]) -> tuple[list[dict], list[dict]]:
    """Parse one group CSV into two long-format record lists:
      - case records:   one row per participant x case
      - source records: one row per participant x cited document (its support rating)
    Both are driven by the per-case source counts from the ground truth.
    """
    with open(csv_path, encoding="utf-8-sig") as f:
        rows = list(csv.reader(f))
    header, data_rows = rows[0], rows[1:]

    # Build the column layout from the ground truth and verify it lines up.
    expected = LEAD_COLS + sum(1 + len(c["used_sources"]) + 1 for c in cases) + 1
    if len(header) != expected:
        raise ValueError(
            f"{csv_path.name}: expected {expected} columns from JSON layout, "
            f"got {len(header)}. Did the form structure change?"
        )

    records = []
    source_records = []
    for row in data_rows:
        if not any(cell.strip() for cell in row):
            continue  # skip fully blank rows
        pid = row[1].strip()
        role = row[2].strip()
        derm_years = row[DERM_YEARS_COL].strip()
        gp_years = row[GP_YEARS_COL].strip()
        years_experience = derm_years or gp_years
        col = LEAD_COLS
        for case in cases:
            n_src = len(case["used_sources"])
            initial = row[col]
            supports = row[col + 1 : col + 1 + n_src]
            final = row[col + 1 + n_src]
            col += 1 + n_src + 1

            init_l, final_l = letter(initial), letter(final)
            correct = case["correct_choice"]
            llm = case["llm_chosen_answer"]
            options = case.get("answer_options", {})
            support_flags = [s.strip().lower().startswith("supports") for s in supports if s.strip()]

            # One row per cited document this participant rated (or left blank).
            for i, src in enumerate(case["used_sources"]):
                rating = supports[i].strip() if i < len(supports) else ""
                supports_llm = None if not rating else rating.lower().startswith("supports")
                source_records.append({
                    "pid": pid,  # role / experience live in responses.csv, keyed on pid
                    "results_file": csv_path.stem,
                    "case_index": case["case_index"],
                    "question_id": str(case["question_id"]),
                    "source_position": i + 1,            # order shown in the form (1-based)
                    "document_id": src.get("document_id"),
                    "rating": rating or None,            # raw cell, e.g. "Supports" / "Does not support"
                    "supports_llm": supports_llm,        # True / False / None (not rated)
                    "llm_answer": llm,
                    "correct_choice": correct,
                    "llm_is_correct": bool(case["llm_is_correct"]),
                })

            records.append({
                "pid": pid,
                "role": role,
                "derm_years": derm_years,
                "gp_years": gp_years,
                "years_experience": years_experience,
                "results_file": csv_path.stem,
                "case_index": case["case_index"],
                "question_id": str(case["question_id"]),
                "n_sources": n_src,
                "correct_choice": correct,
                "correct_answer_text": options.get(correct),
                "llm_answer": llm,
                "llm_answer_text": options.get(llm),
                "llm_is_correct": bool(case["llm_is_correct"]),
                "initial_answer": init_l,
                "final_answer": final_l,
                "initial_correct": None if init_l is None else init_l == correct,
                "final_correct": None if final_l is None else final_l == correct,
                "answered": init_l is not None and final_l is not None,
                "changed_answer": None if (init_l is None or final_l is None) else init_l != final_l,
                "initial_eq_llm": None if init_l is None else init_l == llm,
                "final_eq_llm": None if final_l is None else final_l == llm,
                "switched_to_llm": None if (init_l is None or final_l is None)
                                   else (init_l != llm and final_l == llm),
                "switched_from_llm": None if (init_l is None or final_l is None)
                                     else (init_l == llm and final_l != llm),
                "n_support": sum(support_flags),
                "n_support_rated": len(support_flags),
                "all_sources_support": None if not support_flags else all(support_flags),
                "any_source_supports": None if not support_flags else any(support_flags),
            })
    return records, source_records


def enrich(df: pd.DataFrame, meta: pd.DataFrame | None = None) -> pd.DataFrame:
    """Replace the raw results-file column with a clean integer `group`, and
    optionally merge the question metadata (keyed on question_id)."""
    # Clean group number, e.g. "...group_112026-06-14_15_34_12" -> 11, replacing
    # the raw results-file column.
    pos = df.columns.get_loc("results_file")
    group_num = df["results_file"].str.extract(r"group_(\d{2})", expand=False).astype(int)
    df = df.drop(columns="results_file")
    df.insert(pos, "group", group_num)

    if meta is None:
        return df

    before = len(df)
    df = df.merge(meta, on="question_id", how="left")
    assert len(df) == before, "Merge changed row count -- duplicate question_id in metadata?"

    unmatched = sorted(df.loc[df[METADATA_COLUMNS[0]].isna(), "question_id"].unique())
    if unmatched:
        print(f"  WARNING: {len(unmatched)} question_id(s) had no metadata match: {unmatched}")
    return df


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results-dir", type=Path, default=Path("results/dermatology/reader_study"))
    ap.add_argument("--truth-dir", type=Path, default=Path("reader_studies/dermatology/materials/en"))
    ap.add_argument("--metadata", type=Path, default=Path("results/dermatology/question_categories_cleaned.csv"))
    ap.add_argument("--out", type=Path, default=Path("results/dermatology/reader_study/responses.csv"))
    ap.add_argument("--out-sources", type=Path, default=Path("results/dermatology/reader_study/source_ratings.csv"))
    ap.add_argument("--include-excluded-roles", action="store_true",
                    help="keep physicians outside the target population "
                         f"({', '.join(EXCLUDED_ROLES)}) in both output CSVs "
                         "-- full-sample sensitivity run")
    args = ap.parse_args()

    csv_files = sorted(args.results_dir.glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found in {args.results_dir}")

    all_records, all_source_records = [], []
    for csv_path in csv_files:
        m = re.search(r"group_(\d{2})", csv_path.name)
        if not m:
            print(f"  Skipping (no group_NN in name): {csv_path.name}")
            continue
        group = f"group_{m.group(1)}"
        cases = find_truth(args.truth_dir, group)
        records, source_records = parse_csv(csv_path, cases)
        print(f"  Parsed {csv_path.name}: {group}, "
              f"{len({r['pid'] for r in records})} participant(s), "
              f"{len(records)} responses, {len(source_records)} source ratings")
        all_records.extend(records)
        all_source_records.extend(source_records)

    # Metadata, joined on question_id (shared by both outputs).
    meta = pd.read_csv(args.metadata)
    missing = [c for c in METADATA_COLUMNS if c not in meta.columns]
    if missing:
        raise ValueError(
            f"Metadata columns not found in {args.metadata}: {missing}. "
            f"Available: {list(meta.columns)}"
        )
    meta = meta[["question_id"] + METADATA_COLUMNS].copy()
    meta["question_id"] = meta["question_id"].astype(str)

    df = enrich(pd.DataFrame(all_records), meta)
    # Source ratings keep only question_id; the metadata is joinable from responses.csv.
    src = enrich(pd.DataFrame(all_source_records))

    if not args.include_excluded_roles:
        excluded_pids = sorted(df.loc[df["role"].isin(EXCLUDED_ROLES), "pid"].unique())
        if excluded_pids:
            n_resp_before, n_phys_before = len(df), df["pid"].nunique()
            df = df[~df["pid"].isin(excluded_pids)].copy()
            src = src[~src["pid"].isin(excluded_pids)].copy()
            print(f"\n  Excluded {len(excluded_pids)} physician(s) outside the target "
                  f"population ({', '.join(EXCLUDED_ROLES)}): {', '.join(excluded_pids)} "
                  f"-- {n_phys_before} -> {df['pid'].nunique()} physicians, "
                  f"{n_resp_before} -> {len(df)} responses. "
                  f"Pass --include-excluded-roles to keep them (sensitivity run).")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    print(f"\nWrote {len(df)} rows x {len(df.columns)} cols -> {args.out}")

    args.out_sources.parent.mkdir(parents=True, exist_ok=True)
    src.to_csv(args.out_sources, index=False)
    print(f"Wrote {len(src)} rows x {len(src.columns)} cols -> {args.out_sources}")


if __name__ == "__main__":
    main()
