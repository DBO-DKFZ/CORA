"""
Combine the per-group reader-study result CSVs into a single long-format CSV,
enriched with per-question metadata from results/dermatology/question_categories_cleaned.csv.

Each results CSV (one per group, exported from Jotform) is matched to its
ground-truth group_XX.json (the file 07_create_jotform_survey.py built the form
from). The JSON gives, per case, the question_id, correct choice, the LLM's
chosen answer, the prevalence, and how many sources were cited -- the source
count is what lets us slice the repeated CSV columns back into cases.

Per case an MCQ form (and therefore each CSV row) records, in order:
  1. "Select your answer."                      -> initial answer (pre-LLM)
  2. one "...supports the LLM's answer?" column  -> per cited source
     ... (as many as the case has sources)
  3. "Having seen the LLM's answer ..."          -> final answer (post-LLM)

A ranking form (form.type: ranking, 07_create_jotform_survey_ranking.py) records:
  1. "Before seeing the AI's answer, rank ..."  -> initial ranking ("1. X\n2. Y\n...")
  2. "Ranking status"
  3. one "...supports the LLM's answer?" column  -> per cited source
  4. "Having seen the AI's answer ..., rank ..." -> final ranking
  5. "Ranking status"
  6. "Which test would you order ...?"          -> investigation answer (Q2)
The rank-1 option is the answer: initial_answer / final_answer and every column
derived from them use it, so responses.csv has the same columns as for MCQ, plus
the full rankings, the rank given to the correct and LLM answers, and Q2.

The group is read from the file name (group_NN). Jotform sometimes drops it from
the download name; the group is then found by matching the options shown in the
file against each group's cases.

Two long-format CSVs are written, both enriched with the metadata columns
(merged on question_id):
  --out          one row per participant x case          (responses.csv)
  --out-sources  one row per participant x cited document (source_ratings.csv),
                 holding that participant's support rating for the document

Usage:
  # dermatology (the defaults)
  python scripts/reader_study/combine_results.py

  # any arm built with 00_pipeline.py: paths come from the arm config
  #   results-dir  results/<specialty>/reader_study/<arm>   (drop the Jotform CSVs here)
  #   truth-dir    <workdir>/4_final
  #   metadata     results/<specialty>/question_categories_cleaned.csv
  #   out files    <specialty>_<arm>_responses.csv / <specialty>_<arm>_source_ratings.csv
  #                inside results-dir (e.g. gastroenterology_mcq_responses.csv)
  python scripts/reader_study/combine_results.py \
      --arm-config configs/reader_study/arms/gastroenterology_mcq.yaml

  # every path can still be given by hand (and overrides the arm config)
  python scripts/reader_study/combine_results.py \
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
import yaml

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

# Jotform exports some participant questions (Submission Date, PID, role, years,
# board cert, consent, ...) before the per-case blocks. How many differs between
# studies, so the first case column is found from the header: the first
# column asking for the initial answer.
FIRST_CASE_HEADER = {
    "mcq": "Select your answer.",
    "ranking": "Before seeing the AI's answer, rank these from most to least likely (1 = most likely).",
}
ROLE_COL = 2

# "How many years have you worked as a <profession> ..." columns -> output column.
# derma asks for dermatologist and GP years; gastro asks for gastroenterologist years.
YEARS_COLUMNS = {
    "dermatologist": "derm_years",
    "general practitioner": "gp_years",
    "gastroenterologist": "gastro_years",
    "urologist": "uro_years",
    "ophthalmologist": "ophtho_years",
}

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


def load_truth(truth_dir: Path) -> dict[str, list[dict]]:
    """{'group_01': cases, ...} from <truth-dir>/group_NN/group_NN.json."""
    groups = {p.parent.name: json.loads(p.read_text(encoding="utf-8"))
              for p in sorted(truth_dir.glob("group_*/group_*.json"))}
    if not groups:
        raise FileNotFoundError(f"No group_NN/group_NN.json files in {truth_dir}")
    return groups


def read_export(csv_path: Path) -> tuple[list[str], list[list[str]]]:
    with open(csv_path, encoding="utf-8-sig") as f:
        rows = list(csv.reader(f))
    header = [h.lstrip("\ufeff").strip('"') for h in rows[0]]
    return header, rows[1:]


def shown_options(cell: str) -> set[str]:
    """Option texts in an answer cell: 'B. X' (MCQ) or '1. X\n2. Y' (ranking)."""
    return {line.split(". ", 1)[1].strip() for line in cell.split("\n") if ". " in line}


def detect_group(csv_path: Path, header: list[str], data_rows: list[list[str]],
                 groups: dict[str, list[dict]], form_type: str) -> str:
    """group_NN from the file name, or else the one group whose cases contain
    every option shown in the file's initial-answer columns, case by case."""
    m = re.search(r"group_(\d{2})", csv_path.name)
    if m:
        return f"group_{m.group(1)}"
    cols = [i for i, h in enumerate(header) if h == FIRST_CASE_HEADER[form_type]]
    matches = []
    for group, cases in groups.items():
        if len(cases) != len(cols):
            continue
        if all(shown_options(row[i]) <= {v.strip() for v in case["answer_options"].values()}
               for row in data_rows for i, case in zip(cols, cases) if row[i].strip()):
            matches.append(group)
    if len(matches) != 1:
        raise ValueError(f"{csv_path.name}: no group_NN in the name and the answers match "
                         f"{len(matches)} groups ({matches}); rename the file to include group_NN.")
    print(f"  {csv_path.name}: no group_NN in the name; answers match {matches[0]}")
    return matches[0]


def years_columns(header: list[str], lead_cols: int) -> dict[str, int]:
    """Map each 'How many years ... as a <profession>' lead column to its output name."""
    out = {}
    for i, h in enumerate(header[:lead_cols]):
        m = re.search(r"years have you worked as an? (.+?) after", h, re.IGNORECASE)
        if not m:
            continue
        profession = m.group(1).lower()
        if profession not in YEARS_COLUMNS:
            raise ValueError(f"Unknown years column {h!r}: add '{profession}' to YEARS_COLUMNS")
        out[YEARS_COLUMNS[profession]] = i
    return out


def participant(row: list[str], years_cols: dict[str, int]) -> dict:
    years = {name: row[i].strip() for name, i in years_cols.items()}
    return {
        "pid": row[1].strip(),
        "role": row[ROLE_COL].strip(),
        **years,
        "years_experience": next((v for v in years.values() if v), ""),
    }


def lead_layout(csv_path: Path, header: list[str], form_type: str) -> tuple[int, dict[str, int]]:
    first = FIRST_CASE_HEADER[form_type]
    if first not in header:
        raise ValueError(f"{csv_path.name}: no {first!r} column. Is this a {form_type} form export?")
    lead_cols = header.index(first)
    return lead_cols, years_columns(header, lead_cols)


def source_rows(pid, group_num, case, supports, llm, correct) -> list[dict]:
    """One row per cited document this participant rated (or left blank)."""
    out = []
    for i, src in enumerate(case["used_sources"]):
        rating = supports[i].strip() if i < len(supports) else ""
        supports_llm = None if not rating else rating.lower().startswith("supports")
        out.append({
            "pid": pid,  # role / experience live in responses.csv, keyed on pid
            "group": group_num,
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
    return out


def answer_columns(init_l, final_l, correct, llm, supports) -> dict:
    """Columns shared by MCQ and ranking, from the initial and final answer letters."""
    support_flags = [s.strip().lower().startswith("supports") for s in supports if s.strip()]
    return {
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
    }


def parse_csv(csv_path: Path, group: str, cases: list[dict]) -> tuple[list[dict], list[dict]]:
    """Parse one MCQ group CSV into two long-format record lists:
      - case records:   one row per participant x case
      - source records: one row per participant x cited document (its support rating)
    Both are driven by the per-case source counts from the ground truth.
    """
    header, data_rows = read_export(csv_path)
    lead_cols, years_cols = lead_layout(csv_path, header, "mcq")
    group_num = int(group[-2:])

    # Build the column layout from the ground truth and verify it lines up.
    expected = lead_cols + sum(1 + len(c["used_sources"]) + 1 for c in cases) + 1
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
        who = participant(row, years_cols)
        col = lead_cols
        for case in cases:
            n_src = len(case["used_sources"])
            initial = row[col]
            supports = row[col + 1 : col + 1 + n_src]
            final = row[col + 1 + n_src]
            col += 1 + n_src + 1

            correct = case["correct_choice"]
            llm = case["llm_chosen_answer"]
            options = case.get("answer_options", {})
            source_records += source_rows(who["pid"], group_num, case, supports, llm, correct)
            records.append({
                **who,
                "group": group_num,
                "case_index": case["case_index"],
                "question_id": str(case["question_id"]),
                "n_sources": n_src,
                "correct_choice": correct,
                "correct_answer_text": options.get(correct),
                "llm_answer": llm,
                "llm_answer_text": options.get(llm),
                "llm_is_correct": bool(case["llm_is_correct"]),
                **answer_columns(letter(initial), letter(final), correct, llm, supports),
            })
    return records, source_records


def ranking_letters(cell: str, options: dict[str, str], where: str) -> list[str] | None:
    """'1. X\n2. Y\n...' -> option letters in rank order, or None for a blank cell."""
    if not cell.strip():
        return None
    by_text = {v.strip(): k for k, v in options.items()}
    ranked = []
    for line in cell.strip().split("\n"):
        m = re.match(r"\s*(\d+)\.\s*(.+)", line)
        if not m or m.group(2).strip() not in by_text:
            raise ValueError(f"{where}: can't match ranking line {line!r} to an option")
        if int(m.group(1)) != len(ranked) + 1:
            raise ValueError(f"{where}: ranks out of order in {cell!r}")
        ranked.append(by_text[m.group(2).strip()])
    return ranked


def rank_of(ranking: list[str] | None, choice: str) -> int | None:
    return None if ranking is None or choice not in ranking else ranking.index(choice) + 1


def rr_columns(init_correct: int | None, final_correct: int | None,
               init_llm: int | None, llm_is_correct: bool) -> dict:
    """Per-item inputs for RAIR_RR / RSR_RR.

    CORA gives one answer, not a ranking. All it says is "my pick ranks above
    every other option", so its rank of the correct diagnosis is only compared
    with the physician's through that pick:
      - CORA right: it ranks the correct diagnosis first, i.e. higher than the
        physician did unaided whenever their unaided rank was below 1.
      - CORA wrong: it ranks its pick above the correct diagnosis, i.e. lower
        than the physician did unaided whenever they ranked the correct
        diagnosis above CORA's pick. If they already had CORA's pick higher,
        CORA adds no pull downward and the item is in neither set.
    RAIR_RR = mean(correct_moved_up) over rr_cora_higher items;
    RSR_RR  = mean(~correct_moved_down) over rr_cora_lower items."""
    if init_correct is None or final_correct is None:
        return {"rr_cora_higher": None, "rr_cora_lower": None,
                "correct_moved_up": None, "correct_moved_down": None}
    return {
        "rr_cora_higher": llm_is_correct and init_correct > 1,
        "rr_cora_lower": (not llm_is_correct) and init_llm is not None and init_correct < init_llm,
        "correct_moved_up": final_correct < init_correct,
        "correct_moved_down": final_correct > init_correct,
    }


def parse_ranking_csv(csv_path: Path, group: str, cases: list[dict]) -> tuple[list[dict], list[dict]]:
    """Parse one ranking group CSV; same outputs as parse_csv, with rank 1 as the answer."""
    header, data_rows = read_export(csv_path)
    lead_cols, years_cols = lead_layout(csv_path, header, "ranking")
    group_num = int(group[-2:])

    # initial ranking, status, sources, final ranking, status, Q2 -- plus one trailing comment column
    expected = lead_cols + sum(len(c["used_sources"]) + 5 for c in cases) + 1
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
        who = participant(row, years_cols)
        col = lead_cols
        for case in cases:
            n_src = len(case["used_sources"])
            initial, initial_status = row[col], row[col + 1]
            supports = row[col + 2 : col + 2 + n_src]
            final, final_status = row[col + 2 + n_src], row[col + 3 + n_src]
            q2 = row[col + 4 + n_src]
            col += n_src + 5

            correct = case["correct_choice"]
            llm = case["llm_chosen_answer"]
            options = case["answer_options"]
            where = f"{csv_path.name} {who['pid']} case {case['case_index']}"
            init_rank = ranking_letters(initial, options, where)
            final_rank = ranking_letters(final, options, where)
            inv = case.get("investigation") or {}
            q2_l = letter(q2)
            if q2_l and inv and inv["options"].get(q2_l, "").strip() != q2.split(". ", 1)[1].strip():
                raise ValueError(f"{where}: Q2 answer {q2!r} doesn't match option {q2_l} in the JSON")

            source_records += source_rows(who["pid"], group_num, case, supports, llm, correct)
            records.append({
                **who,
                "group": group_num,
                "case_index": case["case_index"],
                "question_id": str(case["question_id"]),
                "n_sources": n_src,
                "correct_choice": correct,
                "correct_answer_text": options.get(correct),
                "llm_answer": llm,
                "llm_answer_text": options.get(llm),
                "llm_is_correct": bool(case["llm_is_correct"]),
                **answer_columns(init_rank[0] if init_rank else None,
                                 final_rank[0] if final_rank else None, correct, llm, supports),
                "n_options": len(options),
                "initial_ranking": "".join(init_rank) if init_rank else None,   # e.g. "EDBCA"
                "final_ranking": "".join(final_rank) if final_rank else None,
                "changed_ranking": None if not (init_rank and final_rank) else init_rank != final_rank,
                "initial_rank_correct": rank_of(init_rank, correct),
                "final_rank_correct": rank_of(final_rank, correct),
                "initial_rank_llm": rank_of(init_rank, llm),
                "final_rank_llm": rank_of(final_rank, llm),
                **rr_columns(rank_of(init_rank, correct), rank_of(final_rank, correct),
                             rank_of(init_rank, llm), correct == llm),
                "fully_ranked": initial_status.strip().startswith("✓") and final_status.strip().startswith("✓"),
                "q2_answer": q2_l,
                "q2_answer_text": inv.get("options", {}).get(q2_l) if q2_l else None,
                "q2_correct_choice": inv.get("correct_choice"),
                "q2_correct": None if not (q2_l and inv) else q2_l == inv["correct_choice"],
            })
    return records, source_records


PARSERS = {"mcq": parse_csv, "ranking": parse_ranking_csv}


def enrich(df: pd.DataFrame, meta: pd.DataFrame | None = None) -> pd.DataFrame:
    """Merge the question metadata (keyed on question_id), when given."""
    if meta is None:
        return df

    before = len(df)
    df = df.merge(meta, on="question_id", how="left")
    assert len(df) == before, "Merge changed row count -- duplicate question_id in metadata?"

    unmatched = sorted(df.loc[df[METADATA_COLUMNS[0]].isna(), "question_id"].unique())
    if unmatched:
        print(f"  WARNING: {len(unmatched)} question_id(s) had no metadata match: {unmatched}")
    return df


DERMA_DEFAULTS = {
    "results_dir": Path("results/dermatology/reader_study"),
    "truth_dir": Path("reader_studies/dermatology/materials/en"),
    "metadata": Path("results/dermatology/question_categories_cleaned.csv"),
    "out": Path("results/dermatology/reader_study/responses.csv"),
    "out_sources": Path("results/dermatology/reader_study/source_ratings.csv"),
    "form_type": "mcq",
}


def arm_defaults(arm_config: Path) -> dict[str, Path]:
    """Default paths for an arm built with 00_pipeline.py, from its arm config."""
    cfg = yaml.safe_load(arm_config.read_text(encoding="utf-8"))
    results_dir = Path("results") / cfg["specialty"] / "reader_study" / cfg["arm"]
    return {
        "results_dir": results_dir,
        "truth_dir": Path(cfg["workdir"]) / "4_final",
        "metadata": Path("results") / cfg["specialty"] / "question_categories_cleaned.csv",
        "out": results_dir / f"{cfg['specialty']}_{cfg['arm']}_responses.csv",
        "out_sources": results_dir / f"{cfg['specialty']}_{cfg['arm']}_source_ratings.csv",
        "form_type": cfg["form"]["type"],
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm-config", type=Path,
                    help="arm config (configs/reader_study/arms/*.yaml); sets the default paths below")
    ap.add_argument("--results-dir", type=Path)
    ap.add_argument("--truth-dir", type=Path)
    ap.add_argument("--metadata", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--out-sources", type=Path)
    ap.add_argument("--form-type", choices=sorted(PARSERS))
    ap.add_argument("--include-excluded-roles", action="store_true",
                    help="keep physicians outside the target population "
                         f"({', '.join(EXCLUDED_ROLES)}) in both output CSVs "
                         "-- full-sample sensitivity run")
    args = ap.parse_args()
    defaults = arm_defaults(args.arm_config) if args.arm_config else DERMA_DEFAULTS
    for name, value in defaults.items():
        if getattr(args, name) is None:
            setattr(args, name, value)

    # Jotform exports only: the combined outputs and analysis tables live in the same folder.
    csv_files = [p for p in sorted(args.results_dir.glob("*.csv"))
                 if read_export(p)[0][:1] == ["Submission Date"]]
    if not csv_files:
        raise FileNotFoundError(f"No Jotform export CSVs found in {args.results_dir}")

    groups = load_truth(args.truth_dir)
    parse = PARSERS[args.form_type]
    all_records, all_source_records = [], []
    for csv_path in csv_files:
        header, data_rows = read_export(csv_path)
        group = detect_group(csv_path, header, data_rows, groups, args.form_type)
        if group not in groups:
            raise FileNotFoundError(f"Ground-truth file not found: {args.truth_dir / group / f'{group}.json'}")
        records, source_records = parse(csv_path, group, groups[group])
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
