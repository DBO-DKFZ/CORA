"""
Combine the derma reader-study submissions from non-dermatologist readers
(results/dermatology/reader_study_non_dermatologists/) into their own
long-format CSVs, kept apart from the main responses.csv / source_ratings.csv.

Readers: p47 (rheumatologist, English form, group_16) and the two GPs p51 / p54
(German forms, group_17_de / group_18_de).

The German exports have the same column layout as the English ones; only the
header and answer wording differ. Each file is translated to the English
wording here and then parsed with combine_results.parse_csv, so every output
column means the same as in the main results. Cases are scored against the
English answer keys (reader_studies/dermatology/materials/en): for groups 17
and 18 the German keys hold the same question IDs, correct letters, LLM answers
and source counts (checked below), and the English keys give answer texts that
match the main results.

Nobody is excluded by role here (the main script drops the rheumatologist).

Usage:
  python scripts/reader_study/combine_non_dermatologists.py
"""

import json
import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import combine_results as cr  # noqa: E402

RESULTS_DIR = Path("results/dermatology/reader_study_non_dermatologists")
TRUTH_EN = Path("reader_studies/dermatology/materials/en")
TRUTH_DE = Path("reader_studies/dermatology/materials/de")
METADATA = Path("results/dermatology/question_categories_cleaned.csv")
OUT = RESULTS_DIR / "responses_non_dermatologists.csv"
OUT_SOURCES = RESULTS_DIR / "source_ratings_non_dermatologists.csv"

# German header -> English header (the parts the parser reads).
HEADER_DE = {
    "Was beschreibt Ihre aktuelle Rolle am besten?": "What best describes your current role?",
    "Wählen Sie Ihre Antwort aus.": "Select your answer.",
}
HEADER_DE_PATTERNS = [
    (r"^Wie viele Jahre haben Sie .*als Dermatologe",
     "How many years have you worked as a dermatologist after completing residency?"),
    (r"^Wie viele Jahre Berufserfahrung .*hausärztlichen",
     "How many years have you worked as a General Practitioner after completing residency?"),
]
# German cell values -> English wording of the same option.
VALUE_DE = {
    "Unterstützt": "Supports",
    "Unterstützt nicht": "Does not support",
    "Hausarzt/Hausärztin": "General practitioner",
}
YEARS_DE = re.compile(r"^(.*?)\s*Jahre?$")  # "10+ Jahre" -> "10+ years", "< 1 Jahr" -> "< 1 year"


def translate_header(h: str) -> str:
    if h in HEADER_DE:
        return HEADER_DE[h]
    for pattern, english in HEADER_DE_PATTERNS:
        if re.search(pattern, h):
            return english
    return h


def translate_value(v: str, header: str) -> str:
    v_stripped = v.strip()
    if v_stripped in VALUE_DE:
        return VALUE_DE[v_stripped]
    if header.startswith("How many years") and (m := YEARS_DE.match(v_stripped)):
        return f"{m.group(1)} {'year' if v_stripped.endswith('Jahr') else 'years'}"
    return v


_read_export = cr.read_export


def read_export_translated(csv_path: Path):
    header, rows = _read_export(csv_path)
    # The API downloads end with a ProgressBar column the UI exports lack; drop it.
    if header and header[-1] == "ProgressBar":
        header, rows = header[:-1], [row[:-1] for row in rows]
    if not csv_path.stem.endswith("_de"):
        return header, rows
    header = [translate_header(h) for h in header]
    rows = [[translate_value(v, h) for v, h in zip(row, header)] for row in rows]
    return header, rows


def check_de_keys_match(group: str):
    de = json.loads((TRUTH_DE / group / f"{group}.json").read_text(encoding="utf-8"))
    en = json.loads((TRUTH_EN / group / f"{group}.json").read_text(encoding="utf-8"))
    key = lambda c: (c["question_id"], c["correct_choice"], c["llm_chosen_answer"], len(c["used_sources"]))
    if [key(c) for c in de] != [key(c) for c in en]:
        raise ValueError(f"{group}: German and English answer keys differ")


def main():
    cr.read_export = read_export_translated  # parse_csv reads through this
    groups = cr.load_truth(TRUTH_EN)

    records, source_records = [], []
    for csv_path in sorted(RESULTS_DIR.glob("dermatology_mcq_group_*.csv")):
        group = cr.detect_group(csv_path, *cr.read_export(csv_path), groups, "mcq")
        language = "de" if csv_path.stem.endswith("_de") else "en"
        if language == "de":
            check_de_keys_match(group)
        recs, srcs = cr.parse_csv(csv_path, group, groups[group])
        for r in recs:
            r["form_language"] = language
        print(f"  Parsed {csv_path.name}: {group} ({language}), "
              f"{len({r['pid'] for r in recs})} participant(s), "
              f"{len(recs)} responses, {len(srcs)} source ratings")
        records += recs
        source_records += srcs

    meta = pd.read_csv(METADATA)[["question_id"] + cr.METADATA_COLUMNS]
    meta["question_id"] = meta["question_id"].astype(str)
    df = cr.enrich(pd.DataFrame(records), meta)
    src = pd.DataFrame(source_records)

    df.to_csv(OUT, index=False)
    src.to_csv(OUT_SOURCES, index=False)
    print(f"\n  Wrote {OUT} ({len(df)} rows) and {OUT_SOURCES} ({len(src)} rows)")
    summary = df.groupby(["pid", "role", "years_experience", "group"]).agg(
        n=("question_id", "size"),
        initial_acc=("initial_correct", "mean"),
        final_acc=("final_correct", "mean"),
        llm_acc=("llm_is_correct", "mean"),
        changed=("changed_answer", "sum"),
    )
    print(summary.round(3).to_string())


if __name__ == "__main__":
    main()
