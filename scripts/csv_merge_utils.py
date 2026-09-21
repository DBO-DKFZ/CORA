"""
csv_merge_utils.py

Shared helper for merging new columns into a domain's shared
question_categories_cleaned.csv, keyed by question_id, without disturbing
columns already written there by other passes (quality, difficulty,
disease categorization, ...).
"""

import csv
from pathlib import Path


def merge_into_categories(categories_csv: Path, updates: dict, new_columns: list, verbose: bool = False) -> list:
    """Merge `updates` (question_id -> {col: value}) into categories_csv in-place.

    Existing columns and rows not present in `updates` are preserved untouched.
    If categories_csv doesn't exist yet, it's created fresh from just
    question_id + new_columns instead of erroring.

    Returns the full list of rows after merging, so callers can print their
    own summary stats without re-reading the file.
    """
    categories_csv = Path(categories_csv)
    if categories_csv.exists():
        with open(categories_csv, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            existing_fields = reader.fieldnames or []
            rows = list(reader)
    else:
        existing_fields = ["question_id"]
        rows = [{"question_id": qid} for qid in updates]
        if verbose:
            print(f"  {categories_csv} not found — creating it fresh from this pass's results.")

    added_fields = [f for f in new_columns if f not in existing_fields]
    all_fields = existing_fields + added_fields

    n_updated = 0
    for row in rows:
        qid = row["question_id"]
        if qid in updates:
            for col in new_columns:
                row[col] = updates[qid].get(col, row.get(col, ""))
            n_updated += 1
        else:
            for col in added_fields:
                row.setdefault(col, "")

    categories_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(categories_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=all_fields)
        writer.writeheader()
        writer.writerows(rows)

    if verbose:
        print(f"  Merged {n_updated}/{len(rows)} rows into {categories_csv}")

    return rows
