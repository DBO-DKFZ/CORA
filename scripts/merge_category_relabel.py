"""
merge_category_relabel.py

After re-running categorize_questions.py under a revised taxonomy (the "v2"
run), take ONLY the topic labels from it and keep every other label from the
original run:

  from v2:  disease, disease_category, raw_llm_response
  from v1:  disease_prevalence, question_type, requires_visual_reasoning,
            question_structure

The non-topic labels decide which questions each reader-study arm and the
sampler can use (vignette filter, visual exclusion, allowed question types).
A re-run reshuffles a few percent of them by chance, which would change the
pool for no reason, so they are frozen at their v1 values.

Rows are limited to the v2 ids (the reader-study pool). This is the same merge
that produced results/gastroenterology/question_categories_v2_merged.csv; it
was done ad hoc for gastro and is scripted here for urology onwards.

Usage:
    python scripts/merge_category_relabel.py \\
        --v1 results/urology/question_categories.csv \\
        --v2 results/urology/question_categories_v2.csv \\
        --output results/urology/question_categories_v2_merged.csv
"""

import argparse

import pandas as pd

FROM_V2 = ["disease", "disease_category", "raw_llm_response"]

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--v1", required=True, help="original question_categories.csv")
parser.add_argument("--v2", required=True, help="re-run under the revised taxonomy")
parser.add_argument("--output", required=True)
args = parser.parse_args()

v1 = pd.read_csv(args.v1, dtype=str).drop_duplicates("question_id", keep="last").set_index("question_id")
v2 = pd.read_csv(args.v2, dtype=str).drop_duplicates("question_id", keep="last").set_index("question_id")

missing = v2.index.difference(v1.index)
if len(missing):
    raise SystemExit(f"{len(missing)} v2 ids have no v1 row, e.g. {list(missing[:5])}")

merged = v1.loc[v2.index].copy()
merged[FROM_V2] = v2[FROM_V2]
merged = merged[v2.columns]  # keep the v2 column order
merged.reset_index().to_csv(args.output, index=False)

changed = (v1.loc[v2.index, "disease_category"] != merged["disease_category"]).sum()
print(f"Wrote {len(merged)} rows -> {args.output}  ({changed} changed category)")
print(merged["disease_category"].value_counts().to_string())
