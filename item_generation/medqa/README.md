# MedQA-derived paired items

This pipeline starts from an existing MedQA diagnosis question. It preserves
the source diagnosis item, removes sentences that reveal the confirming test,
and generates only the paired next-investigation question. The diagnosis item
retains every original answer option regardless of option count; the generated
investigation item has one correct option and four distractors.

This is deliberately separate from `../pubmed_cases/`: a case report is raw
narrative that must be segmented and rewritten, whereas MedQA already supplies
a self-contained stem, options, answer key, and explanation.

Generate a pilot or review pool from the repository root:

```bash
python -m item_generation.medqa.generate_paired_items --n 50
```

Generate the complete eligible adult pool:

```bash
python -m item_generation.medqa.generate_paired_items --all \
  --output Data/medqa/gastroenterology/generated/paired_items_full.jsonl
```

Completed items, including deterministic rejections, are appended to the output
immediately and synced to disk. Transient preparation or verification failures
are not written. Rerun the same command after an interruption or failed call:
checkpointed question IDs are skipped, while failed or in-flight items are
retried. A run exits with status 1 and lists any IDs that still need retrying.
Before spending anything, inspect a run or checkpoint with `--dry-run`.

The generator refuses to resume into an output containing a different question
selection or pipeline fingerprint. The fingerprint covers the prompts, models,
providers, specialty scope, temperature, minimum vignette length, and pipeline
version, preventing old and new semantics from being mixed silently. Use a
different output path, or pass `--restart` to explicitly discard that output
and begin again.

Both generated questions are checked by a blind verifier that receives only the
reader-visible vignette, lead-in, and shuffled unkeyed options—not the source
answer, explanation, or intended key. After each invocation, the output is
atomically rewritten and same-diagnosis pairs are marked as duplicates. The
lowest numeric source question ID wins deterministically, including after a
resumed run.

Build a local physician-review sheet:

```bash
python -m item_generation.medqa.review.build_sample \
  --input Data/medqa/gastroenterology/generated/paired_items_review.jsonl \
  --ids 202443 200456 199532 56373 200928 \
  --output Data/medqa/gastroenterology/review/sample.html
```

The generator currently reads the source MedQA JSON from the existing external
dataset location and question classifications from `results/`. Generated and
review artifacts are stored under `Data/medqa/<specialty>/`.
