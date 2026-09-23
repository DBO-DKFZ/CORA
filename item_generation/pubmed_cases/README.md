# PubMed case-report item generation

Builds gastroenterology reader-study items from open-access PMC case reports.
Two item formats live here:

- **Diagnosis-only MedQA-style items** (`generate_diagnosis_items.py`) — the original
  format, shared with the dermatology arm.
- **Paired diagnosis + next-investigation items** (`generate_paired_items.py`
  and everything below it in this README) — built for the case-report block of
  the new reader studies (urology / gastroenterology / ophthalmology), which
  need realistic workup questions, not just diagnosis recall, to address the
  reviewer concern that a single forced-choice diagnosis poorly reflects real
  clinical reasoning.

This README covers the **paired-item pipeline**. It is written so the same
scripts can be pointed at a urology or ophthalmology corpus later — nothing
here is gastro-specific except the config file's content.

## Item format

Each item is one shared clinical vignette with two single-best-answer
questions:

1. **Diagnosis** — "Which is the most likely diagnosis?", keyed to the
   condition the case report confirms.
2. **Next investigation** — "Which is the most appropriate next
   investigation?", keyed to the test that confirmed it.

The vignette is built from the case's presentation and routine initial workup
**only** — it never states that the confirming investigation was performed or
what it found. This is deliberate: telling the reader the diagnosis and asking
for treatment turns the item into recall (gastro's MedQA pool is already
saturated at 90.9% unaided, above the ~82.5% break-even where retrieval starts
to help), and it removes the diagnostic uncertainty the reader study is built
to measure — whether exposure to an incorrect AI answer moves a physician off
a correct workup.

A case is kept only if **both** questions survive every check, because the
reader study presents them together as one item.

## Pipeline

Four stages, run in order by `run_pipeline.sh`. Every path is read from the
YAML config, so the same script serves every specialty arm.

```
prescreen.py   ->  adult single-patient corpus        [free]
generate_paired_items.py    ->  generate + source-aware verify      [$]
postprocess.py        ->  structural / lead-in / paediatric   [free]
reverify.py      ->  blind pass: answerable? circular?   [$]
```

| # | Script | What it does |
|---|---|---|
| 1 | `prescreen.py` | Joins the raw PMC fetch to its date-audit sidecar in memory (keeps `verdict == "clean"`, i.e. first public on/after the cutoff) and filters that down to genuine single-patient adult case reports. Hard-excludes: multi-patient series, systematic reviews/meta-analyses, autopsy/forensic reports, "hitherto undescribed entity" claims, non-research article types. Soft-excludes (needs positive single-case evidence to survive): case-series mentions, multi-patient phrases, cohort-style abstract headings. `--exclude-paediatric` also drops under-18 patients. No API calls. |
| 2 | `generate_paired_items.py` | One model call per case: segment the report, write the shared vignette from the pre-diagnosis segment only, write both questions. A second model call (the "verifier") independently re-solves each question **with the source case report in context** and checks leakage, groundedness, image-dependence, `stops_before_result` (does the vignette leak the confirming test's result?), and `owning_discipline` (which specialty actually owns this diagnosis). Costs money. Resumable by source PMCID — but see **Known issue** below. |
| 3 | `postprocess.py` | Free, deterministic. Strips lead-in question text that leaked into vignette prose; repairs `U/L`-style unit slashes; drops rows where the generator returned the JSON schema template verbatim (`DEGENERATE`); drops paediatric cases the prescreen regex missed; with `--corpus`, drops any row whose source case has since fallen out of a re-run prescreen (so tightening the prescreen propagates to items already generated, instead of the two drifting apart). |
| 4 | `reverify.py` | The blind pass. Shows a reviewer **only the vignette and the two questions with their keys — no source case report** — and asks whether the diagnosis is genuinely reachable from the vignette. This is the check stage 2's verifier structurally cannot do, since it always has the source in hand and can "solve" an item even when the vignette itself is broken. Flags: `UNANSWERABLE`, `CIRCULAR` (the diagnosis needs the Q2 test to reach it), `STEM_NAMES_OPTION` (the vignette asserts one of the options as the leading differential), `CONTRADICTED`. Two more are advisory-only (flagged, not dropped): `MISSING_EXPECTED_LABS` and `ODD_WORKUP_SEQUENCE` — case reports document a narrative, not a complete workup, so these are common and not automatically disqualifying. Costs money. |

Stage 3 runs before stage 4 on purpose — it's free, and removes rows that would
otherwise be paid for in stage 4.

### Running it

```bash
item_generation/pubmed_cases/run_pipeline.sh --config configs/item_generation/pubmed_paired_items_gastroenterology.yaml
```

Useful flags: `--dry-run` (print every command, execute nothing),
`--skip-prescreen` / `--skip-generate` / `--skip-postprocess` /
`--skip-reverify`, `--keep-paediatric`. The script refuses to run if the output
file already holds items from a different `gen_model` than the config asks
for — generators must never be mixed within one output file.

Every stage is re-runnable: generation skips PMCIDs already recorded as done,
the blind pass skips rows that already carry a non-empty `blind_check`, and
postprocessing is idempotent. An interrupted run resumes by invoking the
script again with the same arguments.

**Known issue, not yet re-run:** stage 2's resume logic now correctly treats a
`DEGENERATE` row as un-done (see Known limitations), and `generation_temperature`
was raised from 0 to 0.4 to reduce the degenerate rate — but the retry of the
cases this affects has not been executed yet as of this writing.

### On-demand tools (not part of the automated run)

| Script | Use |
|---|---|
| `refilter_scope.py` | Retune `in_scope_disciplines` against already-generated items without regenerating. Asking the verifier for a plain in/out-of-scope boolean proved unstable across pilots (see config comments); classifying the *owning discipline* and filtering in code is steadier and instantly adjustable. |
| `export_review_sample.py` | Build a small physician-facing sample of kept items, answers held back to a key at the end. `--format markdown\|text\|html`. Use `html` for pasting into Google Docs with formatting intact — Docs renders neither Markdown nor plain-text layout on paste. |
| `export_manual_batch.py` | Sample raw (not-yet-processed) case reports for hand-pasting into a Claude web chat one at a time, as an alternative to the API pipeline — see **Manual review workflow** below. |

### Shared infrastructure

Provider clients, JSON parsing, and retry behavior live in `../common/llm.py` and
are shared by both source pipelines. The two PubMed generators additionally share
case-report formatting and loading helpers.

## Data files

Only files that are either expensive/irreproducible to rebuild (the raw fetch,
the dateaudit sidecar, anything an LLM generated) get persisted. A
`case_reports_2025_2026_clean.jsonl` used to sit here too, but it was nothing
but that raw fetch joined to the dateaudit sidecar and filtered to
`verdict == "clean"` — a free, instant, deterministic join with no information
of its own. `prescreen.py --raw ... --dateaudit ...` now does
that join in memory, so the file was removed rather than kept as a duplicate.
The excluded-case audit file below was also trimmed to drop its `body`/
`abstract` text (nothing reads it — it's pmcid + reasons only).

| File | What it is |
|---|---|
| `raw/case_reports_2025_2026.jsonl` | Raw PMC fetch (`"Case Reports"[pt]`, post-cutoff). An irreproducible snapshot — the live NCBI corpus keeps growing, so re-fetching later will not reproduce this file. |
| `raw/dateaudit_2025_2026.jsonl` | The date-audit sidecar (`pmcid` → `earliest_public_date`, resolved via rate-limited PubMed + Crossref calls, including preprints). Genuinely expensive to rebuild (minutes-to-tens-of-minutes), so it's the one intermediate worth persisting. Merged into generated items too, since the corpus's stored `year` field is not reliable for contamination control. |
| `intermediate/adult_singlecase_2025_2026.jsonl` | Output of stage 1 — the prescreened corpus that stage 2 actually samples from. |
| `intermediate/adult_singlecase_2025_2026_excluded.jsonl` | Everything stage 1 dropped, with `exclusion_reasons` and `exclusion_evidence`, for auditing the filter. |
| `generated/paired_items.jsonl` | Output of the paired-item pipeline. One row per case attempted; `pair_kept` says whether it survived every stage. |
| `generated/diagnosis_items.jsonl` | Output of the **older diagnosis-only** generator (`generate_diagnosis_items.py`) — a different format, do not confuse with `generated/paired_items.jsonl`. |
| `review/manual_batch.txt`, `review/manual_batch_tracking.md` | A sampled batch of raw case reports for manual (non-API) processing — see below. |
| `review/sample.md`, `review/sample.html` | A small sample of kept paired items sent out for physician sanity-check. |

## Current status (gastroenterology, as of this writing)

Ran on 300 of 997 raw fetched cases (`zai-org/GLM-5.3` via Together, both
generation and verification — **do not mix with items from a different
`gen_model`**):

```
rows: 263 | kept: 93
```

Drop reasons: `OUT_OF_SCOPE` 86, `SOURCE_EXCLUDED` 12 (autopsy/paediatric caught
by a tightened prescreen after generation), `UNANSWERABLE` 11, `CIRCULAR` 10,
`STEM_NAMES_OPTION` 2, `PAEDIATRIC` 4.

Of the 93 kept: disciplines gastroenterology 62 / hepatology 23 / GI surgery 8;
answer positions roughly even (A34 B35 C32 D40 E45); 15 carry the advisory
`MISSING_EXPECTED_LABS` flag and 3 carry `ODD_WORKUP_SEQUENCE`.

Target: **~45 distinct case items** (3 per reader × 3 raters per item across
~45 readers), of which ~15 need to be items CORA answers incorrectly. 93 kept
items is comfortable headroom on raw count, but the binding constraint is
*items that survive physician review AND that CORA gets wrong* — both
unknowns until physician review and a CORA run happen.

## Known limitations

- **Answer-length tell, not yet addressed.** The correct answer is the
  longest option in ~41% of investigation items and ~23% of diagnosis items —
  a reader (or a model) can score above chance without clinical reasoning.
  Deliberately deferred; revisit before finalizing the item set.
- **The blind-reverify pass is not perfectly repeatable.** Re-running it on
  the same items can shift the circular/unanswerable counts by a few, likely
  from model non-determinism near the judgement boundary. Don't read the count
  as exact, and don't re-run repeatedly hoping to converge.
- **Advisory flags (`MISSING_EXPECTED_LABS`, `ODD_WORKUP_SEQUENCE`) are
  unvalidated.** They were added in response to a reviewing physician's
  comments on a 5-case sample, but whether the flag rate tracks what a
  clinician actually objects to hasn't been checked on a larger batch.
- **A single 5-case physician review already found 3 distinct defect
  classes** none of the automated checks covered at the time (an autopsy
  report disguised as a living-patient encounter, a stem that named a
  distractor as the leading differential, missing expected labs). All three
  are now checked for, but this is evidence that a larger physician-reviewed
  batch is needed before trusting the pool, not that the pool is now clean.
- **The out-of-scope rate (~33%) is a property of the PMC fetch query**
  (`"Digestive System Diseases"[majr]`), not of the generation pipeline — a
  GI condition is often only the clinical context, not the actual diagnosis.
  Expect the same order of contamination in the urology and ophthalmology
  fetches.

## Manual review workflow (alternative to the API pipeline)

For spot-checking or hand-building a small trusted set, a case report can be
processed by pasting it into a Claude web chat with a hand-written prompt
instead of running it through `generate_paired_items.py`. This trades scale
for having a strong model attend fully to one case, with no JSON-mode
degeneracy to worry about — at the cost of being fully manual and having only
one pass of self-critique rather than a separate blind reverify.

1. `export_manual_batch.py` samples N raw case reports — by default, from the
   prescreened corpus **minus** whatever the automated pipeline has already
   attempted (`--exclude paired_items.jsonl`), so a manual batch adds fresh
   coverage rather than reprocessing. `--max-source-chars` can cap the pool to
   keep per-case reading load even (the corpus's longest case runs to
   ~57,000 characters). Reproducibility depends on the exact byte-content of
   its `--corpus` and `--exclude` inputs, not just `--seed` — see the
   "Reproducibility" section `export_manual_batch.py` appends to its tracking
   output.
2. For each case, paste the case text after a prompt instructing the model to:
   segment the report (presentation / confirming investigation / diagnosis),
   check the case is usable at all (single adult patient, not a series, not
   autopsy/forensic, not an undescribed-entity claim, diagnosis in scope for
   the specialty), write the vignette from the pre-diagnosis segment only,
   write both questions with the same circularity and stem-leakage
   constraints stage 2 enforces, and self-check for missing expected labs and
   workup-sequence plausibility — mirroring every automated check in this
   pipeline, run by the model itself instead of a separate blind pass.

## Extending to a new specialty

1. Fetch that specialty's case reports (see `pubmed_derma/fetch_pmc_oa_case_reports.py`
   for the pattern) and run the date audit.
2. Copy `configs/item_generation/pubmed_paired_items_gastroenterology.yaml`, changing
   `specialty`, the input/output paths, and `in_scope_disciplines` to that
   specialty's own owning disciplines.
3. Run `run_pipeline.sh` against the new config. All four scripts are
   specialty-agnostic; only the config content changes.
