"""
postprocess.py

Deterministic cleanup of a generated paired_items.jsonl. No API calls.

Two problems found by sanity-checking the first GLM-5.3 run:

  1. LEAD-IN TEXT INSIDE THE VIGNETTE (14% of kept pairs). The generator appended
     the question sentences to the end of the vignette prose, so a reader would
     meet them twice -- once in the stem, once as the actual lead_in. Cosmetic,
     but it would look broken in the survey.

  2. PAEDIATRIC CASES THAT SURVIVED THE PRESCREEN. "10-year-7-month-old boy" and
     "3.5-month-old girl" were missed by the old age pattern, which could not
     read compound ages and had no child nouns. The prescreen is fixed, but
     items already generated still carry them, and the adult GI reader panel
     cannot be asked about a 3-month-old.

Paediatric pairs are marked pair_kept = false rather than deleted, so the row
survives for audit and the decision can be reversed.

    python -m item_generation.pubmed_cases.postprocess --input Data/pubmed_cases/gastroenterology/generated/paired_items.jsonl --dry-run
    python -m item_generation.pubmed_cases.postprocess --input Data/pubmed_cases/gastroenterology/generated/paired_items.jsonl
"""

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from item_generation.pubmed_cases.prescreen import patient_ages_in_years, RE_PAED_WORD

# The two lead-ins the generator is told to use, plus common rewordings.
RE_LEADIN = re.compile(
    r"\s*(?:/|\||-|–)?\s*Which\s+is\s+the\s+most\s+"
    r"(?:likely\s+diagnosis|appropriate\s+next\s+investigation)\s*\?",
    re.I)


def strip_leadins(vignette, items):
    """Remove question sentences that leaked into the stem prose.

    Returns (cleaned, removed) where removed says whether an actual lead-in was
    taken out -- whitespace tidying alone does not count, or the reported figure
    would just be the number of vignettes with double spaces in them.
    """
    text = vignette or ""
    removed = bool(RE_LEADIN.search(text))
    cleaned = RE_LEADIN.sub(" ", text)
    for it in items:
        lead = (it or {}).get("lead_in")
        if lead and lead in cleaned:
            removed = True
            cleaned = cleaned.replace(lead, " ")
    # Only tidy a separator LEFT BEHIND where a lead-in was removed. An earlier
    # version stripped every "/" in the vignette, which turned U/L into "U L" and
    # mg/dL into "mg dL" across the whole file.
    cleaned = re.sub(r"\s+[/|]\s*$", "", cleaned)
    cleaned = re.sub(r"(?<=[.?!])\s*[/|]\s+", " ", cleaned)
    cleaned = re.sub(r"\s{2,}", " ", cleaned).strip()
    return cleaned, removed


PLACEHOLDER = {".", "…", " "}

# Repairs "AST 555 U L" back to "U/L". Needed because an earlier version of
# strip_leadins removed every forward slash from every vignette. Numerators and
# denominators are listed explicitly so ordinary prose ("the L shaped ...") is
# untouched, and the substitution is idempotent.
_NUM = r"(?:U|IU|mIU|mg|µg|ug|ng|pg|g|mmol|µmol|umol|nmol|mEq|mOsm|kg|mL|L|cells|beats|breaths|drops)"
_DEN = r"(?:L|dL|mL|µL|uL|kg|g|m2|m²|min|h|hr|day|week|mm3|mm³)"
RE_UNIT_PAIR = re.compile(rf"\b({_NUM})\s+({_DEN})\b")


def repair_unit_slashes(text):
    if not text:
        return text, 0
    fixed, n = RE_UNIT_PAIR.subn(r"\1/\2", text)
    fixed = fixed.replace("kg/m2", "kg/m²")
    return fixed, n


def is_degenerate(row):
    """Structurally broken rows: the generator returned the schema template.

    GLM-5.3 occasionally echoes the output schema verbatim, leaving "..." in the
    vignette and every option. 15 such rows appeared in the first 300-case run,
    and 12 of them were passed by the adversarial verifier with verdict "keep" --
    that verifier is given the source case report, so it can reason about the
    case while looking at placeholder options and never notice. A deterministic
    check costs nothing and does not depend on a paid pass catching it.
    """
    v = (row.get("vignette") or "").strip()
    if len(v) < 200 or set(v) <= PLACEHOLDER:
        return True, f"vignette is {len(v)} chars"
    for name in ("diagnosis_item", "investigation_item"):
        it = row.get(name) or {}
        if not (it.get("lead_in") or "").strip():
            return True, f"{name} has no lead_in"
        options = it.get("options") or {}
        if len(options) < 5:
            return True, f"{name} has {len(options)} options"
        for letter, val in options.items():
            t = (val or "").strip()
            if len(t) < 3 or set(t) <= PLACEHOLDER:
                return True, f"{name} option {letter} is a placeholder"
    return False, ""


def has_length_tell(item, ratio=1.3):
    """True if the correct option is >=`ratio`x longer than the average distractor.

    The generator's own `parallel_options` self-report does not catch this: on
    the current pool it says "true" for 179/292 investigation items and
    112/292 diagnosis items that fail this objective test anyway (mean gap
    +20.8 / +8.2 characters). Same principle as is_degenerate() above --
    a deterministic check catches what a paid, self-reported pass misses, and
    costs nothing. Advisory only (like MISSING_EXPECTED_LABS/ODD_WORKUP_SEQUENCE
    from reverify.py): flagging is safe, but dropping outright would remove
    39-61% of the already-kept pool, which is a sample-selection call for a
    human to make, not something to auto-reject on the way in.
    """
    opts = item.get("options") or {}
    key = item.get("correct_choice")
    text = (opts.get(key) or "").strip()
    if not text:
        return False
    others = [len((v or "").strip()) for k, v in opts.items() if k != key and (v or "").strip()]
    if not others:
        return False
    avg_other = sum(others) / len(others)
    return avg_other > 0 and len(text) >= avg_other * ratio


def is_paediatric(text):
    ages = patient_ages_in_years(text)
    if ages:
        return max(ages) < 18, [round(a, 2) for a in sorted(set(ages))]
    return bool(RE_PAED_WORD.search(text or "")), []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", help="default: overwrite --input")
    ap.add_argument("--corpus",
                    help="prescreened corpus jsonl; items whose source case is "
                         "no longer in it are dropped, so tightening the "
                         "prescreen propagates to items already generated")
    ap.add_argument("--keep-paediatric", action="store_true",
                    help="clean vignettes but do not drop paediatric pairs")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    rows = [json.loads(l) for l in open(args.input, encoding="utf-8")]
    corpus_ids = None
    if args.corpus:
        corpus_ids = {json.loads(l).get("pmcid")
                      for l in open(args.corpus, encoding="utf-8")}
    n_stripped = 0
    n_units_fixed = 0
    paed = []
    degenerate = []
    orphaned = []
    length_tell = []

    for r in rows:
        # Never attempted -- generate_paired_items.py skipped it for being over
        # body_char_limit before calling the model at all. Nothing to clean up,
        # and is_degenerate() would otherwise relabel it DEGENERATE (empty
        # vignette), conflating "never attempted" with "the model failed" in
        # the audit trail.
        # Same for the other deliberate no-item drops: the model declined the
        # diagnosis question, or hit the enforced token cap. Relabelling them
        # DEGENERATE is not just wrong in the audit trail -- load_done_pmcids()
        # retries DEGENERATE rows, so every resume would pay to regenerate them.
        if {"TOO_LONG", "NO_DIAGNOSIS_ITEM", "GEN_TOKEN_LIMIT"} & set(r.get("flags") or []):
            continue
        items = [r.get("diagnosis_item"), r.get("investigation_item")]
        cleaned, removed = strip_leadins(r.get("vignette"), items)
        if removed:
            n_stripped += 1
        r["vignette"] = cleaned

        if corpus_ids is not None and r.get("source_pmcid") not in corpus_ids:
            orphaned.append(r)
            r["flags"] = [f for f in r.get("flags", []) if f != "SOURCE_EXCLUDED"] + ["SOURCE_EXCLUDED"]
            r["pair_kept"] = False
            r["diagnosis_kept"] = False
            r["investigation_kept"] = False

        repaired, n_units = repair_unit_slashes(r.get("vignette"))
        if n_units:
            n_units_fixed += n_units
            r["vignette"] = repaired

        bad, why = is_degenerate(r)
        if bad:
            degenerate.append((r, why))
            r["flags"] = [f for f in r.get("flags", []) if f != "DEGENERATE"] + ["DEGENERATE"]
            r["pair_kept"] = False
            r["diagnosis_kept"] = False
            r["investigation_kept"] = False

        tell_dx = has_length_tell(r.get("diagnosis_item") or {})
        tell_ix = has_length_tell(r.get("investigation_item") or {})
        if tell_dx or tell_ix:
            length_tell.append((r, tell_dx, tell_ix))
            flags = [f for f in r.get("flags", []) if f != "LENGTH_TELL"]
            flags.append("LENGTH_TELL")
            r["flags"] = flags

        ped, ages = is_paediatric(r.get("vignette"))
        if ped:
            paed.append(r)
            flags = [f for f in r.get("flags", []) if f != "PAEDIATRIC"]
            flags.append("PAEDIATRIC")
            r["flags"] = flags
            if ages:
                r["patient_ages_years"] = ages
            if not args.keep_paediatric:
                r["pair_kept"] = False
                r["diagnosis_kept"] = False
                r["investigation_kept"] = False

    kept = sum(r["pair_kept"] for r in rows)
    print(f"{len(rows)} rows")
    print(f"  vignettes with lead-in text stripped : {n_stripped}")
    print(f"  unit slashes repaired (U/L, mg/dL)   : {n_units_fixed}")
    if corpus_ids is not None:
        print(f"  source no longer in the corpus       : {len(orphaned)}")
        for r in orphaned[:8]:
            print(f"     {r['source_pmcid']:<14} {(r.get('source_title') or '')[:58]}")
    print(f"  structurally degenerate rows dropped : {len(degenerate)}")
    for r, why in degenerate[:6]:
        print(f"     {r['source_pmcid']:<14} {why}")
    n_kept_with_tell = sum(1 for r, _, _ in length_tell if r.get("pair_kept"))
    print(f"  length-tell flagged (advisory only)  : {len(length_tell)}"
          f" ({n_kept_with_tell} of them still pair_kept)")
    print(f"  paediatric pairs flagged             : {len(paed)}"
          f"{'' if args.keep_paediatric else ' (dropped)'}")
    for r in paed:
        print(f"     {r['source_pmcid']:<14} ages={r.get('patient_ages_years')} "
              f"| {(r.get('vignette') or '')[:58]}")
    print(f"  pair_kept after cleanup              : {kept}")

    if args.dry_run:
        print("\n(dry run, nothing written)")
        return
    out = Path(args.output or args.input)
    with out.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
