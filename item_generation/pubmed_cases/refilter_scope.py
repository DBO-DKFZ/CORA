"""
refilter_scope.py

Recompute pair_kept on an existing paired_items.jsonl against a different
in_scope_disciplines allowlist, without regenerating anything.

The verifier stores owning_discipline per item and all its other checks, so the
scope decision is the one part of the pipeline that can be retuned offline. Use
this when the allowlist is cutting too much or too little; use the generator only
when the prompts themselves change.

    # show what each allowlist would keep, change nothing
    python -m item_generation.pubmed_cases.refilter_scope --input Data/pubmed_cases/gastroenterology/generated/paired_items.jsonl --dry-run

    # apply the allowlist from a config
    python -m item_generation.pubmed_cases.refilter_scope \
        --input Data/pubmed_cases/gastroenterology/generated/paired_items.jsonl \
        --config configs/item_generation/pubmed_paired_items_gastroenterology.yaml
"""

import argparse
import collections
import json
from pathlib import Path

import yaml

ITEMS = ("diagnosis_item", "investigation_item")


def passes_non_scope_checks(row):
    """Everything the verifier judged except scope: it kept the item AND
    independently arrived at the keyed answer."""
    return all(
        row[n]["verifier_verdict"] == "keep"
        and row[n]["correct_choice"] == row[n]["verifier_predicted"]
        for n in ITEMS
    )


def discipline(row):
    return str(row["diagnosis_item"].get("owning_discipline") or "").strip().lower()


def refilter(rows, allowed):
    """Returns rows with pair_kept and the OUT_OF_SCOPE flag recomputed.
    An unclassified diagnosis is kept, so physician review sees it rather than
    it being dropped silently."""
    for r in rows:
        d = discipline(r)
        in_scope = (not allowed) or (not d) or (d in allowed)
        ok = passes_non_scope_checks(r)
        r["diagnosis_kept"] = ok and in_scope
        r["investigation_kept"] = ok and in_scope
        r["pair_kept"] = ok and in_scope
        flags = [f for f in r.get("flags", []) if f != "OUT_OF_SCOPE"]
        if not in_scope:
            flags.append("OUT_OF_SCOPE")
        r["flags"] = flags
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--config", help="read in_scope_disciplines from this config")
    ap.add_argument("--disciplines", nargs="*", help="allowlist, overrides --config")
    ap.add_argument("--output", help="default: overwrite --input")
    ap.add_argument("--dry-run", action="store_true", help="report only, write nothing")
    args = ap.parse_args()

    rows = [json.loads(l) for l in open(args.input, encoding="utf-8")]
    base = [r for r in rows if passes_non_scope_checks(r)]
    print(f"{len(rows)} pairs | {len(base)} pass every non-scope check")

    counts = collections.Counter(discipline(r) or "(unclassified)" for r in base)
    print("\nowning_discipline among those:")
    for d, c in counts.most_common():
        print(f"  {d:28} {c}")

    if args.dry_run and not (args.disciplines or args.config):
        return

    if args.disciplines is not None:
        allowed = {d.strip().lower() for d in args.disciplines}
    else:
        cfg = yaml.safe_load(open(args.config, encoding="utf-8")) or {}
        allowed = {d.strip().lower() for d in cfg.get("in_scope_disciplines") or []}
    print(f"\nallowlist: {sorted(allowed) or '(empty - no scope filtering)'}")

    refilter(rows, allowed)
    kept = sum(r["pair_kept"] for r in rows)
    print(f"kept {kept}/{len(rows)} ({100*kept/len(rows):.0f}%)")

    dropped = [r for r in base if not r["pair_kept"]]
    if dropped:
        print("\ndropped as out of scope:")
        for r in dropped:
            print(f"  {discipline(r):24} | {r['diagnosis_item']['correct_answer_text'][:58]}")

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
