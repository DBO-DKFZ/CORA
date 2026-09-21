"""
export_manual_batch.py

Sample N case reports for manual, one-at-a-time processing (e.g. pasted into
Claude web with a hand-written prompt), and write them as full text ready to
copy-paste, plus a small tracking sheet.

By default, samples from the prescreened corpus MINUS whatever the automated
pipeline has already attempted (paired_items.jsonl), so a manual batch adds
fresh coverage instead of reprocessing cases already run.

    python -m item_generation.pubmed_cases.exports.export_manual_batch \
        --corpus Data/pubmed_cases/gastroenterology/intermediate/adult_singlecase_2025_2026.jsonl \
        --exclude Data/pubmed_cases/gastroenterology/generated/paired_items.jsonl \
        --dateaudit Data/pubmed_cases/gastroenterology/raw/dateaudit_2025_2026.jsonl \
        --n 30 --output Data/pubmed_cases/gastroenterology/review/manual_batch.txt
"""

import argparse
import json
import random


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--exclude", action="append", default=[],
                    help="jsonl file(s) whose source_pmcid/pmcid values are "
                         "excluded from sampling; repeatable")
    ap.add_argument("--dateaudit", help="jsonl with pmcid + earliest_public_date")
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-source-chars", type=int, default=0,
                    help="0 (default) = no filter. Excludes cases whose body "
                         "exceeds this length from the SAMPLING POOL entirely "
                         "-- distinct from --body-char-limit, which truncates "
                         "an already-picked case instead of excluding it. Use "
                         "this to keep a manual-review batch to a readable "
                         "size without introducing mid-case cuts.")
    ap.add_argument("--body-char-limit", type=int, default=0,
                    help="0 (default) = no truncation. Unlike the API "
                         "pipeline, manual review has no per-call context "
                         "budget to protect, so full text is used by "
                         "default; pass a positive value to cap it anyway.")
    ap.add_argument("--output", required=True)
    ap.add_argument("--tracking-output",
                    help="default: <output> with _tracking.md suffix")
    args = ap.parse_args()

    corpus = [json.loads(l) for l in open(args.corpus, encoding="utf-8")]

    excluded_ids = set()
    for path in args.exclude:
        for line in open(path, encoding="utf-8"):
            try:
                row = json.loads(line)
            except Exception:
                continue
            pid = row.get("source_pmcid") or row.get("pmcid")
            if pid:
                excluded_ids.add(pid)

    dates = {}
    if args.dateaudit:
        for line in open(args.dateaudit, encoding="utf-8"):
            try:
                d = json.loads(line)
            except Exception:
                continue
            if d.get("pmcid"):
                dates[d["pmcid"]] = d.get("earliest_public_date")

    pool = [r for r in corpus if r.get("pmcid") not in excluded_ids]
    if args.max_source_chars:
        before = len(pool)
        pool = [r for r in pool if len(r.get("body") or "") <= args.max_source_chars]
        print(f"--max-source-chars {args.max_source_chars}: pool {before} -> {len(pool)}")
    if len(pool) < args.n:
        raise SystemExit(f"only {len(pool)} unexcluded cases available, "
                          f"need {args.n}")

    rng = random.Random(args.seed)
    picked = rng.sample(pool, args.n)
    picked.sort(key=lambda r: r.get("pmcid") or "")

    body_lines = [
        "MANUAL REVIEW BATCH",
        "=" * 72,
        "",
        f"{len(picked)} case reports, sampled from {len(pool)} eligible "
        f"({len(corpus)} in the prescreened corpus, {len(excluded_ids)} "
        "excluded as already attempted or out of the pool).",
        "",
        "Paste each case's full text, one at a time, after the manual-review",
        "prompt. Case number and PMCID are given so you can track which have",
        "been done.",
        "",
        "=" * 72,
        "",
    ]
    tracking_lines = [
        "# Manual review batch — tracking",
        "",
        "| # | PMCID | Title | First public | Done | Keep? | Notes |",
        "|---|---|---|---|---|---|---|",
    ]

    for i, r in enumerate(picked, 1):
        body = r.get("body") or ""
        if args.body_char_limit and len(body) > args.body_char_limit:
            body = body[:args.body_char_limit] + "\n[...truncated...]"
        text = (
            f"TITLE: {r.get('title','')}\n"
            f"JOURNAL: {r.get('journal','')} ({r.get('year','')})\n\n"
            f"ABSTRACT:\n{r.get('abstract','')}\n\n"
            f"FULL TEXT:\n{body}"
        )
        body_lines += [
            f"CASE {i} of {len(picked)}  —  PMCID {r.get('pmcid')}"
            f"  —  first public {dates.get(r.get('pmcid'), 'unknown')}",
            "-" * 72,
            "",
            text,
            "",
            "=" * 72,
            "",
        ]
        title = (r.get("title") or "").replace("|", "/")[:70]
        tracking_lines.append(
            f"| {i} | {r.get('pmcid')} | {title} | "
            f"{dates.get(r.get('pmcid'), '')} |  |  |  |"
        )

    open(args.output, "w", encoding="utf-8").write("\n".join(body_lines))
    tracking_path = args.tracking_output or args.output.rsplit(".", 1)[0] + "_tracking.md"
    open(tracking_path, "w", encoding="utf-8").write("\n".join(tracking_lines) + "\n")

    print(f"sampled {len(picked)} of {len(pool)} eligible cases "
          f"(seed={args.seed})")
    print(f"wrote {args.output}")
    print(f"wrote {tracking_path}")
    for r in picked:
        print(f"   {r['pmcid']:<14} {(r.get('title') or '')[:78]}")


if __name__ == "__main__":
    main()
