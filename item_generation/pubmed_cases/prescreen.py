"""
prescreen.py

Filter a fetched PMC corpus down to genuine SINGLE-PATIENT case reports before
item generation.

The fetch query uses "Case Reports"[pt], but that publication type is applied
loosely: the gastroenterology corpus contains three-patient genotype-phenotype
series, systematic reviews with an illustrative case, and retrospective cohorts
with a structured Methods/Results abstract. PMC12922342 ("three pediatric
patients with IL10RA variants") is one such record, and it survived all four
generation pilots -- the verifier checks leakage, grounding and specialty scope,
but never asks whether the source describes one patient.

This matters because segment A of a case series can blend several patients, so
the vignette stops describing one person and the keyed answer may belong to a
different patient than the findings do.

Heuristics only, no API calls, so it is free to re-run with different settings.
Everything excluded is written to a second file WITH its reasons, so the drops
can be eyeballed and the rules loosened rather than trusted blindly.

Takes EITHER an already date-filtered --input, OR the raw fetch plus its
--dateaudit sidecar (from audit_case_report_dates.py), in which case the
date filter (verdict == "clean") is applied in-memory before classification.
The latter avoids persisting a "clean.jsonl" file that is nothing but a
filtered join of the raw fetch and the sidecar -- both of those are worth
keeping (the raw fetch is an irreproducible snapshot; the sidecar cost
rate-limited PubMed/Crossref calls to build), but the join itself is free and
instant, so materializing it as a third 18MB file bought nothing.

    # see what would be dropped, write nothing
    python -m item_generation.pubmed_cases.prescreen \
        --raw Data/pubmed_cases/gastroenterology/raw/case_reports_2025_2026.jsonl \
        --dateaudit Data/pubmed_cases/gastroenterology/raw/dateaudit_2025_2026.jsonl \
        --dry-run

    # write the filtered corpus, excluding paediatric-only reports
    python -m item_generation.pubmed_cases.prescreen \
        --raw Data/pubmed_cases/gastroenterology/raw/case_reports_2025_2026.jsonl \
        --dateaudit Data/pubmed_cases/gastroenterology/raw/dateaudit_2025_2026.jsonl \
        --exclude-paediatric
"""

import argparse
import collections
import json
import re
from pathlib import Path

# Rules are split into HARD excludes, which always drop a record, and SOFT
# signals, which drop it only when there is no strong evidence that it really is
# a single case report. A negative-only ruleset over-rejected badly on the first
# pass: "Case report and literature review" is a standard single-case title,
# case-report abstracts often carry Results/Objective headings, and a case report
# that screens the patient's family mentions several individuals.

# --- HARD: secondary research, never a single case ---------------------------
RE_SECONDARY = re.compile(
    r"\b(systematic review|meta-?analys\w*|scoping review|umbrella review"
    r"|pooled analysis|case-based (?:systematic )?review)\b", re.I)
REVIEW_TYPES = {"review-article", "editorial", "correction", "retraction"}

# --- HARD: autopsy / forensic reports ----------------------------------------
# The patient is already dead, so "what is the most appropriate next
# investigation" has no meaning, and post-mortem findings leak into the stem
# disguised as clinical signs. PMC13331834 produced a vignette giving greenish-
# brown skin discoloration as a physical examination finding -- it was early
# decomposition recorded at external examination of the deceased -- alongside
# vital signs and a white cell count that appear NOWHERE in the source. The
# generator invented a living-patient encounter to fill the presentation segment.
RE_AUTOPSY = re.compile(
    r"\b(autops(?:y|ies)|post-?mortem|necropsy|forensic|medico-?legal"
    r"|rigor mortis|livor mortis|lividity|found dead|the deceased"
    r"|cause of death was determined)\b", re.I)
AUTOPSY_MIN_HITS = 3   # one passing mention of "autopsy" in a discussion is fine


# --- HARD: the entity itself is undescribed ----------------------------------
# A reader cannot name a condition that has never been reported, so the item
# measures nothing. Deliberately NARROW: it matches claims that the ENTITY is
# new, not the far commoner "to our knowledge this is the first case of X in a
# patient with Y", which is a claim about a combination. Measured on the gastro
# corpus: entity-novel 10 cases, first-occurrence 69. The 11 kept items carrying
# a first-occurrence claim key to isolated hepatic sarcoidosis, hilar
# cholangiocarcinoma, angiodysplasia and the like -- all standard entities -- so
# the broad rule would have discarded good items to remove none.
RE_NOVEL_ENTITY = re.compile(
    r"(not (?:been )?(?:previously |hitherto )?(?:described|reported) in the (?:English )?literature"
    r"|hitherto undescribed|previously undescribed"
    r"|not previously (?:been )?(?:described|characterized)"
    r"|novel (?:entity|disease|condition|neoplasm)"
    r"|first description of (?:a |an )?(?:novel|new)"
    r"|newly (?:described|recognized|proposed) entity"
    r"|no (?:prior|previous) (?:description|report)s? of this (?:entity|condition))", re.I)


# --- SOFT: suggests several patients -----------------------------------------
RE_SERIES = re.compile(r"\bcase series\b", re.I)

_NUM = (r"(?:two|three|four|five|six|seven|eight|nine|ten|eleven|twelve"
        r"|[2-9]|[1-9]\d+)")
_SUBJ = r"(?:patients|cases|children|infants|individuals|subjects|men|women)"
RE_MULTI = re.compile(rf"\b{_NUM}\s+(?:\w+[- ]){{0,3}}{_SUBJ}\b", re.I)

# "only two cases have been reported in the literature" is about prior
# publications, not this study's subjects.
RE_LIT_CONTEXT = re.compile(
    r"(in the literature|have been (?:reported|described|published)"
    r"|previously (?:reported|described)|reported worldwide|to date"
    r"|fewer than|less than|only a few|reported cases|published cases)", re.I)

# Only cohort-style headings count. Results/Objective/Conclusion appear in plenty
# of single-case abstracts and are useless as a discriminator.
RE_COHORT_HEADING = re.compile(
    r"^#{0,3}\s*(Methods|Patients and methods|Materials and methods"
    r"|Study design|Statistical analysis)\b", re.I | re.M)

# --- POSITIVE: evidence this really is one patient ---------------------------
RE_CASE_HEADING = re.compile(
    r"^#{0,3}\s*(Case (?:presentation|report|description|summary|history))\b",
    re.I | re.M)
RE_CASE_TITLE = re.compile(
    r"\b(a case report|case report|report of a case|a rare case|an unusual case"
    r"|we report a|we present a|we describe a)\b", re.I)
RE_ONE_PATIENT = re.compile(
    r"\ba\s+\d{1,3}[-\s]?(?:year|yr)s?[-\s]?old\s+\w*\s*"
    r"(?:man|woman|male|female|boy|girl|patient|gentleman|lady)\b", re.I)
CASE_TYPES = {"case-report", "case-study"}

# --- age / paediatric --------------------------------------------------------
# Ages are matched as tokens and converted to years, because case reports write
# them as "10-year-7-month-old boy" and "3.5-month-old girl" -- both slipped past
# an earlier "(\d+)[-\s]?years?[-\s]?old" pattern and reached the generated items.
# "old" is required within 30 characters so that "a 2-year history of pain" in a
# 45-year-old is not read as a patient age.
RE_AGE_TOKEN = re.compile(
    r"(\d{1,3}(?:\.\d+)?)\s*[-\s]?\s*(year|yr|month|mo|week|wk|day)s?\b", re.I)
_TO_YEARS = {"year": 1.0, "yr": 1.0, "month": 1/12, "mo": 1/12,
             "week": 1/52, "wk": 1/52, "day": 1/365}
RE_PAED_WORD = re.compile(
    r"\b(p[ae]diatric|neonat\w*|newborn|infant|toddler|adolescen\w*"
    r"|boy|girl|schoolboy|schoolgirl)\b", re.I)


def patient_ages_in_years(text):
    """Age expressions that are actually describing a person's age."""
    ages = []
    for m in RE_AGE_TOKEN.finditer(text):
        if not re.search(r"\bold\b", text[m.end(): m.end() + 30], re.I):
            continue
        n, unit = float(m.group(1)), m.group(2).lower()
        yrs = n * _TO_YEARS[unit]
        if 0 < yrs <= 120:
            ages.append(yrs)
    return ages


def _text(rec):
    return f"{rec.get('title') or ''}\n{rec.get('abstract') or ''}"


def _multi_patient_hits(text):
    """Multi-patient mentions that are NOT talking about the prior literature."""
    hits = []
    for m in RE_MULTI.finditer(text):
        window = text[max(0, m.start() - 90): m.end() + 90]
        if RE_LIT_CONTEXT.search(window):
            continue
        hits.append(m.group(0).strip())
    return hits


STRONG_EVIDENCE = {"case_report_title", "case_presentation_heading"}


def _single_case_evidence(rec, text, abstract):
    ev = []
    if (rec.get("article_type") or "").lower() in CASE_TYPES:
        ev.append("article_type")
    if RE_CASE_HEADING.search(abstract):
        ev.append("case_presentation_heading")
    if RE_CASE_TITLE.search(rec.get("title") or ""):
        ev.append("case_report_title")
    if RE_ONE_PATIENT.search(text):
        ev.append("single_patient_described")
    return ev


def classify(rec, exclude_paediatric=False):
    """Return (reasons, evidence). Empty reasons means keep."""
    text = _text(rec)
    abstract = rec.get("abstract") or ""
    reasons, evidence = [], {}

    # --- hard excludes -------------------------------------------------------
    atype = (rec.get("article_type") or "").lower()
    if atype in REVIEW_TYPES:
        reasons.append("non_research_article_type")
        evidence["article_type"] = atype
    m = RE_SECONDARY.search(text)
    if m:
        reasons.append("secondary_research")
        evidence["secondary_term"] = m.group(0)

    body = f"{text}\n{rec.get('body') or ''}"
    m = RE_NOVEL_ENTITY.search(body)
    if m:
        reasons.append("undescribed_entity")
        evidence["novelty_claim"] = m.group(0)[:80]

    autopsy = RE_AUTOPSY.findall(body)
    if len(autopsy) >= AUTOPSY_MIN_HITS:
        reasons.append("autopsy_or_forensic")
        evidence["autopsy_terms"] = sorted({a.lower() for a in autopsy})[:6]

    # --- soft signals --------------------------------------------------------
    soft = {}
    if RE_SERIES.search(text):
        soft["case_series_mention"] = RE_SERIES.search(text).group(0)
    hits = _multi_patient_hits(text)
    if hits:
        soft["multi_patient_phrases"] = hits[:4]
    m = RE_COHORT_HEADING.search(abstract)
    if m:
        soft["cohort_abstract_heading"] = m.group(1)

    single = _single_case_evidence(rec, text, abstract)
    if single:
        evidence["single_case_evidence"] = single

    # A "case series" in the title is decisive regardless of other evidence.
    if RE_SERIES.search(rec.get("title") or ""):
        reasons.append("case_series")
        evidence.update(soft)
    elif soft:
        # One STRONG sign (an explicit "Case Report" title label, or a Case
        # presentation heading) outweighs a soft signal on its own; weaker signs
        # such as the article_type tag need to agree with a second.
        if not (set(single) & STRONG_EVIDENCE) and len(single) < 2:
            reasons.append("multi_patient")
            evidence.update(soft)
        else:
            evidence["soft_signals_overridden"] = soft

    # --- paediatric ----------------------------------------------------------
    ages = patient_ages_in_years(text)
    if ages:
        evidence["ages_years"] = [round(a, 2) for a in sorted(set(ages))]
    paediatric = bool(ages) and max(ages) < 18
    if not ages and RE_PAED_WORD.search(text):
        paediatric = True
        evidence["paediatric_term"] = RE_PAED_WORD.search(text).group(0)
    if paediatric:
        evidence["paediatric"] = True
        if exclude_paediatric:
            reasons.append("paediatric")

    return reasons, evidence


def load_date_filtered(raw_path, dateaudit_path):
    """Join the raw fetch to its date-audit sidecar and keep verdict == clean.

    Mirrors audit_case_report_dates.py's own clean-file filter (earliest
    public date >= cutoff, no unresolved preprint) without re-running the
    network-bound audit or persisting the joined result to disk.
    """
    audit_by_id = {}
    for line in open(dateaudit_path, encoding="utf-8"):
        a = json.loads(line)
        for key in ("pmcid", "pmid"):
            v = a.get(key)
            if v:
                audit_by_id[str(v)] = a

    rows = [json.loads(l) for l in open(raw_path, encoding="utf-8")]
    clean = []
    for r in rows:
        a = audit_by_id.get(str(r.get("pmcid") or "")) or audit_by_id.get(str(r.get("pmid") or ""))
        if a is not None and a.get("verdict") == "clean":
            clean.append(r)
    print(f"date filter: {len(rows)} raw -> {len(clean)} clean "
          f"(via {dateaudit_path})")
    return clean


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", help="an already date-filtered corpus")
    ap.add_argument("--raw", help="raw fetch; use with --dateaudit instead of --input")
    ap.add_argument("--dateaudit", help="dateaudit sidecar; use with --raw instead of --input")
    ap.add_argument("--output", help="kept records (default: <input>_singlecase.jsonl)")
    ap.add_argument("--excluded", help="dropped records with reasons "
                                       "(default: <input>_singlecase_excluded.jsonl)")
    ap.add_argument("--exclude-paediatric", action="store_true",
                    help="also drop reports whose only patient is under 18")
    ap.add_argument("--show", type=int, default=6,
                    help="print this many example drops per reason (default 6)")
    ap.add_argument("--dry-run", action="store_true", help="report only, write nothing")
    args = ap.parse_args()

    if bool(args.raw) != bool(args.dateaudit):
        ap.error("--raw and --dateaudit must be given together")
    if not args.input and not args.raw:
        ap.error("give either --input or --raw/--dateaudit")

    if args.raw:
        rows = load_date_filtered(args.raw, args.dateaudit)
        stem_source = args.raw
    else:
        rows = [json.loads(l) for l in open(args.input, encoding="utf-8")]
        stem_source = args.input

    kept, dropped = [], []
    counts = collections.Counter()
    examples = collections.defaultdict(list)

    for r in rows:
        reasons, evidence = classify(r, args.exclude_paediatric)
        if reasons:
            r = dict(r, exclusion_reasons=reasons, exclusion_evidence=evidence)
            dropped.append(r)
            for x in reasons:
                counts[x] += 1
                if len(examples[x]) < args.show:
                    examples[x].append(r)
        else:
            kept.append(r)

    n = len(rows)
    print(f"input: {stem_source}")
    print(f"{n} records -> kept {len(kept)} ({100*len(kept)/n:.0f}%), "
          f"dropped {len(dropped)} ({100*len(dropped)/n:.0f}%)")
    print("\nreasons (a record can trigger several):")
    for reason, c in counts.most_common():
        print(f"  {reason:30} {c:5}")

    if args.show:
        print("\nexamples per reason -- check these for false positives:")
        for reason, recs in examples.items():
            print(f"\n  [{reason}]")
            for r in recs:
                ev = {k: v for k, v in r["exclusion_evidence"].items()
                      if k not in ("ages_mentioned", "paediatric")}
                print(f"    {r.get('pmcid'):<14} {(r.get('title') or '')[:78]}")
                if ev:
                    print(f"       evidence: {json.dumps(ev, ensure_ascii=False)[:150]}")

    if args.dry_run:
        print("\n(dry run, nothing written)")
        return

    stem = Path(stem_source)
    out_k = Path(args.output or stem.with_name(stem.stem + "_singlecase.jsonl"))
    out_d = Path(args.excluded or stem.with_name(stem.stem + "_singlecase_excluded.jsonl"))
    for path, recs in ((out_k, kept), (out_d, dropped)):
        with path.open("w", encoding="utf-8") as f:
            for r in recs:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"\nwrote {out_k} ({len(kept)})")
    print(f"wrote {out_d} ({len(dropped)})")


if __name__ == "__main__":
    main()
