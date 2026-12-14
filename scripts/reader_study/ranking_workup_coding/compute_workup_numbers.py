"""Manuscript work-up numbers (ranking arm, Q2 test choice) from the LLM item coding.

Inputs:
  results/reader_study_pooled/ranking_workup_decisions.csv   reader responses (fin1, q2_answer, ...)
  results/reader_study_pooled/ranking_workup_llm/<model>_run<N>.jsonl  from llm_code_items.py
Definitions (per decision):
  test follows top-1   final top-1 letter is among the diagnoses the chosen test checks
  serious alt offered  some offered test checks a diagnosis with higher severity than the final top-1
  serious alt covered  the chosen test checks a diagnosis with higher severity than the final top-1
  AI-induced error     initial top-1 correct, final top-1 = CORA's (incorrect) answer
  still detects        the chosen test checks the correct diagnosis
The current hand / keyword coding (columns cov_top1, workup_class, cov_correct) is printed alongside.

Run from the repo root:
  python scripts/reader_study/ranking_workup_coding/compute_workup_numbers.py [--runs 1 2 3]
"""
import argparse
import json
from collections import Counter

import pandas as pd

DECISIONS = "results/reader_study_pooled/ranking_workup_decisions.csv"
MORE = "results/reader_study_pooled/ranking_workup_llm/{model}_more_serious_run{run}.jsonl"
CLASSES = "results/reader_study_pooled/ranking_workup_llm/decisions_llm_coding.csv"
LLM = "results/reader_study_pooled/ranking_workup_llm/{model}_run{run}.jsonl"


def load_coding(model, runs):
    """key -> (severity dict, checks dict). Several runs: majority vote per field."""
    per_run = []
    for run in runs:
        c = {}
        for line in open(LLM.format(model=model, run=run)):
            r = json.loads(line)
            sev = {d["letter"]: d["severity"] for d in r["coding"]["diagnoses"]}
            chk = {t["letter"]: frozenset(t["checks"]) for t in r["coding"]["tests"]}
            c[r["key"]] = (sev, chk)
        per_run.append(c)
    keys = set.intersection(*(set(c) for c in per_run))
    out = {}
    for k in keys:
        sev = {l: Counter(c[k][0][l] for c in per_run).most_common(1)[0][0] for l in per_run[0][k][0]}
        chk = {}
        for t in per_run[0][k][1]:
            votes = Counter(l for c in per_run for l in c[k][1][t])
            chk[t] = frozenset(l for l, n in votes.items() if n * 2 > len(per_run))
        out[k] = (sev, chk)
    return out, per_run


def load_more_serious(model, run):
    """key -> {letter: set of letters clearly more serious} (llm_code_more_serious.py)."""
    out = {}
    for line in open(MORE.format(model=model, run=run)):
        r = json.loads(line)
        out[r["key"]] = {d["letter"]: set(d["more_serious"]) for d in r["coding"]["diagnoses"]}
    return out


def score(d, coding, more=None):
    """more=None: 'more serious' = higher absolute tier; else the relative within-item coding."""
    rows = []
    for _, r in d.iterrows():
        sev, chk = coding[r.question_id]
        worse = more[r.question_id][r.fin1] if more else {l for l in sev if sev[l] > sev[r.fin1]}
        chosen = chk[r.q2_answer]
        alt, own = bool(chosen & worse), r.fin1 in chosen
        offered = any(l in worse for t in chk.values() for l in t)
        rows.append({
            "workup_class": ("no_alternative" if not offered else "safety_net" if alt and not own
                             else "covers_both" if alt else "own_only" if own else "other"),
            "follows": r.fin1 in chosen,
            "alt_offered": any(l in worse for t in chk.values() for l in t),
            "alt_covered": any(l in worse for l in chosen),
            "detects_true": r.correct_choice in chosen,
        })
    return pd.DataFrame(rows, index=d.index)


def report(d, s, label):
    n = len(d)
    ai_err = (d.initial_correct & ~d.final_correct & (d.fin1 == d.llm_answer) & ~d.llm_is_correct)
    off = s.alt_offered
    print(f"\n{label}")
    print(f"  test follows final top-1:     {s.follows.sum()}/{n} ({100 * s.follows.mean():.1f}%)")
    print(f"  serious alternative offered:  {off.sum()}")
    print(f"  ... test covers it:           {s.alt_covered[off].sum()}/{off.sum()} ({100 * s.alt_covered[off].mean():.1f}%)")
    print(f"  AI-induced errors:            {ai_err.sum()}")
    print(f"  ... test still detects true:  {s.detects_true[ai_err].sum()}/{ai_err.sum()}")
    return ai_err


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="claude-sonnet-4-6")
    ap.add_argument("--runs", type=int, nargs="+", default=[1])
    ap.add_argument("--more-serious-run", type=int, default=None,
                    help="use the relative severity coding of this run for the safety-net numbers")
    a = ap.parse_args()

    d = pd.read_csv(DECISIONS)
    for c in ["initial_correct", "final_correct", "llm_is_correct", "cov_top1", "cov_correct"]:
        d[c] = d[c].astype(bool)
    coding, per_run = load_coding(a.model, a.runs)
    missing = set(d.question_id) - set(coding)
    assert not missing, f"items not coded in every run: {sorted(missing)}"

    hand = pd.DataFrame({
        "follows": d.cov_top1,
        "alt_offered": d.workup_class != "no_alternative",
        "alt_covered": d.workup_class.isin(["safety_net", "covers_both"]),
        "detects_true": d.cov_correct,
    })
    ai_err = report(d, hand, "Current hand / keyword coding")
    s = score(d, coding)
    report(d, s, f"LLM coding ({a.model}, runs {a.runs}{', majority vote' if len(a.runs) > 1 else ''}), absolute severity tiers")
    if a.more_serious_run:
        more = load_more_serious(a.model, a.more_serious_run)
        assert set(d.question_id) <= set(more), "relative severity coding incomplete"
        s = score(d, coding, more)
        report(d, s, f"LLM coding, relative severity (more_serious run {a.more_serious_run})")
        out = pd.concat([d[["pid", "sp", "question_id"]], s], axis=1)
        out.to_csv(CLASSES, index=False)
        print(f"  per-decision classes -> {CLASSES}:", s.workup_class.value_counts().to_dict())

    print("\nDecision-level agreement, LLM vs hand coding:")
    for c in ["follows", "alt_offered", "alt_covered", "detects_true"]:
        print(f"  {c:14s} {(s[c] == hand[c]).mean():.1%}")
    print("\nAI-induced errors, item by item (hand / LLM 'test still detects true disease'):")
    for i in d.index[ai_err]:
        r = d.loc[i]
        print(f"  {r.pid:20s} {r.question_id:32s} {hand.detects_true[i]!s:5s} {s.detects_true[i]!s:5s}  {r.q2_answer_text[:60]}")

    if len(a.runs) > 1:
        print("\nRun-to-run stability:")
        for run, c in zip(a.runs, per_run):
            sr = score(d, {k: c[k] for k in coding})
            print(f"  run {run}: follows {sr.follows.sum()}, offered {sr.alt_offered.sum()}, "
                  f"covered {sr.alt_covered[sr.alt_offered].sum()}, still detects {sr.detects_true[ai_err].sum()}")


if __name__ == "__main__":
    main()
