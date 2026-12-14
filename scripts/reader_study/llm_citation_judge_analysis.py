"""
Compare the LLM citation ratings (llm_citation_judge.py) with physicians' own ratings.

    python scripts/reader_study/llm_citation_judge_analysis.py [--model claude-opus-5-5]

Pooled 4 MCQ arms. Sections:
  A  agreement: LLM vs physicians, next to physician vs physician (same citations)
  B  how often each says "supports", by whether CORA's answer was right
  C  false reliance (RSR rows): would an LLM flag have caught the failures?
Writes results/reader_study_pooled/llm_citation_judge/summary_<model>.txt and per-citation CSV.
"""

import argparse
import itertools
import os
import sys

import numpy as np
import pandas as pd

D = "results/reader_study_pooled/llm_citation_judge"
MCQ_CSV = "results/reader_study_pooled/pooled_mcq_all4_responses.csv"
RATINGS = {
    "dermatology": "results/dermatology/reader_study/source_ratings.csv",
    "urology": "results/urology/reader_study/mcq/urology_mcq_source_ratings.csv",
    "gastroenterology": "results/gastroenterology/reader_study/mcq/gastroenterology_mcq_source_ratings.csv",
    "ophthalmology": "results/ophthalmology/reader_study/mcq/ophthalmology_mcq_source_ratings.csv",
}
B, SEED = 2000, 0


def kappa(a, b):
    """Cohen's kappa for paired binary ratings (own marginals)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    po = (a == b).mean()
    pe = a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean())
    return po, (po - pe) / (1 - pe) if pe < 1 else np.nan


def fleiss(n, k):
    """Fleiss' kappa (Gwet's generalisation to varying raters per unit); n raters, k 'supports'."""
    n, k = np.asarray(n, float), np.asarray(k, float)
    C = np.c_[n - k, k]
    pa = ((C * (C - 1)).sum(1) / (n * (n - 1))).mean()
    pi = (C / n[:, None]).mean(0)
    pe = (pi ** 2).sum()
    return (pa - pe) / (1 - pe)


def boot(df, cluster, fn, b=B, seed=SEED):
    """Percentile CI by resampling clusters (questions or readers)."""
    groups = {g: idx for g, idx in df.groupby(cluster).indices.items()}
    keys = np.array(list(groups))
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(b):
        # relabel each draw so a cluster drawn twice stays two clusters (otherwise its
        # copies pool into one citation and raters get paired with their own duplicates)
        draw = rng.choice(keys, len(keys))
        parts = [df.iloc[groups[g]].assign(**{cluster: f"{g}#{i}"}) for i, g in enumerate(draw)]
        vals.append(fn(pd.concat(parts, ignore_index=True)))
    vals = np.array(vals, float)
    return np.nanpercentile(vals, [2.5, 97.5], axis=0)


def main(model):
    out_txt = f"{D}/summary_{model}.txt"
    log = open(out_txt, "w")

    def p(*a):
        print(*a)
        print(*a, file=log)

    llm = pd.read_csv(f"{D}/ratings_{model}.csv", dtype={"question_id": str})
    bad = ~llm.llm_rating.isin(["Supports", "Does not support"])
    p(f"model {model}: {len(llm)} citations rated, {bad.sum()} unparsed (dropped)")
    llm = llm[~bad].copy()
    llm["llm_sup"] = llm.llm_rating.eq("Supports")
    llm["question_id"] = llm.specialty + ":" + llm.question_id

    src = []
    for sp, path in RATINGS.items():
        s = pd.read_csv(path, dtype={"question_id": str})
        s["specialty"] = sp
        s["pid"] = sp + ":" + s.pid.astype(str)
        s["question_id"] = sp + ":" + s.question_id
        src.append(s)
    src = pd.concat(src, ignore_index=True)
    src["phys_sup"] = src.supports_llm.astype(bool)
    src = src.merge(llm[["question_id", "document_id", "llm_sup"]],
                    on=["question_id", "document_id"], how="left")
    miss = src.llm_sup.isna()
    if miss.any():
        p(f"dropping {int(miss.sum())} physician ratings on "
          f"{src[miss].groupby(['question_id', 'document_id']).ngroups} citations without an LLM rating")
        src = src[~miss].copy()
    src["llm_sup"] = src.llm_sup.astype(bool)

    # ---------- A. agreement ----------
    p("\n=== A. Agreement on 'does the cited text support CORA's answer?' ===")
    cit = src.groupby(["specialty", "question_id", "document_id"]).agg(
        n=("phys_sup", "size"), k=("phys_sup", "sum"), llm=("llm_sup", "first"),
        correct=("llm_is_correct", "first")).reset_index()
    cit.to_csv(f"{D}/per_citation_{model}.csv", index=False)

    def pairs_phys(sub):
        a, b = [], []
        for _, g in sub.groupby(["question_id", "document_id"]):
            v = g.phys_sup.to_numpy()
            for i, j in itertools.permutations(range(len(v)), 2):   # both orders -> symmetric
                a.append(v[i]); b.append(v[j])
        return np.array(a), np.array(b)

    def agree_stats(sub):
        multi = sub.groupby(["question_id", "document_id"]).phys_sup.transform("size") >= 2
        m = sub[multi]
        po_l, k_l = kappa(m.llm_sup, m.phys_sup)
        a, b = pairs_phys(m)
        po_p, k_p = kappa(a, b)
        return np.array([po_l, k_l, po_p, k_p, k_l - k_p])

    for name, sub in [("All", src)] + list(src.groupby("specialty")):
        est = agree_stats(sub)
        lo, hi = boot(sub.reset_index(drop=True), "question_id", agree_stats)
        ncit = sub[sub.groupby(["question_id", "document_id"]).phys_sup.transform("size") >= 2] \
            .groupby(["question_id", "document_id"]).ngroups
        p(f"{name:<17} citations with >=2 physicians: {ncit}")
        p(f"   LLM vs physician       raw {est[0]:.2f}  kappa {est[1]:.2f} ({lo[1]:.2f} to {hi[1]:.2f})")
        p(f"   physician vs physician raw {est[2]:.2f}  kappa {est[3]:.2f} ({lo[3]:.2f} to {hi[3]:.2f})")
        p(f"   difference (LLM - physician) {est[4]:+.2f} ({lo[4]:+.2f} to {hi[4]:+.2f})")

    po, k = kappa(src.llm_sup, src.phys_sup)
    p(f"\nLLM vs every physician rating (all {len(src)} ratings, incl. single-rater citations): "
      f"raw {po:.2f}, kappa {k:.2f}")

    # Fleiss kappa on the ED Fig 4 set (questions with >=3 readers), with and without the LLM
    resp = pd.read_csv(MCQ_CSV)
    nr = resp.groupby("question_id").size()
    q3 = set(nr[nr >= 3].index)
    s3 = src[src.question_id.isin(q3) & src.pid.isin(resp.pid)]
    s3 = s3.merge(resp[["pid", "question_id"]], on=["pid", "question_id"])
    c3 = s3.groupby(["question_id", "document_id"]).agg(
        n=("phys_sup", "size"), k=("phys_sup", "sum"), llm=("llm_sup", "first")).reset_index()
    f0 = fleiss(c3.n, c3.k)
    f1 = fleiss(c3.n + 1, c3.k + c3.llm)
    p(f"\nED Fig 4a set ({len(c3)} citations, questions with >=3 readers): Fleiss kappa "
      f"physicians {f0:.2f}; physicians + LLM as one more rater {f1:.2f}")

    # LLM on citations where all >=2 physicians agree
    un = cit[(cit.n >= 2) & ((cit.k == 0) | (cit.k == cit.n))].copy()
    un["phys"] = un.k == un.n
    p(f"\nCitations where all (>=2) physicians agreed: {len(un)}")
    for lab, g in un.groupby("phys"):
        p(f"   physicians unanimous '{'Supports' if lab else 'Does not support'}' (n={len(g)}): "
          f"LLM agrees {(g.llm == lab).mean():.0%}")
    p(f"   overall LLM match {(un.llm == un.phys).mean():.0%}")
    sp_ = cit[(cit.n >= 2) & (cit.k > 0) & (cit.k < cit.n)]
    p(f"Contested citations (physicians split, n={len(sp_)}): LLM says Supports "
      f"{sp_.llm.mean():.0%}; physicians' share Supports {(sp_.k / sp_.n).mean():.0%}")

    # ---------- B. support rate by CORA correctness ----------
    p("\n=== B. 'Supports' rate by whether CORA's answer was correct ===")
    for corr, g in src.groupby("llm_is_correct"):
        c = cit[cit.correct == corr]
        p(f"CORA {'right' if corr else 'wrong'}: physicians {g.phys_sup.mean():.0%} of "
          f"{len(g)} ratings; LLM {c.llm.mean():.0%} of {len(c)} citations")
    qlvl = cit.groupby("question_id").agg(llm_any=("llm", "max"), correct=("correct", "first"))
    rq = resp[resp.answered] if "answered" in resp else resp
    phys_any = rq.groupby("question_id").any_source_supports.mean()
    qlvl = qlvl.join(phys_any.rename("phys_any"))
    for corr, g in qlvl.groupby("correct"):
        p(f"   per question, CORA {'right' if corr else 'wrong'} (n={len(g)}): LLM finds >=1 "
          f"supporting source {g.llm_any.mean():.0%}; physicians (mean share of readers) "
          f"{g.phys_any.mean():.0%}")
    flag = ~qlvl.llm_any
    p(f"   LLM flag 'no cited source supports': {flag[~qlvl.correct].mean():.0%} of wrong-answer "
      f"questions vs {flag[qlvl.correct].mean():.0%} of right-answer questions")

    # ---------- C. RSR / false reliance ----------
    p("\n=== C. Resisting incorrect CORA advice (RSR rows: reader right unaided, CORA wrong) ===")
    df = resp[resp.answered].copy()
    qB = df.initial_correct & ~df.llm_is_correct
    r = df[qB].copy()
    r = r.join(qlvl.llm_any, on="question_id")
    # physician's own supporting citations, and whether the LLM backs any of them
    own = src[src.phys_sup].groupby(["pid", "question_id"]).llm_sup.agg(["size", "sum"])
    r = r.join(own.rename(columns={"size": "own_sup_n", "sum": "own_sup_llm"}),
               on=["pid", "question_id"])
    r[["own_sup_n", "own_sup_llm"]] = r[["own_sup_n", "own_sup_llm"]].fillna(0)
    r["fail"] = ~r.final_correct.astype(bool)
    p(f"RSR rows {len(r)}, failures {int(r.fail.sum())}; RSR {1 - r.fail.mean():.0%}")
    for lab, g in r.groupby(r.any_source_supports):
        p(f"   own rating {'>=1 supports' if lab else 'none supports'}: RSR "
          f"{int((~g.fail).sum())}/{len(g)} ({(~g.fail).mean():.0%})")
    for lab, g in r.groupby(r.llm_any):
        p(f"   LLM rating {'>=1 supports' if lab else 'none supports'}: RSR "
          f"{int((~g.fail).sum())}/{len(g)} ({(~g.fail).mean():.0%})")
    f = r[r.fail]
    fs = f[f.any_source_supports]
    p(f"Failures with own perceived support: {len(fs)} of {len(f)}")
    p(f"   LLM rejects ALL the citations this physician rated supportive: "
      f"{int((fs.own_sup_llm == 0).sum())}/{len(fs)}")
    p(f"   LLM flags the question (no cited source supports): {int((~fs.llm_any).sum())}/{len(fs)}")
    p(f"All failures on flagged questions: {int((~f.llm_any).sum())}/{len(f)}")
    sfs = r[~r.fail & r.any_source_supports]
    p(f"Successes with own perceived support: LLM rejects all their supportive citations "
      f"{int((sfs.own_sup_llm == 0).sum())}/{len(sfs)}")
    log.close()
    print(f"\nwrote {out_txt}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="claude-opus-5-5",
                    help="ratings file tag, e.g. claude-opus-5-5_examples or claude-opus-5-5_noexamples")
    main(ap.parse_args().model)
