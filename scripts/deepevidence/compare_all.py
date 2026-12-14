"""DeepEvidence vs Biomni vs CORA vs Llama 4 alone on DermCaseQA: sufficient (437), non-sufficient (561) and all (998).

All four use Llama 4 Scout and the same Claude Sonnet 4.6 judge. Strict = "Correct" only (as in the
paper); lenient = "Correct" or "Partially correct".

CORA on non-sufficient questions = Llama 4 answering with the context CORA had after three rounds
(answer_source agentic_rag_insufficient). Alternative "CORA, fallback" = CORA's answer where retrieval
was sufficient and the Llama 4 baseline answer where it was not (no retrieval shown).

    .venv/bin/python scripts/deepevidence/compare_all.py [--partial]
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parents[2]
R = ROOT / "results/dermatology"
OUT = R / "deepevidence_full_nonsufficient"
FILES = {
    "sufficient": {
        "Llama 4 alone": R / "llama4/results_llama4_pubmed_base.csv",
        "CORA": R / "llama4/results_llama4_pubmed_rag.csv",
        "Biomni": R / "biomni_full/results_biomni_llama4_pubmed.csv",
        "DeepEvidence": R / "deepevidence_full/results_deepevidence_llama4_pubmed.csv",
    },
    "not sufficient": {
        "Llama 4 alone": R / "llama4/results_llama4_pubmed_base_nonsufficient.csv",
        "CORA": R / "llama4/results_llama4_pubmed_rag_nonsufficient.csv",
        "Biomni": R / "biomni_full_nonsufficient/results_biomni_llama4_pubmed.csv",
        "DeepEvidence": OUT / "results_deepevidence_llama4_pubmed.csv",
    },
}


def verdicts(path):
    d = pd.read_csv(path)
    d = d.assign(question_id=d.question_id.astype(str)).drop_duplicates("question_id")
    return d.set_index("question_id").verdict


def load(group):
    v = {k: verdicts(f) for k, f in FILES[group].items()}
    ids = sorted(set.intersection(*(set(s.dropna().index) for s in v.values())), key=int)
    return {k: s.loc[ids].fillna("Incorrect") for k, s in v.items()}, len(v["Llama 4 alone"])


def boot(x, n=10000, seed=42):
    x = np.asarray(x, float)
    idx = np.random.default_rng(seed).integers(0, len(x), (n, len(x)))
    return x.mean(), *np.percentile(x[idx].mean(1), [2.5, 97.5])


def mcnemar(a, b):
    oa, ob = int((a & ~b).sum()), int((~a & b).sum())
    return oa, ob, (binomtest(oa, oa + ob, 0.5).pvalue if oa + ob else 1.0)


def main():
    sets = {}
    for g in FILES:
        sets[g], n_all = load(g)
        if len(next(iter(sets[g].values()))) < n_all and "--partial" not in sys.argv:
            print(f"[{g}] only {len(next(iter(sets[g].values())))} of {n_all} questions have all four verdicts")
    sets["all"] = {k: pd.concat([sets["sufficient"][k], sets["not sufficient"][k]]) for k in FILES["sufficient"]}
    sets["all"]["CORA, fallback"] = pd.concat([sets["sufficient"]["CORA"], sets["not sufficient"]["Llama 4 alone"]])

    rows, pairs = [], []
    for g, s in sets.items():
        for k, v in s.items():
            m, lo, hi = boot(v == "Correct")
            rows.append({"set": g, "system": k, "n": len(v), "correct": int((v == "Correct").sum()),
                         "strict_%": round(100 * m, 1), "ci_lo": round(100 * lo, 1), "ci_hi": round(100 * hi, 1),
                         "lenient_%": round(100 * v.isin(["Correct", "Partially correct"]).mean(), 1)})
        for a, b in [("CORA", "DeepEvidence"), ("DeepEvidence", "Llama 4 alone"), ("DeepEvidence", "Biomni"),
                            ("CORA", "Biomni"), ("CORA", "Llama 4 alone")] + (
                [("CORA, fallback", "DeepEvidence")] if g == "all" else []):
            xa, xb = (s[a] == "Correct").to_numpy(), (s[b] == "Correct").to_numpy()
            d, lo, hi = boot(xa.astype(float) - xb)
            oa, ob, p = mcnemar(xa, xb)
            pairs.append({"set": g, "comparison": f"{a} vs {b}", "diff_pp": round(100 * d, 1),
                          "ci_lo": round(100 * lo, 1), "ci_hi": round(100 * hi, 1),
                          "only_first": oa, "only_second": ob, "p_exact_mcnemar": p})
    tab, pr = pd.DataFrame(rows), pd.DataFrame(pairs)
    print(tab.to_string(index=False)); print(); print(pr.to_string(index=False))
    tab.to_csv(OUT / "comparison_all.csv", index=False)
    pr.to_csv(OUT / "comparison_all_pairs.csv", index=False)


if __name__ == "__main__":
    main()
