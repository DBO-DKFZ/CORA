"""Compare the Biomni pilot with CORA and the Llama 4 baseline on the same DermCaseQA questions.

All three use Llama 4 Scout as the answering model and the same Claude Sonnet 4.6 judge.
Strict = "Correct" only (as in the paper); lenient = "Correct" or "Partially correct".

    python scripts/biomni/compare_pilot.py [results/dermatology/biomni_full]
"""
import sys
from pathlib import Path

import pandas as pd
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / (sys.argv[1] if len(sys.argv) > 1 else "results/dermatology/biomni_pilot")
bio = pd.read_csv(RUN / "results_biomni_llama4_pubmed.csv")
cora = pd.read_csv(ROOT / "results/dermatology/llama4/results_llama4_pubmed_rag.csv")
base = pd.read_csv(ROOT / "results/dermatology/llama4/results_llama4_pubmed_base.csv")

ids = bio.question_id.astype(str)
sets = {}
for name, df in [("Llama 4 alone", base), ("CORA (Llama 4)", cora), ("Biomni (Llama 4)", bio)]:
    df = df.set_index(df.question_id.astype(str)).loc[ids]
    sets[name] = df.verdict.fillna("Incorrect")

rows = []
for name, v in sets.items():
    rows.append({"system": name, "n": len(v),
                 "strict_%": round(100 * (v == "Correct").mean(), 1),
                 "lenient_%": round(100 * v.isin(["Correct", "Partially correct"]).mean(), 1),
                 "partial_n": int((v == "Partially correct").sum())})
tab = pd.DataFrame(rows)
print(tab.to_string(index=False))


def mcnemar(a, b, label):
    a, b = (a == "Correct"), (b == "Correct")
    only_a, only_b = int((a & ~b).sum()), int((~a & b).sum())
    p = binomtest(only_a, only_a + only_b, 0.5).pvalue if only_a + only_b else 1.0
    print(f"{label}: discordant {only_a} vs {only_b}, exact McNemar P={p:.3f}")


mcnemar(sets["CORA (Llama 4)"], sets["Biomni (Llama 4)"], "CORA vs Biomni")
mcnemar(sets["Biomni (Llama 4)"], sets["Llama 4 alone"], "Biomni vs Llama 4 alone")
print(f"\nBiomni run: errors/timeouts {bio.error.notna().sum()}, leak flags {int(bio.leak_flag.sum())}, "
      f"median {bio.seconds.median():.0f} s and {bio.n_steps.median():.0f} steps per question")
tab.to_csv(RUN / "comparison.csv", index=False)
