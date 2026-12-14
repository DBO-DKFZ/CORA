"""Variant of plot_partial_correct.py: partially correct answers score 0.5 instead of 1.

Score per answer: Correct = 1, Partially correct = 0.5, Incorrect = 0.
Stacked bars: correct (solid) + half the partially correct share (pale); the bar top is
the half-credit score, with its 95% percentile bootstrap CI (10,000 resamples); brackets give
the CORA gain. CIs on 'correct' are computed and saved in the CSV but not drawn.
Half-credit scores are not binary, so McNemar does not apply: P values
use a paired z-test on per-question score differences (non-inferiority, margin 1 pp, one-sided)
and a Wilcoxon signed-rank test (superiority, two-sided), both Holm-adjusted across the 5 models. Same question matching as the original.
"""
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from matplotlib.patches import Patch
from scipy.stats import norm, wilcoxon

plt.rcParams.update({"font.family": "Inter", "font.size": 12})
OUT = "plots/extended_data/ed_fig1"
M = {"gpt5": "GPT-5", "llama4": "Llama 4", "qwen2.5": "Qwen 2.5", "mistrallarge2": "Mistral Large 2", "gemma3": "Gemma 3"}
BASE, CORA, MUTED = "#37699E", "#B2503F", "#666666"
NI_MARGIN, N_BOOT = 0.01, 10_000
SCORE = {"Correct": 1.0, "Partially correct": 0.5}


def ni_p_paired(b, r, margin=NI_MARGIN):
    d = r - b; se = d.std(ddof=1) / np.sqrt(len(d))
    return 0.0 if se == 0 and d.mean() > -margin else float(norm.sf((d.mean() + margin) / se))


def sup_p(b, r):
    d = r - b
    return 1.0 if not d.any() else float(wilcoxon(r, b, zero_method="wilcox").pvalue)


def holm(p):
    p = np.asarray(p, float); adj = np.empty(len(p)); run = 0.0
    for rank, i in enumerate(np.argsort(p)):
        run = max(run, (len(p) - rank) * p[i]); adj[i] = min(run, 1.0)
    return adj


def boot_ci(x, seed=0):
    x = np.asarray(x, float); idx = np.random.default_rng(seed).integers(0, len(x), (N_BOOT, len(x)))
    lo, hi = np.percentile(x[idx].mean(1), [2.5, 97.5]); return lo * 100, hi * 100


rows, raw = [], {}
for k, name in M.items():
    base = pd.read_csv(f"results/dermatology/{k}/results_{k}_pubmed_base.csv")
    rag = pd.read_csv(f"results/dermatology/{k}/results_{k}_pubmed_rag.csv")
    rag = rag[(rag.answer_source == "agentic_rag") & (rag.retrieval_iterations <= 3)]
    v = {c: d.drop_duplicates("question_id").set_index("question_id").verdict.astype(str).str.strip()
         for c, d in (("base", base), ("rag", rag))}
    ids = v["base"].index.intersection(v["rag"].index).sort_values()
    for c in v:
        s = v[c].loc[ids]
        strict = (s == "Correct").to_numpy(float); half = s.map(SCORE).fillna(0).to_numpy(float)
        raw[(name, c)] = half
        rows.append(dict(model=name, cond=c, n=len(ids), correct=strict.mean() * 100,
                         partial=(s == "Partially correct").mean() * 100, half_credit=half.mean() * 100))
        rows[-1]["correct_lo"], rows[-1]["correct_hi"] = boot_ci(strict)
        rows[-1]["half_lo"], rows[-1]["half_hi"] = boot_ci(half)
R = pd.DataFrame(rows)
P = pd.DataFrame({"model": list(M.values())})
P["p_half_noninferiority"] = holm([ni_p_paired(raw[(m, "base")], raw[(m, "rag")]) for m in M.values()])
P["p_half_superiority"] = holm([sup_p(raw[(m, "base")], raw[(m, "rag")]) for m in M.values()])
R.merge(P, on="model").to_csv(f"{OUT}/ed_fig1a_dermcaseqa_partial_halfcredit_data.csv", index=False)

models = list(M.values())
fig, ax = plt.subplots(figsize=(9, 3.6))
W, GAP = 0.34, 0.06
CI = dict(fmt="none", ecolor="#333333", elinewidth=1.1, capsize=3, zorder=4)
for i, m in enumerate(models):
    rr = {c: R[(R.model == m) & (R.cond == c)].iloc[0] for c in ("base", "rag")}
    for j, (c, col) in enumerate((("base", BASE), ("rag", CORA))):
        r = rr[c]; x = i + (j - 0.5) * (W + GAP)
        ax.bar(x, r.correct, W, color=col, zorder=2)
        ax.bar(x, r.partial / 2, W, bottom=r.correct, color=col, alpha=0.35, zorder=2)
        ax.errorbar(x, r.half_credit, yerr=[[r.half_credit - r.half_lo], [r.half_hi - r.half_credit]], **CI)
        ax.text(x, r.correct - 2, f"{r.correct:.1f}", ha="center", va="top", color="white", fontsize=11, fontweight="bold")
        ax.text(x, r.half_hi + 1.2, f"{r.half_credit:.1f}", ha="center", va="bottom", color="#333333", fontsize=11)
    # gain bracket (exact difference, not difference of rounded values)
    d = rr["rag"].half_credit - rr["base"].half_credit
    y = max(rr["base"].half_hi, rr["rag"].half_hi) + 9.5; h = (W + GAP) / 2
    ax.plot([i - h, i - h, i + h, i + h], [y - 1.2, y, y, y - 1.2], color="#888888", lw=1)
    ax.text(i, y + 0.8, f"{d:+.1f}", ha="center", va="bottom", fontsize=11.5, fontweight="bold", color="#222222")

ax.set_xticks(range(len(models)), models); ax.tick_params(axis="x", length=0)
ax.set_ylabel("Score (%)"); ax.set_ylim(0, 104); ax.set_yticks(range(0, 101, 25))
ax.spines[["top", "right"]].set_visible(False); ax.grid(axis="y", color="#ececec", zorder=0)
h = [Patch(color=BASE), Patch(color=CORA), Patch(color="#777777"), Patch(color="#777777", alpha=0.35)]
ax.legend(h, ["Baseline", "CORA", "Correct (1 point)", "Partially correct (0.5 points)"], ncol=4, frameon=False,
          fontsize=11, loc="lower center", bbox_to_anchor=(0.5, 0.98), handlelength=1.4, columnspacing=1.4)
fig.tight_layout()
for ext in ("pdf", "png", "svg"):
    fig.savefig(f"{OUT}/ed_fig1a_dermcaseqa_partial_halfcredit.{ext}", dpi=300, bbox_inches="tight")
pd.set_option("display.width", 200)
print(R.round(1).to_string()); print(P.to_string())
