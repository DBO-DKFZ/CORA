"""Reviewer 2 pt 3 / Extended Data: DermCaseQA judge verdicts, no retrieval vs CORA.

Stacked bars: correct (solid) + partially correct (pale). 95% percentile bootstrap CIs
(10,000 resamples) on both levels: 'correct' and 'correct + partially correct'.
P values: same test as the main DermCaseQA figure (llm_accuracy.ipynb): one-sided
McNemar-based non-inferiority test, margin 1 pp, Holm-adjusted across the 5 models,
run separately for the strict and the lenient score. Same question matching as the
notebook: CORA rows with answer_source == agentic_rag and <= 3 retrieval rounds.
"""
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from scipy.stats import norm, binom

plt.rcParams.update({"font.family": "Inter", "font.size": 10})
OUT = "plots/extended_data/ed_fig1"
M = {"gpt5": "GPT-5", "llama4": "Llama 4", "qwen2.5": "Qwen 2.5", "mistrallarge2": "Mistral Large 2", "gemma3": "Gemma 3"}
BASE, CORA, TEXT, MUTED = "#37699E", "#B2503F", "#222222", "#666666"
NI_MARGIN, N_BOOT = 0.01, 10_000


def ni_p(b, r, margin=NI_MARGIN):          # copied from llm_accuracy.ipynb
    n = len(b); bo = int(((b == 1) & (r == 0)).sum()); ro = int(((b == 0) & (r == 1)).sum())
    d = (ro - bo) / n; var = (bo + ro - (ro - bo) ** 2 / n) / n ** 2
    if var <= 0: return 0.0 if d > -margin else 1.0
    return float(norm.sf((d + margin) / np.sqrt(var)))


def mcnemar_p(b, r):                        # two-sided exact, for the printout only
    bo = int(((b == 1) & (r == 0)).sum()); ro = int(((b == 0) & (r == 1)).sum()); k = bo + ro
    return 1.0 if k == 0 else float(min(1, 2 * min(binom.cdf(ro, k, .5), binom.sf(ro - 1, k, .5))))


def holm(p):
    p = np.asarray(p, float); adj = np.empty(len(p)); run = 0.0
    for rank, i in enumerate(np.argsort(p)):
        run = max(run, (len(p) - rank) * p[i]); adj[i] = min(run, 1.0)
    return adj


def boot_ci(x, seed=0):
    x = np.asarray(x, float); idx = np.random.default_rng(seed).integers(0, len(x), (N_BOOT, len(x)))
    lo, hi = np.percentile(x[idx].mean(1), [2.5, 97.5]); return lo * 100, hi * 100


def fmt_p(p): return "P < 0.001" if p < 0.001 else f"P = {p:.3f}"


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
        strict = (s == "Correct").to_numpy(int); lenient = s.isin(["Correct", "Partially correct"]).to_numpy(int)
        raw[(name, c)] = (strict, lenient)
        rows.append(dict(model=name, cond=c, n=len(ids), correct=strict.mean() * 100,
                         partial=(s == "Partially correct").mean() * 100, lenient=lenient.mean() * 100))
        rows[-1]["correct_lo"], rows[-1]["correct_hi"] = boot_ci(strict)
        rows[-1]["lenient_lo"], rows[-1]["lenient_hi"] = boot_ci(lenient)
R = pd.DataFrame(rows)

P = pd.DataFrame({"model": list(M.values())})
for j, lab in ((0, "strict"), (1, "lenient")):
    P[f"p_{lab}"] = holm([ni_p(raw[(m, "base")][j], raw[(m, "rag")][j]) for m in M.values()])
    P[f"p_{lab}_superiority"] = holm([mcnemar_p(raw[(m, "base")][j], raw[(m, "rag")][j]) for m in M.values()])
R.merge(P, on="model").to_csv(f"{OUT}/not_in_paper/dermcaseqa_partial_correct_data.csv", index=False)

# ---------------------------------------------------------------- plot
# Kept light: correct-only P values are in the main figure, so only the lenient P is shown;
# numbers only on the solid (correct) part; colour legend split into condition + verdict.
fig, ax = plt.subplots(figsize=(8, 4))
W, GAP = 0.34, 0.06
CI = dict(fmt="none", ecolor="#333333", elinewidth=1, capsize=2.5, zorder=4)
for i, name in enumerate(M.values()):
    tops = []
    for j, (c, col) in enumerate((("base", BASE), ("rag", CORA))):
        r = R[(R.model == name) & (R.cond == c)].iloc[0]
        x = i + (j - 0.5) * (W + GAP)
        ax.bar(x, r.correct, W, color=col, zorder=2)
        ax.bar(x, r.partial, W, bottom=r.correct, color=col, alpha=0.3, zorder=2)
        ax.errorbar(x, r.correct, yerr=[[r.correct - r.correct_lo], [r.correct_hi - r.correct]], **CI)
        ax.errorbar(x, r.lenient, yerr=[[r.lenient - r.lenient_lo], [r.lenient_hi - r.lenient]], **CI)
        ax.text(x, 4, f"{r.correct:.1f}", ha="center", va="bottom", color="white", fontsize=8.5, fontweight="bold")
        ax.text(x, r.lenient_hi + 1.5, f"{r.lenient:.1f}", ha="center", va="bottom", color=MUTED, fontsize=8)
        tops.append(r.lenient_hi)

ax.set_xticks(range(len(M)), M.values())
ax.tick_params(axis="x", length=0)
ax.set_ylabel("Answers (%)")
ax.set_ylim(0, 102); ax.set_yticks(range(0, 101, 20))
ax.spines[["top", "right"]].set_visible(False)
ax.grid(axis="y", color="#ececec", zorder=0)
# Correct / partially correct swatches show both bar colours (blue + red), solid vs pale
from matplotlib.legend_handler import HandlerTuple
pc = lambda col, a=1.0: Patch(facecolor=col, alpha=a, edgecolor="none")
ax.legend([pc(BASE), pc(CORA), (pc(BASE), pc(CORA)), (pc(BASE, 0.3), pc(CORA, 0.3))],
          ["Baseline", "CORA", "Correct", "Partially correct"],
          handler_map={tuple: HandlerTuple(ndivide=None, pad=0)},
          ncol=4, frameon=False, fontsize=8.5, loc="lower center", bbox_to_anchor=(0.5, 1.0),
          handlelength=1.6, columnspacing=1.6)
fig.tight_layout()
for ext in ("pdf", "png", "svg"):
    fig.savefig(f"{OUT}/not_in_paper/dermcaseqa_partial_correct.{ext}", dpi=300, bbox_inches="tight")
pd.set_option("display.width", 200)
print(R.round(1).to_string()); print(P.to_string())
