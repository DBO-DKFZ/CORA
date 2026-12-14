"""Extended Data figures for the ranking arm: reliance on CORA's top-1 answer.

  ed_ranking_reliance_quadrant   RAIR vs RSR map (as main Fig 3d, MCQ arms)
  ed_ranking_accuracy            per-reader top-1 accuracy and MRR, unaided vs assisted (as main Fig 3a);
                                 P = one-sided Wilcoxon signed-rank (assisted > unaided)
  ed_ranking_reliance_support    RAIR and RSR split by the physician's own citation-support rating
                                 (as main Fig 3e v2)

Top-1 definitions (same as the MCQ arms, not the rank-based RAIR_RR / RSR_RR):
  RAIR = physician's unaided top-1 wrong, CORA right  -> final top-1 == CORA's answer
  RSR  = physician's unaided top-1 right, CORA wrong  -> final top-1 still correct
Support split = any_source_supports (physician rated >= 1 cited source as "Supports").
CIs: reader-clustered bootstrap, 10,000 draws, seed 12345 (as the Fig 3d/3e notebooks).
Cells with < 10 decisions: open marker, no CI (as ED Fig 3e by question type).

Input:  results/<specialty>/reader_study/ranking/<specialty>_ranking_responses.csv (uro, gastro, ophtho)
Output: plots/extended_data/ed_fig7/ed_fig7{a_ranking_accuracy,b_ranking_reliance_quadrant,c_ranking_reliance_support}.{png,pdf}
        (Extended Data Fig 7a-c; were plots/extended_data/ed_ranking_<name>/ until 2026-11-30)

Run from the repo root:  python scripts/reader_study/plot_ranking_reliance.py
"""
import os

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SPECIALTIES = ["urology", "gastroenterology", "ophthalmology"]
OUT = "plots/extended_data"   # one subfolder per figure
N_BOOT, SEED, MIN_DENOM = 10000, 12345, 10
os.makedirs(OUT, exist_ok=True)

mpl.rcParams.update({
    "axes.edgecolor": "#c3c2b7", "axes.labelcolor": "#52514e",
    "axes.spines.right": False, "axes.spines.top": False,
    "font.family": "sans-serif",
    "font.sans-serif": ["Inter", "Helvetica Neue", "Arial", "DejaVu Sans"],
    "font.size": 15, "text.color": "#0b0b0b",
    "xtick.color": "#52514e", "ytick.color": "#0b0b0b",
    "figure.facecolor": "white", "axes.facecolor": "white",
    "figure.dpi": 150, "savefig.dpi": 300, "savefig.bbox": "tight",
    "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
})


# ── Data ─────────────────────────────────────────────────────────────────────────────
def as_bool(s):
    if s.dtype == object:
        return s.astype(str).str.strip().str.lower().eq("true")
    return s.fillna(False).astype(bool)


parts = []
for sp in SPECIALTIES:
    d = pd.read_csv(f"results/{sp}/reader_study/ranking/{sp}_ranking_responses.csv")
    for c in ["answered", "initial_correct", "final_correct", "llm_is_correct",
              "final_eq_llm", "any_source_supports"]:
        d[c] = as_bool(d[c])
    d["pid"] = sp[:4] + ":" + d["pid"].astype(str)
    parts.append(d)
df = pd.concat(parts, ignore_index=True)
df = df[df["answered"]].reset_index(drop=True)

ini = df["initial_correct"].to_numpy(bool)
fin = df["final_correct"].to_numpy(bool)
llm = df["llm_is_correct"].to_numpy(bool)
adopt = df["final_eq_llm"].to_numpy(bool)
sup = df["any_source_supports"].to_numpy(bool)
pid = df["pid"].to_numpy()
qA = (~ini) & llm   # RAIR set
qB = ini & (~llm)   # RSR set
print(f"{len(df)} decisions, {len(np.unique(pid))} physicians; RAIR n={qA.sum()}, RSR n={qB.sum()}")

MASKS = {"all": np.ones(len(df), bool), "none": ~sup, "any": sup}


def rates(rows):
    """RAIR / RSR overall and per support stratum on a set of row indices."""
    out = {}
    for s, m in MASKS.items():
        a = qA[rows] & m[rows]
        b = qB[rows] & m[rows]
        out[("RAIR", s)] = adopt[rows][a].mean() if a.any() else np.nan
        out[("RSR", s)] = fin[rows][b].mean() if b.any() else np.nan
    return out


pids = np.unique(pid)
idx_by_pid = {p: np.where(pid == p)[0] for p in pids}
rng = np.random.default_rng(SEED)
boot = []
for _ in range(N_BOOT):
    draw = rng.choice(pids, size=len(pids), replace=True)
    boot.append(rates(np.concatenate([idx_by_pid[p] for p in draw])))
boot = pd.DataFrame(boot)

stats = {}
for metric, q, num_arr in [("RAIR", qA, adopt), ("RSR", qB, fin)]:
    for s, m in MASKS.items():
        n = int((q & m).sum())
        k = int(num_arr[q & m].sum())
        b = boot[(metric, s)].dropna()
        stats[(metric, s)] = dict(k=k, n=n, est=k / n if n else np.nan,
                                  lo=np.percentile(b, 2.5), hi=np.percentile(b, 97.5))
        st = stats[(metric, s)]
        print(f"  {metric:<4} {s:<4} {k:>2}/{n:<2} = {100 * st['est']:5.1f}%  "
              f"[{100 * st['lo']:5.1f}, {100 * st['hi']:5.1f}]")

INK, MUT, GRID = "#1A1A1A", "#6B6B6B", "#ECECEC"


def save(fig, stem, folder=None):
    """folder = Extended Data figure folder (e.g. ed_fig7); defaults to the stem"""
    folder = folder or stem
    os.makedirs(f"{OUT}/{folder}", exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(f"{OUT}/{folder}/{stem}.{ext}")
    print(f"saved -> {OUT}/{folder}/{stem}.{{png,pdf}}")


# ── Figure 1: reliance quadrant (style copied from fig3_d_reliance_quadrant.ipynb) ───
C_GOOD, C_BAD, C_MEH, C_IND = "#009E73", "#D55E00", "#E69F00", "#6E6E6E"
C_PT = "#0072B2"
rair, rsr = stats[("RAIR", "all")], stats[("RSR", "all")]

fig, ax = plt.subplots(figsize=(7.5, 7.5))
ax.axhspan(0.5, 1, xmin=0.5, xmax=1, color=C_GOOD, alpha=0.10)
ax.axhspan(0.5, 1, xmin=0, xmax=0.5, color=C_BAD, alpha=0.10)
ax.axhspan(0, 0.5, xmin=0.5, xmax=1, color=C_MEH, alpha=0.10)
ax.axvline(0.5, color="#BBBBBB", lw=1, ls="--", zorder=1)
ax.axhline(0.5, color="#BBBBBB", lw=1, ls="--", zorder=1)
for x, y, t, c in [(0.75, 0.955, "Appropriate reliance", C_GOOD),
                   (0.25, 0.955, "Automation bias", C_BAD),
                   (0.75, 0.045, "Under-reliance", C_MEH),
                   (0.25, 0.045, "Indiscriminate", C_IND)]:
    ax.text(x, y, t, ha="center", va="center", fontsize=18, fontweight="bold", color=c, zorder=2)
ax.errorbar(rsr["est"], rair["est"],
            xerr=[[rsr["est"] - rsr["lo"]], [rsr["hi"] - rsr["est"]]],
            yerr=[[rair["est"] - rair["lo"]], [rair["hi"] - rair["est"]]],
            fmt="o", ms=13, color=C_PT, ecolor=C_PT, elinewidth=2.0, capsize=6, capthick=2.0,
            mec="white", mew=2.0, zorder=5)
ax.set_xlim(0, 1); ax.set_ylim(0, 1)
ax.set_xlabel("RSR - resist incorrect advice", fontsize=21, fontweight="600")
ax.set_ylabel("RAIR - adopt correct advice", fontsize=21, fontweight="600")
ticks = np.arange(0, 1.01, 0.25)
ax.set_xticks(ticks); ax.set_xticklabels([f"{t * 100:.0f}%" for t in ticks])
ax.set_yticks(ticks); ax.set_yticklabels([f"{t * 100:.0f}%" for t in ticks])
ax.tick_params(labelsize=17)
ax.set_aspect("equal")
save(fig, "ed_fig7b_ranking_reliance_quadrant", "ed_fig7")
plt.close(fig)

# ── Figure 2: RAIR / RSR by own support rating (style copied from Fig 3e v2 / ED Fig 3e) ─
C_UNSUP, C_SUP, C_LINK = "#5f93cc", "#1f3f73", "#c3c2b7"   # sky_navy, as in Fig 3c / 3e
PANELS = [("RAIR", "adopt correct advice", "switched\nto CORA"),
          ("RSR", "resist incorrect advice", "kept own\nanswer")]
XTICKS = ["Physician rated\nno source\nas supporting", "Physician rated\n≥ 1 source\nas supporting"]
STRATA = ["none", "any"]

fig, axes = plt.subplots(1, 2, figsize=(11.5, 6.4), sharey=True)
x = np.arange(2)
gcol = [C_UNSUP, C_SUP]
for ax, (metric, desc, count_txt) in zip(axes, PANELS):
    cells = [stats[(metric, s)] for s in STRATA]
    ys = [100 * c["est"] for c in cells]
    ax.grid(axis="y", color=GRID, lw=0.9, zorder=0); ax.set_axisbelow(True)
    ax.plot(x, ys, color=C_LINK, lw=1.2, zorder=3, solid_capstyle="round")   # thinner link, as Fig 3e
    for xi, c in enumerate(cells):
        col, yi = gcol[xi], ys[xi]
        if c["n"] < MIN_DENOM:   # small cell -> open marker, no CI
            ax.plot(xi, yi, "o", ms=11, mfc="white", mec=col, mew=2.2, zorder=5)
        else:
            ax.errorbar(xi, yi, yerr=[[yi - 100 * c["lo"]], [100 * c["hi"] - yi]], fmt="o",
                        ms=11, color=col, ecolor=col, elinewidth=2.0, capsize=6,
                        capthick=2.0, zorder=5, mec="white", mew=1.7)
        dx, ha = (-14, "right") if xi == 0 else (14, "left")
        if yi < 15:
            (py, pva), (ny, nva) = (26, "bottom"), (8, "bottom")
        elif yi > 92:
            (py, pva), (ny, nva) = (0, "center"), (-16, "top")
        else:
            (py, pva), (ny, nva) = (9, "bottom"), (-11, "top")
        ax.annotate(f"{yi:.1f}%", (xi, yi), textcoords="offset points", xytext=(dx, py),
                    ha=ha, va=pva, fontsize=18, color=col, fontweight="600")
        ax.annotate(f"{c['k']}/{c['n']}\n{count_txt}", (xi, yi), textcoords="offset points",
                    xytext=(dx, ny), ha=ha, va=nva, fontsize=12, color=MUT,
                    multialignment="right" if ha == "right" else "left", linespacing=1.1)
    ax.text(0.5, 1.03, f"{metric} - {desc}", transform=ax.transAxes, ha="center",
            va="bottom", fontsize=21, fontweight="600", color=INK)
    ax.set_xlim(-0.8, 1.8); ax.set_xticks(x)
    ax.set_xticklabels(XTICKS, fontsize=14, color=INK)   # black + regular, same as y ticks (as Fig 3e)
axes[0].set_ylim(0, 105); axes[0].set_yticks(range(0, 101, 25))
axes[0].set_yticklabels([f"{v}%" for v in range(0, 101, 25)], fontsize=14, color=INK)
axes[0].set_ylabel("Appropriate-reliance rate", fontsize=16, fontweight="600")
fig.subplots_adjust(top=0.88, bottom=0.20, wspace=0.08)
save(fig, "ed_fig7c_ranking_reliance_support", "ed_fig7")
plt.close(fig)


# ── Figure 3: per-reader top-1 accuracy and MRR, unaided vs assisted (style copied from Fig 3a) ─
from matplotlib.lines import Line2D
from scipy import stats as sps

df["rr0"] = 1 / df["initial_rank_correct"]
df["rr1"] = 1 / df["final_rank_correct"]
per = df.groupby("pid").agg(top1_pre=("initial_correct", "mean"), top1_post=("final_correct", "mean"),
                            mrr_pre=("rr0", "mean"), mrr_post=("rr1", "mean"))

PRE_COL, POST_COL = "#3b6ea5", "#c65b3c"                  # slate / terracotta, as Fig 3a
LINE_UP, LINE_DOWN, LINE_SAME = "#5FAD6F", "#D05A5A", "#D3D3D3"
PANELS3 = [("top1", "Top-1 accuracy", lambda y, _: f"{y:.0%}", "{:.1%}"),
           ("mrr", "Mean reciprocal rank", lambda y, _: f"{y:.2f}", "{:.3f}")]

fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.8))
jit = np.random.default_rng(42)
j_pre, j_post = jit.uniform(-0.11, 0.11, len(per)), jit.uniform(-0.11, 0.11, len(per))
for ax, (key, ylab, fmt, mfmt) in zip(axes, PANELS3):
    pre, post = per[f"{key}_pre"].to_numpy(), per[f"{key}_post"].to_numpy()
    # Round the per-reader differences: float noise (e.g. 0.7 - 0.6 != 0.1) splits tied
    # differences and moves the top-1 P from .105 to .18.
    # One-sided (assisted > unaided), as the preregistered primary test.
    p = sps.wilcoxon(np.round(post - pre, 10), alternative="greater").pvalue
    # 3 decimals near the cutoff, so 0.053 does not print as "P = 0.05"
    p_str = (f"P = {p:.3f}" if round(p, 2) == 0.05 else f"P = {p:.2f}") if p >= 0.001 else "P < 0.001"
    rb = np.random.default_rng(SEED)
    bm = np.array([[pre[i].mean(), post[i].mean()] for i in
                   (rb.integers(0, len(pre), len(pre)) for _ in range(N_BOOT))])
    lo, hi = np.percentile(bm, [2.5, 97.5], axis=0)
    print(f"{key}: unaided {pre.mean():.3f} [{lo[0]:.3f}, {hi[0]:.3f}] -> assisted {post.mean():.3f} "
          f"[{lo[1]:.3f}, {hi[1]:.3f}]; Wilcoxon one-sided P = {p:.3f}; "
          f"improved {(post > pre).sum()}, declined {(post < pre).sum()}, same {(post == pre).sum()}")

    bp = ax.boxplot([pre, post], positions=[1, 2], widths=0.35, patch_artist=True,
                    medianprops=dict(linewidth=2.2), whiskerprops=dict(linewidth=1.8),
                    capprops=dict(linewidth=1.8), flierprops=dict(marker="none"),
                    boxprops=dict(linewidth=2.2), zorder=3)
    for i, col in enumerate([PRE_COL, POST_COL]):
        bp["boxes"][i].set_facecolor("none"); bp["boxes"][i].set_edgecolor(col)
        bp["medians"][i].set_color(col)
        for el in ("whiskers", "caps"):
            for k in (2 * i, 2 * i + 1):
                bp[el][k].set_color(col)
    for i in range(len(pre)):
        dy = post[i] - pre[i]
        lc = LINE_UP if dy > 0 else (LINE_DOWN if dy < 0 else LINE_SAME)
        ax.plot([1 + j_pre[i], 2 + j_post[i]], [pre[i], post[i]], color=lc, alpha=0.28, lw=0.9, zorder=2)
    ax.scatter(1 + j_pre, pre, color=PRE_COL, s=28, zorder=4, edgecolors="white", linewidths=0.6, alpha=0.9)
    ax.scatter(2 + j_post, post, color=POST_COL, s=28, zorder=4, edgecolors="white", linewidths=0.6, alpha=0.9)

    y_lo = min(pre.min(), post.min()) - 0.03
    y_top = 1.02
    ax.set_xlim(0.5, 2.5); ax.set_ylim(y_lo, 1.05)
    ax.set_xticks([1, 2]); ax.set_xticklabels(["Unaided", "LLM-assisted"], fontsize=16)
    ax.set_ylabel(ylab, fontsize=16)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(fmt))
    ax.tick_params(axis="both", length=3, width=0.8)
    ax.plot([1, 1, 2, 2], [y_top - 0.012, y_top, y_top, y_top - 0.012], color="#555555", lw=1.2,
            solid_joinstyle="miter", clip_on=False, zorder=5)
    ax.text(1.5, y_top + 0.004, p_str, ha="center", va="bottom", fontsize=12, color="#444444")
    for x, vals, col in [(1, pre, PRE_COL), (2, post, POST_COL)]:
        ax.text(x + 0.22, vals.mean(), f"  μ={mfmt.format(vals.mean())}", va="center",
                fontsize=11.5, color=col, fontweight="bold")
axes[1].legend(handles=[Line2D([0], [0], color=c, alpha=0.7, lw=1.4, label=l) for c, l in
                        [(LINE_UP, "Improved"), (LINE_DOWN, "Declined"), (LINE_SAME, "No change")]],
               fontsize=12, frameon=False, loc="lower right", handlelength=1.6)
fig.tight_layout(w_pad=3)
save(fig, "ed_fig7a_ranking_accuracy", "ed_fig7")
plt.close(fig)
