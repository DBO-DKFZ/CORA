"""
Extended Data figures for the reader study.

Produces four multi-panel figures intended for the Extended Data / Supplementary
section of the manuscript, plus a companion stats text file with the numbers
behind every panel (so captions can be written without re-deriving anything).

  ED Fig 1  physician performance stratified by experience
  ED Fig 2  performance stratified by question characteristics
  ED Fig 3  reliance on the AI: appropriate vs. inappropriate
  ED Fig 4  per-physician forest plot of the AI-assistance effect

All confidence intervals are cluster (physician-level) percentile bootstraps
unless stated otherwise: physicians are resampled with replacement and all of a
resampled physician's responses travel together, which respects the fact that
each physician answers 16 questions.

Inputs
------
results/dermatology/reader_study/responses.csv      one row per physician x question
results/dermatology/reader_study/source_ratings.csv one row per physician x question x citation

Usage
-----
  python scripts/reader_study/plot_extended_data.py
  python scripts/reader_study/plot_extended_data.py --only 1 3
"""

import argparse
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

# ── Palette ────────────────────────────────────────────────────────────────
# Ordinal blue pair for pre-AI -> post-AI (same entity, two time points).
# Validated: monotone lightness, dL 0.44, single hue. The light step sits at
# 2.06:1 on the surface, so every bar drawn in it carries a printed value.
PRE = "#86b6ef"
POST = "#0d366b"
# Diverging pair for beneficial vs. harmful change (deutan dE 11.6, tritan 29.9).
GOOD = "#12946a"
BAD = "#B22222"
# Categorical set where a third/fourth identity is needed (all-pairs validated).
CAT = ["#3987e5", "#B22222", "#0b7d55", "#7a4fbf"]
# Experience is an *ordered* variable, so it gets the ordinal blue ramp rather
# than categorical hues (validated: monotone L, all adjacent dL >= 0.06, one hue).
EXP_RAMP = ["#bad4f6", "#86b6ef", "#3987e5", "#256abf", "#0d366b"]

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
GRID = "#d8d7d3"
NEUTRAL = "#b9b8b4"

BOOT_N = 5000
SEED = 42

mpl.rcParams.update({
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 8,
    "axes.labelsize": 8,
    "axes.titlesize": 9,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 7.5,
    "axes.edgecolor": GRID,
    "axes.linewidth": 0.7,
    "xtick.color": INK_2,
    "ytick.color": INK_2,
    "text.color": INK,
    "axes.labelcolor": INK,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

EXP_ORDER = ["Resident", "< 1 year", "1-3 years", "4-9 years", "10+ years"]
# Five strata do not fit as full labels on the narrow ED Fig 1 panels.
EXP_SHORT = {"Resident": "Resident", "< 1 year": "<1 y", "1-3 years": "1-3 y",
             "4-9 years": "4-9 y", "10+ years": "10+ y"}
QTYPE_ORDER = ["diagnosis", "treatment", "mechanism", "prognosis", "epidemiology"]
PREV_ORDER = ["common", "moderate", "rare"]
STRUCT_ORDER = ["vignette", "short_stem"]
STRUCT_LABEL = {"vignette": "Clinical vignette", "short_stem": "Short stem"}


# ── Stats helpers ──────────────────────────────────────────────────────────

def experience_stratum(row) -> str:
    """Collapse role + years into one ordered training/experience variable.

    Residents are kept apart from board-certified dermatologists rather than
    folded into a years bin: they are categorically in training and their
    years-of-experience field is not collected. The years bins are exactly the
    four options offered in the survey ('< 1 year', '1-3 years', '4-9 years',
    '10+ years') and are not collapsed, so '< 1 year' is a two-physician
    stratum whose interval is correspondingly wide.
    """
    if row["role"] != "Dermatologist":
        return "Resident"
    y = row["years_experience"]
    if pd.isna(y):
        return "Resident"
    return y if y in EXP_ORDER else "10+ years"


def _as_cols(df: pd.DataFrame) -> dict:
    """Numeric/boolean columns as a plain {name: ndarray} mapping.

    Statistics are written against this mapping rather than a DataFrame so a
    bootstrap resample is one fancy-index per column instead of a concat.
    """
    return {c: df[c].to_numpy() for c in df.columns
            if df[c].dtype == bool or np.issubdtype(df[c].dtype, np.number)}


def cluster_boot(df: pd.DataFrame, stat_fn, n: int = BOOT_N, seed: int = SEED):
    """Percentile CI for stat_fn, resampling whole physicians.

    `stat_fn` receives a {column: ndarray} mapping (see `_as_cols`), so all of a
    resampled physician's 16 responses travel together. Returns (point, lo, hi).
    Resamples where the statistic is undefined (empty denominator) are dropped.
    """
    cols = _as_cols(df)
    point = stat_fn(cols)
    if len(df) == 0:
        return np.nan, np.nan, np.nan
    codes, _ = pd.factorize(df["pid"].to_numpy())
    order = np.argsort(codes, kind="stable")
    starts = np.searchsorted(codes[order], np.arange(codes.max() + 1))
    idx_by_pid = np.split(order, starts[1:])
    k = len(idx_by_pid)
    rng = np.random.default_rng(seed)
    vals = np.empty(n)
    vals[:] = np.nan
    for i in range(n):
        draw = rng.integers(0, k, size=k)
        sel = np.concatenate([idx_by_pid[j] for j in draw])
        v = stat_fn({c: a[sel] for c, a in cols.items()})
        if v is not None and np.isfinite(v):
            vals[i] = v
    vals = vals[np.isfinite(vals)]
    if not vals.size:
        return point, np.nan, np.nan
    return point, float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def rate(cols, col):
    a = cols[col]
    return float(a.mean()) if a.size else np.nan


def gain(cols):
    if not cols["final_correct"].size:
        return np.nan
    return float(cols["final_correct"].mean() - cols["initial_correct"].mean())


def wilson(k, nobs, z=1.96):
    """Wilson score interval - used only where the unit is genuinely independent."""
    if nobs == 0:
        return np.nan, np.nan
    p = k / nobs
    d = 1 + z**2 / nobs
    c = p + z**2 / (2 * nobs)
    h = z * np.sqrt(p * (1 - p) / nobs + z**2 / (4 * nobs**2))
    return (c - h) / d, (c + h) / d


# ── Drawing helpers ────────────────────────────────────────────────────────

def style(ax, ylabel=None, ymax=1.0, pct=True, grid_axis="y"):
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.spines["left"].set_color(GRID)
    ax.spines["bottom"].set_color(GRID)
    ax.grid(axis=grid_axis, color=GRID, lw=0.5, alpha=0.8, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    if ylabel:
        ax.set_ylabel(ylabel)
    if pct and grid_axis == "y":
        ax.set_ylim(0, ymax)
        ax.yaxis.set_major_formatter(mpl.ticker.FuncFormatter(lambda v, _: f"{v*100:.0f}"))


def panel_tag(ax, letter, dx=-0.13, dy=1.06):
    ax.text(dx, dy, letter, transform=ax.transAxes, fontsize=11, fontweight="bold",
            va="top", ha="left", color=INK)


def bars_with_ci(ax, x, vals, los, his, color, width, labels=True, fmt="{:.0%}",
                 label_dy=0.012, zorder=3, edge=True, label_ha="center", label_dx=0.0):
    """Thin bars with a 2px surface gap and an error bar in ink, not in hue.

    `label_ha`/`label_dx` push the two members of a tight pair apart when their
    values are close enough that centred labels would collide.
    """
    ax.bar(x, vals, width=width, color=color, zorder=zorder,
           edgecolor=SURFACE if edge else "none", linewidth=1.0)
    ax.errorbar(x, vals, yerr=[np.array(vals) - np.array(los), np.array(his) - np.array(vals)],
                fmt="none", ecolor=INK_2, elinewidth=0.9, capsize=2.2, capthick=0.9,
                zorder=zorder + 1)
    if labels:
        for xi, v, h in zip(x, vals, his):
            ax.text(xi + label_dx, h + label_dy, fmt.format(v), ha=label_ha, va="bottom",
                    fontsize=6.8, color=INK_2, zorder=zorder + 2)


def save(fig, out_stem: Path):
    out_stem.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(f"{out_stem}.{ext}", dpi=400, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {out_stem}.pdf / .png")


# ═══════════════════════════════════════════════════════════════════════════
# ED Fig 1 - performance stratified by experience
# ═══════════════════════════════════════════════════════════════════════════

def fig1_experience(df: pd.DataFrame, out: Path, rep):
    strata = [s for s in EXP_ORDER if (df.stratum == s).any()]
    sub = {s: df[df.stratum == s] for s in strata}
    npid = {s: sub[s].pid.nunique() for s in strata}
    nobs = {s: len(sub[s]) for s in strata}

    fig = plt.figure(figsize=(7.2, 5.6))
    gs = fig.add_gridspec(2, 2, hspace=0.55, wspace=0.30)
    x = np.arange(len(strata))
    w = 0.34

    # (a) pre-AI vs post-AI accuracy ---------------------------------------
    ax = fig.add_subplot(gs[0, 0])
    pre = [cluster_boot(sub[s], lambda d: rate(d, "initial_correct")) for s in strata]
    post = [cluster_boot(sub[s], lambda d: rate(d, "final_correct")) for s in strata]
    bars_with_ci(ax, x - w / 2, [p[0] for p in pre], [p[1] for p in pre], [p[2] for p in pre],
                 PRE, w)
    bars_with_ci(ax, x + w / 2, [p[0] for p in post], [p[1] for p in post], [p[2] for p in post],
                 POST, w)
    style(ax, "Accuracy (%)", ymax=1.12)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{EXP_SHORT[s]}\n(n={npid[s]})" for s in strata])
    ax.set_title("Accuracy before and after AI assistance", loc="left", pad=16)
    ax.legend(handles=[mpl.patches.Patch(fc=PRE, ec=SURFACE, label="Pre-AI (unaided)"),
                       mpl.patches.Patch(fc=POST, ec=SURFACE, label="Post-AI (assisted)")],
              frameon=False, ncols=2, loc="upper left", bbox_to_anchor=(0, 1.14),
              handlelength=1.1, columnspacing=1.2)
    panel_tag(ax, "a")
    rep.append("ED1a  accuracy by experience (pre / post, cluster-bootstrap 95% CI)")
    for s, p, q in zip(strata, pre, post):
        rep.append(f"      {s:<12} n_pid={npid[s]:>2} n_obs={nobs[s]:>3}  "
                   f"pre {p[0]:.3f} [{p[1]:.3f}, {p[2]:.3f}]   post {q[0]:.3f} [{q[1]:.3f}, {q[2]:.3f}]")

    # (b) gain -------------------------------------------------------------
    ax = fig.add_subplot(gs[0, 1])
    g = [cluster_boot(sub[s], gain) for s in strata]
    ax.axhline(0, color=INK_2, lw=0.8, zorder=2)
    cols = [GOOD if v[0] >= 0 else BAD for v in g]
    ax.bar(x, [v[0] for v in g], width=0.46, color=cols, edgecolor=SURFACE, lw=1.0, zorder=3)
    ax.errorbar(x, [v[0] for v in g],
                yerr=[[v[0] - v[1] for v in g], [v[2] - v[0] for v in g]],
                fmt="none", ecolor=INK_2, elinewidth=0.9, capsize=2.2, capthick=0.9, zorder=4)
    for xi, v in zip(x, g):
        ax.text(xi, v[2] + 0.006, f"{v[0]*100:+.1f}", ha="center", va="bottom",
                fontsize=6.8, color=INK_2)
    style(ax, "Change in accuracy (pp)", pct=False)
    lim = max(abs(min(v[1] for v in g)), max(v[2] for v in g)) * 1.30
    ax.set_ylim(min(-0.02, -lim * 0.35), lim)
    ax.yaxis.set_major_formatter(mpl.ticker.FuncFormatter(lambda v, _: f"{v*100:.0f}"))
    ax.set_xticks(x)
    ax.set_xticklabels([EXP_SHORT[s] for s in strata])
    ax.set_title("AI-assistance effect (post - pre)", loc="left", pad=16)
    panel_tag(ax, "b")
    rep.append("ED1b  accuracy gain by experience")
    for s, v in zip(strata, g):
        rep.append(f"      {s:<12} {v[0]*100:+.2f} pp [{v[1]*100:+.2f}, {v[2]*100:+.2f}]")

    # (c) per-physician paired slopes --------------------------------------
    ax = fig.add_subplot(gs[1, 0])
    per = (df.groupby(["pid", "stratum"])[["initial_correct", "final_correct"]]
             .mean().reset_index())
    xpos = {s: i for i, s in enumerate(strata)}
    rng = np.random.default_rng(SEED)
    for _, r in per.iterrows():
        base = xpos[r.stratum]
        jit = rng.uniform(-0.10, 0.10)
        col = GOOD if r.final_correct > r.initial_correct else (BAD if r.final_correct < r.initial_correct else NEUTRAL)
        ax.plot([base - 0.17 + jit, base + 0.17 + jit], [r.initial_correct, r.final_correct],
                color=col, lw=0.8, alpha=0.55, zorder=2, solid_capstyle="round")
        ax.plot([base - 0.17 + jit], [r.initial_correct], "o", ms=2.6, mfc=col, mec=SURFACE,
                mew=0.5, zorder=3)
        ax.plot([base + 0.17 + jit], [r.final_correct], "o", ms=2.6, mfc=col, mec=SURFACE,
                mew=0.5, zorder=3)
    for s in strata:
        m0 = per.loc[per.stratum == s, "initial_correct"].mean()
        m1 = per.loc[per.stratum == s, "final_correct"].mean()
        b = xpos[s]
        ax.plot([b - 0.17, b + 0.17], [m0, m1], color=INK, lw=2.0, zorder=5,
                solid_capstyle="round")
        ax.plot([b - 0.17, b + 0.17], [m0, m1], color=SURFACE, lw=3.4, zorder=4,
                solid_capstyle="round")
    style(ax, "Per-physician accuracy (%)", ymax=1.05)
    ax.set_xticks(list(xpos.values()))
    ax.set_xticklabels([EXP_SHORT[s] for s in strata])
    ax.set_xlim(-0.55, len(strata) - 0.45)
    ax.set_title("Individual trajectories (pre -> post)", loc="left", pad=16)
    ax.legend(handles=[Line2D([], [], color=GOOD, lw=1.4, label="Improved"),
                       Line2D([], [], color=BAD, lw=1.4, label="Worsened"),
                       Line2D([], [], color=NEUTRAL, lw=1.4, label="Unchanged"),
                       Line2D([], [], color=INK, lw=2.0, label="Stratum mean")],
              frameon=False, ncols=2, loc="lower left", bbox_to_anchor=(0.005, 0.005),
              handlelength=1.1, columnspacing=1.0, labelspacing=0.25)
    panel_tag(ax, "c")
    imp = (per.final_correct > per.initial_correct).sum()
    wor = (per.final_correct < per.initial_correct).sum()
    rep.append(f"ED1c  physicians improved {imp}/{len(per)}, worsened {wor}/{len(per)}, "
               f"unchanged {len(per)-imp-wor}/{len(per)}")

    # (d) beneficial vs harmful changes ------------------------------------
    ax = fig.add_subplot(gs[1, 1])
    df = df.copy()
    df["beneficial"] = (~df.initial_correct) & df.final_correct
    df["harmful"] = df.initial_correct & (~df.final_correct)
    ben = [cluster_boot(sub[s].assign(b=(~sub[s].initial_correct) & sub[s].final_correct),
                        lambda d: rate(d, "b")) for s in strata]
    har = [cluster_boot(sub[s].assign(h=sub[s].initial_correct & (~sub[s].final_correct)),
                        lambda d: rate(d, "h")) for s in strata]
    bars_with_ci(ax, x - w / 2, [v[0] for v in ben], [v[1] for v in ben], [v[2] for v in ben],
                 GOOD, w, fmt="{:.1%}")
    bars_with_ci(ax, x + w / 2, [v[0] for v in har], [v[1] for v in har], [v[2] for v in har],
                 BAD, w, fmt="{:.1%}")
    style(ax, "Share of all responses (%)", ymax=max(v[2] for v in ben) * 1.45)
    ax.set_xticks(x)
    ax.set_xticklabels([EXP_SHORT[s] for s in strata])
    ax.set_title("Beneficial vs. harmful answer changes", loc="left", pad=16)
    ax.legend(handles=[mpl.patches.Patch(fc=GOOD, ec=SURFACE, label="Wrong -> correct"),
                       mpl.patches.Patch(fc=BAD, ec=SURFACE, label="Correct -> wrong")],
              frameon=False, ncols=2, loc="upper left", bbox_to_anchor=(0, 1.14),
              handlelength=1.1, columnspacing=1.2)
    panel_tag(ax, "d")
    rep.append("ED1d  beneficial / harmful change rates by experience")
    for s, b, h in zip(strata, ben, har):
        rep.append(f"      {s:<12} beneficial {b[0]:.3f} [{b[1]:.3f}, {b[2]:.3f}]   "
                   f"harmful {h[0]:.3f} [{h[1]:.3f}, {h[2]:.3f}]")

    save(fig, out / "ed_fig1_performance_by_experience")


# ═══════════════════════════════════════════════════════════════════════════
# ED Fig 2 - performance stratified by question characteristics
# ═══════════════════════════════════════════════════════════════════════════

def _strat_panel(ax, df, col, order, labels, title, rep, tag, min_n=25):
    """Horizontal grouped bars: category names are long, so they go on the y axis
    where they never collide, and the value label sits past the interval cap."""
    keep = [c for c in order if (df[col] == c).sum() >= min_n]
    dropped = [(c, int((df[col] == c).sum())) for c in order if c not in keep]
    y = np.arange(len(keep))[::-1]
    h = 0.34
    pre, post, llm = [], [], []
    for c in keep:
        d = df[df[col] == c]
        pre.append(cluster_boot(d, lambda z: rate(z, "initial_correct")))
        post.append(cluster_boot(d, lambda z: rate(z, "final_correct")))
        q = d.drop_duplicates("question_id")
        llm.append(float(q.llm_is_correct.mean()))

    for offs, vals, col_ in ((h / 2, pre, PRE), (-h / 2, post, POST)):
        yy = y + offs
        ax.barh(yy, [v[0] for v in vals], height=h, color=col_, edgecolor=SURFACE,
                linewidth=1.0, zorder=3)
        ax.errorbar([v[0] for v in vals], yy,
                    xerr=[[v[0] - v[1] for v in vals], [v[2] - v[0] for v in vals]],
                    fmt="none", ecolor=INK_2, elinewidth=0.9, capsize=2.0, capthick=0.9,
                    zorder=4)
        # Values live in a fixed column past the plotting area, so they can never
        # collide with a bar's interval cap or with the AI-alone marker.
        for yi, v in zip(yy, vals):
            ax.text(1.055, yi, f"{v[0]:.0%}", va="center", ha="left",
                    fontsize=6.6, color=INK_2, zorder=6)
    for yi, v in zip(y, llm):
        ax.plot([v, v], [yi - h, yi + h], color=INK, lw=1.4, ls=(0, (2.5, 1.6)), zorder=7)

    ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="x", color=GRID, lw=0.5, alpha=0.8, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    ax.set_xlim(0, 1.18)
    ax.set_ylim(-0.7, len(keep) - 0.3)
    ax.xaxis.set_major_formatter(mpl.ticker.FuncFormatter(lambda v, _: f"{v*100:.0f}"))
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xlabel("Accuracy (%)")
    ax.set_yticks(y)
    ax.set_yticklabels([f"{labels.get(c, c)}  (n={int((df[col]==c).sum())})" for c in keep])
    ax.set_title(title, loc="left", pad=14)
    panel_tag(ax, tag, dx=-0.42, dy=1.10)
    rep.append(f"ED2{tag}  by {col} (pre / post / AI-alone)")
    for c, a, b, l in zip(keep, pre, post, llm):
        n = int((df[col] == c).sum())
        rep.append(f"      {str(c):<22} n={n:>3}  pre {a[0]:.3f} [{a[1]:.3f}, {a[2]:.3f}]  "
                   f"post {b[0]:.3f} [{b[1]:.3f}, {b[2]:.3f}]  AI {l:.3f}")
    if dropped:
        rep.append(f"      not shown (n < {min_n}): " + ", ".join(f"{c} (n={n})" for c, n in dropped))
    return dropped


def fig2_question_characteristics(df: pd.DataFrame, out: Path, rep):
    cats_all = df.disease_category.value_counts().index.tolist()
    cats = [c for c in cats_all if (df.disease_category == c).sum() >= 25]
    # Row heights track the number of categories so bar thickness is constant.
    fig = plt.figure(figsize=(7.2, 6.4))
    gs = fig.add_gridspec(2, 2, hspace=0.42, wspace=0.78,
                          height_ratios=[5, max(len(cats), 3)])

    dropped = []
    ax = fig.add_subplot(gs[0, 0])
    dropped += _strat_panel(ax, df, "question_type", QTYPE_ORDER,
                            {c: c.capitalize() for c in QTYPE_ORDER},
                            "By question type", rep, "a")
    ax.legend(handles=[mpl.patches.Patch(fc=PRE, ec=SURFACE, label="Pre-AI"),
                       mpl.patches.Patch(fc=POST, ec=SURFACE, label="Post-AI"),
                       Line2D([], [], color=INK, lw=1.4, ls=(0, (2.5, 1.6)), label="AI alone")],
              frameon=False, ncols=3, loc="lower left", bbox_to_anchor=(-0.42, 1.14),
              handlelength=1.3, columnspacing=1.4)

    ax = fig.add_subplot(gs[0, 1])
    dropped += _strat_panel(ax, df, "question_structure", STRUCT_ORDER, STRUCT_LABEL,
                            "By question format", rep, "b")

    ax = fig.add_subplot(gs[1, 0])
    dropped += _strat_panel(ax, df, "disease_category", cats_all, {c: c for c in cats_all},
                            "By disease category", rep, "c")

    ax = fig.add_subplot(gs[1, 1])
    dropped += _strat_panel(ax, df, "disease_prevalence", PREV_ORDER,
                            {c: c.capitalize() for c in PREV_ORDER},
                            "By disease prevalence", rep, "d")

    if dropped:
        fig.text(0.02, 0.02,
                 "Strata with fewer than 25 responses are omitted: "
                 + "; ".join(f"{c} (n={n})" for c, n in dropped) + ".",
                 fontsize=6.5, color=INK_2, ha="left")
    save(fig, out / "ed_fig2_performance_by_question_characteristics")


# ═══════════════════════════════════════════════════════════════════════════
# ED Fig 3 - reliance
# ═══════════════════════════════════════════════════════════════════════════

def fig3_reliance(df: pd.DataFrame, out: Path, rep):
    fig = plt.figure(figsize=(7.2, 5.6))
    gs = fig.add_gridspec(2, 2, hspace=0.58, wspace=0.34)

    # (a) outcome mix split by whether the AI was right ---------------------
    ax = fig.add_subplot(gs[0, 0])
    groups = [("AI correct", df[df.llm_is_correct]), ("AI incorrect", df[~df.llm_is_correct])]
    x = np.arange(len(groups))
    w = 0.34
    ben, har = [], []
    for _, d in groups:
        ben.append(cluster_boot(d.assign(b=(~d.initial_correct) & d.final_correct),
                                lambda z: rate(z, "b")))
        har.append(cluster_boot(d.assign(h=d.initial_correct & (~d.final_correct)),
                                lambda z: rate(z, "h")))
    bars_with_ci(ax, x - w / 2, [v[0] for v in ben], [v[1] for v in ben], [v[2] for v in ben],
                 GOOD, w, fmt="{:.1%}")
    bars_with_ci(ax, x + w / 2, [v[0] for v in har], [v[1] for v in har], [v[2] for v in har],
                 BAD, w, fmt="{:.1%}")
    style(ax, "Share of responses (%)", ymax=max(v[2] for v in ben + har) * 1.35)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{g}\n(n={len(d)})" for g, d in groups])
    ax.set_title("Answer changes by AI correctness", loc="left", pad=16)
    ax.legend(handles=[mpl.patches.Patch(fc=GOOD, ec=SURFACE, label="Wrong -> correct"),
                       mpl.patches.Patch(fc=BAD, ec=SURFACE, label="Correct -> wrong")],
              frameon=False, ncols=2, loc="upper left", bbox_to_anchor=(0, 1.14),
              handlelength=1.1, columnspacing=1.2)
    panel_tag(ax, "a")
    rep.append("ED3a  change rates by AI correctness")
    for (g, d), b, h in zip(groups, ben, har):
        rep.append(f"      {g:<14} n={len(d):>3}  beneficial {b[0]:.3f} [{b[1]:.3f}, {b[2]:.3f}]  "
                   f"harmful {h[0]:.3f} [{h[1]:.3f}, {h[2]:.3f}]")

    # (b) switch-to-AI conditioned on AI correctness x citation support ----
    ax = fig.add_subplot(gs[0, 1])
    # Restricted to responses where the physician initially disagreed with the AI:
    # only there is "switching to the AI" a decision the physician could make.
    dis = df[~df.initial_eq_llm]
    cells, labs = [], []
    for corr, cname in [(True, "AI correct"), (False, "AI incorrect")]:
        for sup, sname in [(True, "cited\nsupport"), (False, "no cited\nsupport")]:
            d = dis[(dis.llm_is_correct == corr) & (dis.any_source_supports == sup)]
            cells.append((cname, sname, d))
            labs.append(sname)
    x = np.arange(4)
    vals = [cluster_boot(d, lambda z: rate(z, "switched_to_llm")) if len(d) >= 10
            else (rate(d, "switched_to_llm"), np.nan, np.nan) for _, _, d in cells]
    colors = [GOOD, GOOD, BAD, BAD]
    alphas = [1.0, 0.55, 1.0, 0.55]
    for xi, v, c, a in zip(x, vals, colors, alphas):
        ax.bar(xi, v[0], width=0.62, color=c, alpha=a, edgecolor=SURFACE, lw=1.0, zorder=3)
        if np.isfinite(v[1]):
            ax.errorbar(xi, v[0], yerr=[[v[0] - v[1]], [v[2] - v[0]]], fmt="none",
                        ecolor=INK_2, elinewidth=0.9, capsize=2.2, capthick=0.9, zorder=4)
        top = v[2] if np.isfinite(v[2]) else v[0]
        ax.text(xi, top + 0.015, f"{v[0]:.0%}", ha="center", va="bottom", fontsize=6.8, color=INK_2)
    style(ax, "Switched to the AI answer (%)", ymax=max(
        (v[2] if np.isfinite(v[2]) else v[0]) for v in vals) * 1.35)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{s}\n(n={len(d)})" for _, s, d in cells])
    ax.set_title("Reliance when initially disagreeing with the AI", loc="left", pad=16)
    for xi, (cname, _, _) in zip([0.5, 2.5], [cells[0], cells[2]]):
        ax.text(xi, 1.02, cname, transform=ax.get_xaxis_transform(), ha="center",
                va="bottom", fontsize=7.5, color=INK)
    panel_tag(ax, "b")
    rep.append("ED3b  switch-to-AI rate | initially disagreed, by AI correctness x citation support")
    for (c, s, d), v in zip(cells, vals):
        ci = f"[{v[1]:.3f}, {v[2]:.3f}]" if np.isfinite(v[1]) else "(n<10, CI omitted)"
        rep.append(f"      {c:<14} {s.replace(chr(10), ' '):<24} n={len(d):>3}  {v[0]:.3f} {ci}")

    # (c) accuracy by number of retrieved citations shown -------------------
    ax = fig.add_subplot(gs[1, 0])
    ns = sorted(n for n in df.n_sources.unique() if (df.n_sources == n).sum() >= 25)
    dropped_ns = [(int(n), int((df.n_sources == n).sum()))
                  for n in sorted(df.n_sources.unique()) if n not in ns]
    x = np.arange(len(ns))
    pre = [cluster_boot(df[df.n_sources == n], lambda z: rate(z, "initial_correct")) for n in ns]
    post = [cluster_boot(df[df.n_sources == n], lambda z: rate(z, "final_correct")) for n in ns]
    w = 0.30
    bars_with_ci(ax, x - w / 2, [v[0] for v in pre], [v[1] for v in pre], [v[2] for v in pre],
                 PRE, w, label_ha="right", label_dx=w / 2)
    bars_with_ci(ax, x + w / 2, [v[0] for v in post], [v[1] for v in post], [v[2] for v in post],
                 POST, w, label_ha="left", label_dx=-w / 2)
    style(ax, "Accuracy (%)", ymax=1.15)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{int(n)}\n(n={int((df.n_sources==n).sum())})" for n in ns])
    ax.set_xlabel("Citations shown with the AI answer")
    ax.set_title("Accuracy by number of citations", loc="left", pad=16)
    ax.legend(handles=[mpl.patches.Patch(fc=PRE, ec=SURFACE, label="Pre-AI"),
                       mpl.patches.Patch(fc=POST, ec=SURFACE, label="Post-AI")],
              frameon=False, ncols=2, loc="upper left", bbox_to_anchor=(0, 1.14),
              handlelength=1.1, columnspacing=1.2)
    panel_tag(ax, "c")
    rep.append("ED3c  accuracy by n_sources")
    for n, a, b in zip(ns, pre, post):
        rep.append(f"      {int(n)} citations n={int((df.n_sources==n).sum()):>3}  "
                   f"pre {a[0]:.3f} [{a[1]:.3f}, {a[2]:.3f}]  post {b[0]:.3f} [{b[1]:.3f}, {b[2]:.3f}]")
    if dropped_ns:
        rep.append("      not shown (n < 25): " + ", ".join(f"{n} citations (n={c})" for n, c in dropped_ns))

    # (d) question-level: physician gain vs AI correctness ------------------
    ax = fig.add_subplot(gs[1, 1])
    q = (df.groupby("question_id")
           .agg(pre=("initial_correct", "mean"), post=("final_correct", "mean"),
                llm=("llm_is_correct", "first"), n=("pid", "size"))
           .reset_index())
    rng = np.random.default_rng(SEED)
    for is_corr, col, lab in [(True, CAT[0], "AI correct"), (False, BAD, "AI incorrect")]:
        s = q[q.llm == is_corr]
        jx = s.pre + rng.uniform(-0.012, 0.012, len(s))
        jy = s.post + rng.uniform(-0.012, 0.012, len(s))
        ax.plot(jx, jy, "o", ms=4.0, mfc=col, mec=SURFACE, mew=0.8, alpha=0.75,
                linestyle="none", label=f"{lab} (n={len(s)})", zorder=3)
    ax.plot([0, 1], [0, 1], color=INK_2, lw=0.8, ls=(0, (3, 2)), zorder=2)
    ax.text(0.97, 0.93, "AI helped", transform=ax.transAxes, ha="right", fontsize=6.8, color=INK_2)
    ax.text(0.97, 0.06, "AI hurt", transform=ax.transAxes, ha="right", fontsize=6.8, color=INK_2)
    style(ax, "Post-AI accuracy (%)", pct=False, grid_axis="both")
    ax.set_xlim(-0.05, 1.05)
    ax.set_ylim(-0.05, 1.05)
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_formatter(mpl.ticker.FuncFormatter(lambda v, _: f"{v*100:.0f}"))
    ax.set_xlabel("Pre-AI accuracy (%)")
    ax.set_title("Per-question shift", loc="left", pad=16)
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(0, 1.16), ncols=2,
              handlelength=0.9, columnspacing=1.0, markerscale=0.9)
    panel_tag(ax, "d")
    helped = int((q.post > q.pre).sum())
    hurt = int((q.post < q.pre).sum())
    rep.append(f"ED3d  questions where mean accuracy rose {helped}/{len(q)}, fell {hurt}/{len(q)}, "
               f"unchanged {len(q)-helped-hurt}/{len(q)}")
    for is_corr, lab in [(True, "AI correct"), (False, "AI incorrect")]:
        s = q[q.llm == is_corr]
        rep.append(f"      {lab:<14} n_q={len(s):>3}  mean pre {s.pre.mean():.3f}  "
                   f"mean post {s.post.mean():.3f}  delta {(s.post-s.pre).mean()*100:+.2f} pp")

    save(fig, out / "ed_fig3_reliance")


# ═══════════════════════════════════════════════════════════════════════════
# ED Fig 4 - per-physician forest plot
# ═══════════════════════════════════════════════════════════════════════════

def fig4_forest(df: pd.DataFrame, out: Path, rep):
    rows = []
    for (pid, stratum), d in df.groupby(["pid", "stratum"]):
        n = len(d)
        pre_k = int(d.initial_correct.sum())
        post_k = int(d.final_correct.sum())
        # McNemar-style discordant pairs give the paired interval for the shift.
        b = int((d.initial_correct & ~d.final_correct).sum())   # correct -> wrong
        c = int((~d.initial_correct & d.final_correct).sum())   # wrong  -> correct
        delta = (c - b) / n
        se = np.sqrt(max(b + c - (c - b) ** 2 / n, 0)) / n
        rows.append(dict(pid=pid, stratum=stratum, n=n, pre=pre_k / n, post=post_k / n,
                         delta=delta, lo=delta - 1.96 * se, hi=delta + 1.96 * se,
                         disc=b + c))
    f = pd.DataFrame(rows)
    f["ord"] = f.stratum.map({s: i for i, s in enumerate(EXP_ORDER)})
    f = f.sort_values(["ord", "delta"], ascending=[True, True]).reset_index(drop=True)
    scol = dict(zip(EXP_ORDER, EXP_RAMP))

    fig, (ax, axr) = plt.subplots(
        1, 2, figsize=(7.2, 8.6), gridspec_kw=dict(width_ratios=[2.4, 1.0], wspace=0.06))
    fig.subplots_adjust(top=0.90, bottom=0.13)

    y = np.arange(len(f))[::-1]
    ax.axvline(0, color=INK_2, lw=0.8, zorder=2)
    pooled = gain(df)
    ax.axvspan(-0.001, 0.001, color=SURFACE, zorder=0)
    ax.axvline(pooled, color=INK, lw=0.9, ls=(0, (3, 2)), zorder=2)
    for yi, r in zip(y, f.itertuples()):
        col = scol[r.stratum]
        ax.plot([r.lo, r.hi], [yi, yi], color=col, lw=1.1, alpha=0.85,
                solid_capstyle="round", zorder=3)
        ax.plot([r.delta], [yi], "o", ms=4.4, mfc=col, mec=SURFACE, mew=0.8, zorder=4)
    ax.set_yticks(y)
    ax.set_yticklabels(f.pid, fontsize=6.2)
    ax.set_ylim(-1, len(f))
    style(ax, pct=False, grid_axis="x")
    ax.xaxis.set_major_formatter(mpl.ticker.FuncFormatter(lambda v, _: f"{v*100:.0f}"))
    ax.set_xlabel("Change in accuracy with AI assistance (pp)")
    ax.set_title("Per-physician AI-assistance effect", loc="left", pad=8)
    fig.legend(handles=[Line2D([], [], color=scol[s], lw=1.6, marker="o", ms=4.4,
                               mec=SURFACE, mew=0.8, label=s)
                        for s in EXP_ORDER if (f.stratum == s).any()]
                       + [Line2D([], [], color=INK, lw=0.9, ls=(0, (3, 2)),
                                 label=f"Pooled ({pooled*100:+.1f} pp)")],
               frameon=False, ncols=6, loc="lower center", bbox_to_anchor=(0.5, 0.925),
               handlelength=1.1, columnspacing=0.9)
    panel_tag(ax, "a", dx=-0.10, dy=1.020)

    # right strip: pre and post accuracy dots per physician
    for yi, r in zip(y, f.itertuples()):
        axr.plot([r.pre, r.post], [yi, yi], color=GRID, lw=0.9, zorder=2)
        axr.plot([r.pre], [yi], "o", ms=3.4, mfc=PRE, mec=SURFACE, mew=0.6, zorder=3)
        axr.plot([r.post], [yi], "o", ms=3.4, mfc=POST, mec=SURFACE, mew=0.6, zorder=4)
    axr.set_yticks([])
    axr.set_ylim(-1, len(f))
    style(axr, pct=False, grid_axis="x")
    axr.set_xlim(-0.03, 1.03)
    axr.xaxis.set_major_formatter(mpl.ticker.FuncFormatter(lambda v, _: f"{v*100:.0f}"))
    axr.set_xlabel("Accuracy (%)")
    axr.set_title("Pre / post accuracy", loc="left", pad=8)
    axr.legend(handles=[Line2D([], [], color=PRE, marker="o", ms=4, ls="none",
                               mec=SURFACE, label="Pre-AI"),
                        Line2D([], [], color=POST, marker="o", ms=4, ls="none",
                               mec=SURFACE, label="Post-AI")],
               frameon=False, loc="upper left", bbox_to_anchor=(0.01, 0.995), ncols=1,
               handlelength=0.8, columnspacing=0.9, labelspacing=0.25)
    panel_tag(axr, "b", dx=-0.06, dy=1.020)

    fig.text(0.5, 0.028,
             "Each physician answered 16 questions. Intervals are 95% normal-approximation "
             "McNemar intervals on the discordant\n(changed-correctness) pairs; physicians with "
             "few discordant pairs therefore have very wide intervals.",
             fontsize=6.5, color=INK_2, ha="center")

    save(fig, out / "ed_fig4_per_physician_forest")
    rep.append("ED4  per-physician effects")
    rep.append(f"      pooled gain {pooled*100:+.2f} pp; physicians with positive point estimate "
               f"{int((f.delta>0).sum())}/{len(f)}, negative {int((f.delta<0).sum())}/{len(f)}, "
               f"zero {int((f.delta==0).sum())}/{len(f)}")
    rep.append(f"      median discordant pairs per physician: {f.disc.median():.0f} of 16")


# ═══════════════════════════════════════════════════════════════════════════

def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--responses", default="results/dermatology/reader_study/responses.csv")
    p.add_argument("--out", default="results/dermatology/reader_study/extended_data")
    p.add_argument("--only", nargs="*", type=int, default=None,
                   help="Figure numbers to render (default: all)")
    a = p.parse_args()

    df = pd.read_csv(a.responses)
    df["stratum"] = df.apply(experience_stratum, axis=1)
    for c in ("initial_correct", "final_correct", "llm_is_correct", "changed_answer",
              "initial_eq_llm", "final_eq_llm", "switched_to_llm", "switched_from_llm",
              "any_source_supports", "all_sources_support"):
        df[c] = df[c].astype(bool)

    out = Path(a.out)
    rep = [f"Extended Data figures - underlying numbers",
           f"responses: {a.responses}  ({len(df)} responses, {df.pid.nunique()} physicians, "
           f"{df.question_id.nunique()} questions)",
           f"bootstrap: {BOOT_N} cluster (physician) resamples, seed {SEED}",
           ""]

    want = set(a.only) if a.only else {1, 2, 3, 4}
    if 1 in want:
        print("ED Fig 1 ...");  fig1_experience(df, out, rep); rep.append("")
    if 2 in want:
        print("ED Fig 2 ...");  fig2_question_characteristics(df, out, rep); rep.append("")
    if 3 in want:
        print("ED Fig 3 ...");  fig3_reliance(df, out, rep); rep.append("")
    if 4 in want:
        print("ED Fig 4 ...");  fig4_forest(df, out, rep); rep.append("")

    out.mkdir(parents=True, exist_ok=True)
    (out / "extended_data_stats.txt").write_text("\n".join(rep))
    print(f"  wrote {out/'extended_data_stats.txt'}")


if __name__ == "__main__":
    main()
