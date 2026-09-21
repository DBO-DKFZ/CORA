"""
Two Extended Data figures on inter-rater agreement among physicians for
citation support, justifying the 2-of-3 majority-vote aggregation used for the
question-level support label.

ED Fig 5 (ed_fig5_citation_agreement) reports chance-corrected agreement for
the three candidate rating units. The design is not fully crossed - each unit is rated by a rotating set
of ~3 physicians rather than a fixed pair - so Cohen's kappa does not apply;
Fleiss' kappa (on the balanced modal-rater-count subset) and Gwet's AC1 (all
units with >=2 raters) are reported instead, alongside raw pairwise agreement.
AC1 is the preferred estimate here because support prevalence is skewed, which
deflates kappa (the "kappa paradox").

ED Fig 6 (ed_fig6_rater_splits) shows how the three raters of a question
actually split, which is the direct justification for a majority rule: if most
questions were 2-1 splits the majority label would be fragile, whereas a large
unanimous fraction means the rule mostly ratifies a consensus that is already
there.

Both figures write their numbers to a single citation_agreement_stats.txt.

Metric definitions match `_agreement_stats` in analysis.py exactly (imported,
not re-implemented). CIs are cluster percentile bootstraps that resample whole
questions, so all citations and all raters of a question travel together.

Usage
-----
  python scripts/reader_study/plot_agreement.py
"""

import argparse
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from plot_extended_data import (
    CAT, EXP_RAMP, INK, INK_2, GRID, NEUTRAL, BOOT_N, SEED, style, save,
)
from analysis import _agreement_stats
from statsmodels.stats.inter_rater import fleiss_kappa

# These figures sit on a pure white surface rather than the off-white used by
# the other Extended Data panels, so the module-level rcParams (and the surface
# colour that mark gaps are drawn in) are overridden here.
SURFACE = "#ffffff"
mpl.rcParams.update({
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
})

KAPPA_COL = CAT[0]   # Fleiss' kappa
AC1_COL = CAT[2]     # Gwet's AC1

UNITS = [
    ("Citation\nthis citation supports", "src", ["question_id", "source_position"],
     "supports_llm"),
    ("Question\n$\\geq$1 citation supports", "resp", ["question_id"],
     "any_source_supports"),
]


def unit_counts(df, unit_cols, cat_col):
    """Per-unit category count vectors, grouped by question.

    Returns (list_of_arrays_by_question, question_ids). Each array is
    (n_units_in_question, n_categories) - the same rows `_agreement_stats`
    builds, but bucketed by cluster so a bootstrap resample is a row-stack of
    precomputed blocks instead of a re-groupby of a concatenated frame.
    """
    cats = sorted(df[cat_col].dropna().unique())
    idx = {c: i for i, c in enumerate(cats)}
    per_q = {}
    for key, sub in df.groupby(list(unit_cols))[cat_col]:
        qid = key[0] if isinstance(key, tuple) else key
        row = np.zeros(len(cats), int)
        for v, k in sub.value_counts().items():
            row[idx[v]] = k
        per_q.setdefault(qid, []).append(row)
    qids = list(per_q)
    return [np.array(per_q[q]) for q in qids], qids


def metrics_from_counts(counts: np.ndarray) -> dict:
    """(raw, kappa, AC1) from a units x categories count matrix.

    Same formulas as `_agreement_stats`; kept separate only so the bootstrap
    does not pay for a groupby per resample. `test_matches_analysis` asserts
    the two agree on the point estimates.
    """
    n = counts.sum(1)
    counts = counts[n >= 2]
    n = counts.sum(1)
    q = counts.shape[1]

    pa_unit = (counts * (counts - 1)).sum(1) / (n * (n - 1))
    raw = float(pa_unit.mean())

    pi = (counts / n[:, None]).mean(0)
    pe_gwet = float((pi * (1 - pi)).sum() / (q - 1))
    ac1 = (raw - pe_gwet) / (1 - pe_gwet)

    modal = int(np.bincount(n).argmax())
    bal = counts[n == modal]
    kappa = fleiss_kappa(bal, method="fleiss") if bal.shape[0] > 1 else float("nan")

    return {"raw": raw, "kappa": float(kappa), "ac1": float(ac1),
            "n_units": counts.shape[0], "modal": modal, "n_balanced": bal.shape[0],
            "prev": counts.sum(0) / counts.sum()}


def boot_agreement(df, unit_cols, cat_col, n=BOOT_N, seed=SEED):
    """Percentile CIs for (raw, kappa, AC1), resampling whole questions.

    Questions are the cluster: a resampled question contributes all of its
    citations and all of its raters. A question drawn twice contributes its
    units twice as separate rows, never as one unit with double the raters.
    """
    point = _agreement_stats(df, unit_cols, cat_col)
    blocks, _ = unit_counts(df, unit_cols, cat_col)
    rng = np.random.default_rng(seed)
    draws = {"raw": [], "kappa": [], "ac1": []}
    k = len(blocks)
    for _ in range(n):
        pick = rng.integers(0, k, size=k)
        r = metrics_from_counts(np.vstack([blocks[i] for i in pick]))
        for key in draws:
            draws[key].append(r[key])
    out = {}
    for key in draws:
        a = np.asarray(draws[key], float)
        a = a[np.isfinite(a)]
        out[key] = (point[key], float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5)))
    out["meta"] = point
    return out


def fig_agreement(ax, res, rep):
    x = np.arange(len(UNITS))
    w = 0.24
    # Landis-Koch benchmark bands are deliberately not drawn: as shading or as
    # reference lines they collided with the marks, and the thresholds are
    # reported in the companion stats file instead.

    # Raw pairwise agreement is not chance-corrected, so it wears the neutral
    # gray rather than one of the two estimator hues.
    series = [("raw", NEUTRAL, "Raw pairwise agreement"),
              ("kappa", KAPPA_COL, "Fleiss' $\\kappa$"),
              ("ac1", AC1_COL, "Gwet's AC1")]
    for j, (key, col, lab) in enumerate(series):
        off = (j - 1) * w
        v = [res[i][key] for i in range(len(UNITS))]
        ax.bar(x + off, [p[0] for p in v], width=w, color=col, edgecolor=SURFACE,
               linewidth=1.0, zorder=3, label=lab)
        ax.errorbar(x + off, [p[0] for p in v],
                    yerr=[[p[0] - p[1] for p in v], [p[2] - p[0] for p in v]],
                    fmt="none", ecolor=INK_2, elinewidth=0.9, capsize=2.0, capthick=0.9,
                    zorder=4)
        for xi, p in zip(x + off, v):
            ax.text(xi, p[2] + 0.018, f"{p[0]:.2f}", ha="center", va="bottom",
                    fontsize=6.4, color=INK_2, zorder=5)

    style(ax, "Agreement", ymax=1.0)
    ax.set_facecolor(SURFACE)   # style() paints the shared off-white; override it
    ax.set_yticks(np.arange(0, 1.01, 0.2))
    ax.yaxis.set_major_formatter(mpl.ticker.FuncFormatter(lambda v, _: f"{v:.1f}"))
    ax.set_xlim(-0.55, len(UNITS) - 0.45)
    ax.set_xticks(x)
    ax.set_xticklabels([u[0] for u in UNITS])
    # The question-level unit is the one the manuscript's support label is built
    # from, so it is set in bold and called out in the axis label.
    ax.get_xticklabels()[1].set_fontweight("bold")
    ax.get_xticklabels()[1].set_color(INK)
    ax.set_xlabel("Rating unit  (bold: unit used for the support label)", labelpad=6)
    ax.set_title("Physician agreement on citation support", loc="left", pad=6)
    ax.legend(frameon=False, loc="upper left", handlelength=1.0, labelspacing=0.32,
              borderpad=0.2)

    rep.append("ED5  inter-rater agreement (cluster bootstrap on questions, 95% CI)")
    for u, r in zip(UNITS, res):
        m = r["meta"]
        prev = ", ".join(f"{c}={p:.2f}" for c, p in zip(m["cats"], m["prev"]))
        rep.append(f"      {u[0].replace(chr(10), ' '):<42} "
                   f"units>=2 raters={m['n_units']:>3}  "
                   f"Fleiss subset={m['n_balanced']:>3} x {m['modal']} raters   prevalence: {prev}")
        rep.append(f"      {'':<42} raw {r['raw'][0]:.3f} [{r['raw'][1]:.3f}, {r['raw'][2]:.3f}]   "
                   f"kappa {r['kappa'][0]:.3f} [{r['kappa'][1]:.3f}, {r['kappa'][2]:.3f}]   "
                   f"AC1 {r['ac1'][0]:.3f} [{r['ac1'][1]:.3f}, {r['ac1'][2]:.3f}]")


def fig_splits(ax, resp, rep):
    """Vote splits among the 192 questions rated by exactly three physicians."""
    g = resp.groupby("question_id")["any_source_supports"]
    tab = pd.DataFrame({"n": g.size(), "k": g.sum()})
    three = tab[tab.n == 3]
    counts = [int((three.k == k).sum()) for k in (0, 1, 2, 3)]
    total = sum(counts)
    labels = ["0 of 3", "1 of 3", "2 of 3", "3 of 3"]
    # Ordered variable (number of raters calling the question supported), so it
    # gets the sequential ramp rather than categorical hues.
    x = np.arange(4)
    ax.bar(x, counts, width=0.58, color=EXP_RAMP, edgecolor=SURFACE, linewidth=1.0, zorder=3)
    for xi, c in zip(x, counts):
        ax.text(xi, c + total * 0.010, f"{c}  ({c/total*100:.0f}%)", ha="center", va="bottom",
                fontsize=6.6, color=INK_2, zorder=4)
    # Majority rule boundary: 2 or 3 of 3 -> supported.
    top = max(counts) * 1.22
    ax.axvline(1.5, color=GRID, lw=0.8, ls=(0, (3, 2)), zorder=2)
    ax.text(1.42, top * 0.99, "not supported", ha="right", va="top",
            fontsize=6.4, color=INK_2)
    ax.text(1.58, top * 0.99, "supported", ha="left", va="top",
            fontsize=6.4, color=INK_2)

    style(ax, "Questions", pct=False)
    ax.set_facecolor(SURFACE)   # style() paints the shared off-white; override it
    ax.set_ylim(0, top)
    ax.set_xlim(-0.6, 3.6)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_xlabel("Physicians rating $\\geq$1 citation as supporting", labelpad=6)
    ax.set_title(f"Rater splits, three-rater questions (n={total})", loc="left", pad=6)

    unan = counts[0] + counts[3]
    rep.append("")
    rep.append("ED6  rater splits among questions rated by exactly 3 physicians")
    for lab, c in zip(labels, counts):
        rep.append(f"      {lab:<8} {c:>3} questions ({c/total*100:.1f}%)")
    rep.append(f"      unanimous (0/3 or 3/3): {unan}/{total} ({unan/total*100:.1f}%); "
               f"split 2-1: {total-unan}/{total} ({(total-unan)/total*100:.1f}%)")
    rep.append(f"      majority-supported: {counts[2]+counts[3]}/{total} "
               f"({(counts[2]+counts[3])/total*100:.1f}%)")


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--responses", default="results/dermatology/reader_study/responses.csv")
    p.add_argument("--source_ratings", default="results/dermatology/reader_study/source_ratings.csv")
    p.add_argument("--out", default="results/dermatology/reader_study/extended_data")
    p.add_argument("--boot", type=int, default=BOOT_N)
    a = p.parse_args()

    resp = pd.read_csv(a.responses)
    src = pd.read_csv(a.source_ratings)
    for c in ("any_source_supports", "all_sources_support"):
        resp[c] = resp[c].astype(bool)
    src["supports_llm"] = src["supports_llm"].astype(bool)
    frames = {"resp": resp, "src": src}

    rep = ["Inter-rater agreement on citation support - underlying numbers",
           f"responses: {a.responses}   source_ratings: {a.source_ratings}",
           f"bootstrap: {a.boot} cluster (question) resamples, seed {SEED}",
           "Design is not fully crossed (rotating raters per unit), so Cohen's kappa",
           "does not apply. Fleiss' kappa uses the modal-rater-count subset; raw",
           "agreement and Gwet's AC1 use every unit with >=2 raters.",
           "Landis-Koch benchmarks for the chance-corrected coefficients:",
           "  0.21-0.40 fair, 0.41-0.60 moderate, 0.61-0.80 substantial, >0.80 almost perfect.",
           ""]

    res = [boot_agreement(frames[src_key], cols, col, n=a.boot)
           for _, src_key, cols, col in UNITS]

    out = Path(a.out)

    fig, ax = plt.subplots(figsize=(3.5, 3.0))
    fig.patch.set_facecolor(SURFACE)
    fig_agreement(ax, res, rep)
    save(fig, out / "ed_fig5_citation_agreement")

    fig, ax = plt.subplots(figsize=(3.5, 3.0))
    fig.patch.set_facecolor(SURFACE)
    fig_splits(ax, resp, rep)
    save(fig, out / "ed_fig6_rater_splits")

    txt = out / "citation_agreement_stats.txt"
    txt.parent.mkdir(parents=True, exist_ok=True)
    txt.write_text("\n".join(rep) + "\n")
    print("\n".join(rep))
    print(f"  wrote {txt}")


if __name__ == "__main__":
    main()
