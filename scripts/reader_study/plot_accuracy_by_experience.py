"""
Standalone figure: per-physician accuracy trajectories, unaided -> CORA-assisted,
grouped by training / experience level.

Every physician contributes one paired slope (their 16 questions unaided vs. the
same 16 with CORA), coloured by direction of change, with the stratum mean drawn
as a heavy black slope. Deliberately *not* a bar-and-CI plot: two of the five
strata hold 2 and 3 physicians, and a physician-level bootstrap over so few
clusters can only reproduce the observed spread, so any interval it prints is
range-limited rather than a coverage interval. Showing the physicians directly
states the same information without implying precision that is not there.

Palette and helpers are reused from plot_extended_data.py so this figure stays
consistent with the Extended Data set.

Usage
-----
  python scripts/reader_study/plot_accuracy_by_experience.py
"""

import argparse
from pathlib import Path

import matplotlib as mpl
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from plot_extended_data import (
    EXP_ORDER, GOOD, BAD, NEUTRAL, INK, INK_2, SURFACE, SEED,
    experience_stratum, style, save,
)

DX = 0.19          # half-width of a single physician's slope
JITTER = 0.085     # horizontal jitter so overlapping physicians stay readable


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--responses", default="results/dermatology/reader_study/responses.csv")
    p.add_argument("--out", default="results/dermatology/reader_study/extended_data")
    a = p.parse_args()

    df = pd.read_csv(a.responses)
    df["stratum"] = df.apply(experience_stratum, axis=1)
    for c in ("initial_correct", "final_correct"):
        df[c] = df[c].astype(bool)

    per = (df.groupby(["pid", "stratum"])[["initial_correct", "final_correct"]]
             .mean().reset_index())
    per["delta"] = per.final_correct - per.initial_correct
    nq = df.groupby("pid").size()

    strata = [s for s in EXP_ORDER if (per.stratum == s).any()]
    xpos = {s: i for i, s in enumerate(strata)}
    npid = {s: int((per.stratum == s).sum()) for s in strata}

    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    rng = np.random.default_rng(SEED)

    for _, r in per.sort_values("pid").iterrows():
        base = xpos[r.stratum] + rng.uniform(-JITTER, JITTER)
        col = (GOOD if r.delta > 0 else BAD if r.delta < 0 else NEUTRAL)
        ax.plot([base - DX, base + DX], [r.initial_correct, r.final_correct],
                color=col, lw=1.0, alpha=0.65, zorder=2, solid_capstyle="round")
        ax.plot([base - DX], [r.initial_correct], "o", ms=3.2, mfc=col, mec=SURFACE,
                mew=0.6, zorder=3)
        ax.plot([base + DX], [r.final_correct], "o", ms=3.2, mfc=col, mec=SURFACE,
                mew=0.6, zorder=3)

    # stratum means, drawn over the individuals with a surface halo
    means = {}
    for s in strata:
        g = per[per.stratum == s]
        m0, m1 = g.initial_correct.mean(), g.final_correct.mean()
        means[s] = (m0, m1)
        b = xpos[s]
        ax.plot([b - DX, b + DX], [m0, m1], color=SURFACE, lw=4.2, zorder=4,
                solid_capstyle="round")
        ax.plot([b - DX, b + DX], [m0, m1], color=INK, lw=2.2, zorder=5,
                solid_capstyle="round")
        ax.text(b, 1.075, f"{(m1 - m0) * 100:+.1f} pp", ha="center", va="bottom",
                fontsize=7.5, color=INK_2)

    style(ax, "Physician accuracy (%)")
    # Slopes, not areas, carry the message here, so the axis starts just below the
    # lowest physician instead of at zero.
    ax.set_ylim(0.32, 1.10)
    ax.set_yticks(np.arange(0.4, 1.01, 0.1))
    ax.set_xticks(list(xpos.values()))
    ax.set_xticklabels([f"{s}\n(n={npid[s]})" for s in strata])
    ax.set_xlim(-0.55, len(strata) - 0.45)
    ax.set_xlabel("Training / experience level")
    ax.set_title("Per-physician accuracy, unaided -> CORA-assisted",
                 loc="left", pad=20)
    ax.text(0, 1.012, "each line is one physician: left endpoint unaided, "
                      "right endpoint CORA-assisted",
            transform=ax.transAxes, fontsize=7, color=INK_2, va="bottom")
    ax.legend(handles=[Line2D([], [], color=GOOD, lw=1.6, label="Improved"),
                       Line2D([], [], color=BAD, lw=1.6, label="Worsened"),
                       Line2D([], [], color=NEUTRAL, lw=1.6, label="Unchanged"),
                       Line2D([], [], color=INK, lw=2.2, label="Stratum mean")],
              frameon=False, ncols=2, loc="lower left", bbox_to_anchor=(0.005, 0.005),
              handlelength=1.2, columnspacing=1.2, labelspacing=0.3)

    out = Path(a.out)
    save(fig, out / "accuracy_by_experience_rag")

    imp = int((per.delta > 0).sum())
    wor = int((per.delta < 0).sum())
    lines = ["Per-physician accuracy unaided -> CORA-assisted, by experience level",
             f"responses: {a.responses}  ({len(df)} responses, {per.pid.nunique()} physicians)",
             "Each slope is one physician; within-physician paired comparison over their",
             "own questions. No confidence intervals: the two smallest strata hold 2 and 3",
             "physicians, where a physician-level bootstrap cannot produce a valid interval.",
             f"physicians improved {imp}/{len(per)}, worsened {wor}/{len(per)}, "
             f"unchanged {len(per) - imp - wor}/{len(per)}", ""]
    for s in strata:
        g = per[per.stratum == s].sort_values("pid")
        m0, m1 = means[s]
        lines.append(f"{s}  (n={npid[s]} physicians)   mean unaided {m0:.3f} -> "
                     f"CORA {m1:.3f}   delta {(m1 - m0) * 100:+.1f} pp")
        for _, r in g.iterrows():
            lines.append(f"    {r.pid:<5} n_q={nq[r.pid]:>2}  "
                         f"unaided {r.initial_correct:.3f} -> CORA {r.final_correct:.3f}  "
                         f"{r.delta * 100:+.1f} pp")
        lines.append("")
    txt = out / "accuracy_by_experience_rag.txt"
    txt.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"  wrote {txt}")


if __name__ == "__main__":
    main()
