"""
CONSORT-style participant flow figure for the reader study.

Three spine nodes -- invited, registered, analysed -- with the losses at each
step branching off to the right. Counts are hard-coded here rather than derived,
because only the last one is recoverable from the exported responses:

  invited (103)      not recorded anywhere in the repo; carried over from the
                     recruitment correspondence and marked provisional. The
                     declined count is invited - registered, so both move
                     together when the true figure is confirmed.
  registered (51)    participant IDs issued sequentially to p52, less the one
                     registrant outside the target specialty, who is not part
                     of the study and does not appear in this figure at all.
  never started (5)  gaps in the issued PIDs: p10, p22, p38, p50, p51.
  analysed (46)      len(responses.csv) / 16 -- every physician who started
                     finished, with no missing answers.

Writes both a PNG (for slides and preprints) and a PDF (vector, for the
manuscript).

Usage:
  python scripts/reader_study/plot_participant_flow.py
  python scripts/reader_study/plot_participant_flow.py \
      --responses results/dermatology/reader_study/responses.csv \
      --out plots/dermatology/reader_study/participant_flow --dpi 400
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

N_INVITED = 103          # provisional -- see module docstring
N_REGISTERED = 51
N_NEVER_STARTED = 5
N_ANALYSED = 46
N_QUESTIONS = 16
BLOCKS_USED, BLOCKS_BUILT = 18, 20

SPINE = "#9aa4b2"
NODE_BG, NODE_FG, NODE_SUB = "#2b323d", "#f2f4f7", "#b3bcc9"
KEEP_BG, KEEP_FG, KEEP_SUB = "#0d5f52", "#eaf7f3", "#a3d3c8"
EXCL_BG, EXCL_FG, EXCL_SUB, EXCL_EDGE = "#f3e6e2", "#7a3428", "#96574a", "#dcc2ba"

# Diagram geometry, in axes coordinates. The spine column is slightly wider
# than the branch column so the terminal node can carry three facts.
SPINE_X = (0.02, 0.52)
ASIDE_X = (0.60, 0.99)
BOX_H = 0.185
SPINE_Y = [0.885, 0.500, 0.115]   # node centres, top to bottom


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--responses", default="results/dermatology/reader_study/responses.csv",
                   help="checked against N_ANALYSED; pass '' to skip")
    p.add_argument("--out", default="plots/dermatology/reader_study/participant_flow")
    p.add_argument("--dpi", type=int, default=400)
    return p.parse_args()


def check_counts(path):
    """Fail loudly if the hard-coded analysed count has drifted from the data."""
    import pandas as pd
    d = pd.read_csv(path)
    n, rows = d["pid"].nunique(), len(d)
    if n != N_ANALYSED or rows != N_ANALYSED * N_QUESTIONS:
        raise SystemExit(
            f"{path} holds {n} physicians / {rows} rows, but the figure is "
            f"drawn for {N_ANALYSED} / {N_ANALYSED * N_QUESTIONS}. Update the "
            f"constants in this script (and the upstream counts, which are "
            f"offset from it) before regenerating."
        )


def box(ax, x_span, y_mid, label, count, *, facecolor, labelcolor, countcolor,
        edgecolor="none"):
    x0, x1 = x_span
    ax.add_patch(FancyBboxPatch(
        (x0, y_mid - BOX_H / 2), x1 - x0, BOX_H,
        boxstyle="round,pad=0,rounding_size=0.022",
        facecolor=facecolor, edgecolor=edgecolor,
        linewidth=1.6 if edgecolor != "none" else 0,
        mutation_aspect=1 / 1.9, zorder=2,
    ))
    ax.text(x0 + 0.028, y_mid + 0.030, label, color=labelcolor, zorder=3,
            fontsize=11.5, fontweight="semibold", va="center", ha="left")
    ax.text(x0 + 0.028, y_mid - 0.042, count, color=countcolor, zorder=3,
            fontsize=8.6, family="monospace", va="center", ha="left")


def spine_node(ax, y, label, count, terminal=False):
    box(ax, SPINE_X, y, label, count,
        facecolor=KEEP_BG if terminal else NODE_BG,
        labelcolor=KEEP_FG if terminal else NODE_FG,
        countcolor=KEEP_SUB if terminal else NODE_SUB)


def branch(ax, y_from, y_to, label, count):
    """Vertical drop to the next node, with an elbow out to a branch box."""
    x_stem = SPINE_X[0] + 0.055
    y_top, y_bot = y_from - BOX_H / 2, y_to + BOX_H / 2
    y_elbow = (y_top + y_bot) / 2

    ax.add_patch(FancyArrowPatch(
        (x_stem, y_top), (x_stem, y_bot),
        arrowstyle="-|>", mutation_scale=13, shrinkA=0, shrinkB=0,
        color=SPINE, linewidth=1.3, zorder=1,
    ))
    ax.add_patch(FancyArrowPatch(
        (x_stem, y_elbow), (ASIDE_X[0], y_elbow),
        arrowstyle="-|>", mutation_scale=13, shrinkA=0, shrinkB=0,
        color=SPINE, linewidth=1.3, zorder=1,
    ))
    box(ax, ASIDE_X, y_elbow, label, count, facecolor=EXCL_BG,
        labelcolor=EXCL_FG, countcolor=EXCL_SUB, edgecolor=EXCL_EDGE)


def build(fig):
    # No title or caption: the figure is dropped into the manuscript, which
    # supplies both. Nothing on the figure flags the provisional invitation
    # count either -- the manuscript caption is the only place that lives.
    ax = fig.add_axes([0.02, 0.03, 0.96, 0.94])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    y_inv, y_reg, y_ana = SPINE_Y

    spine_node(ax, y_inv, "Dermatologists invited",
               f"n = {N_INVITED} · investigator network")
    branch(ax, y_inv, y_reg, "No response or declined",
           f"n = {N_INVITED - N_REGISTERED}")

    spine_node(ax, y_reg, "Consented and registered",
               f"n = {N_REGISTERED} · participant ID issued")
    branch(ax, y_reg, y_ana, "Registered but never started",
           f"n = {N_NEVER_STARTED} · no submission recorded")

    spine_node(ax, y_ana, "Completed the study and analysed",
               f"n = {N_ANALYSED} · {N_ANALYSED * N_QUESTIONS} paired "
               f"decisions · {BLOCKS_USED} of {BLOCKS_BUILT} blocks",
               terminal=True)


def main():
    a = parse_args()
    if a.responses:
        check_counts(a.responses)

    fig = plt.figure(figsize=(10.0, 4.3), facecolor="white")
    build(fig)

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    png, pdf = out.with_suffix(".png"), out.with_suffix(".pdf")
    fig.savefig(png, dpi=a.dpi, facecolor="white")
    fig.savefig(pdf, facecolor="white")
    plt.close(fig)
    print(f"wrote {png} ({a.dpi} dpi) and {pdf}")


if __name__ == "__main__":
    main()
