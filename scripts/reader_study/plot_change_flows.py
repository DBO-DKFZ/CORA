"""
Visualize beneficial vs harmful answer changes from the reader study as a
Sankey-style flow diagram.

Each fully-answered case-response moves from an INITIAL state (correct/wrong,
pre-LLM) to a FINAL state (correct/wrong, post-LLM). The two *crossing* flows
are the story:
    wrong  -> correct  = BENEFICIAL change (LLM helped)
    correct -> wrong   = HARMFUL change   (LLM hurt)
The two straight flows (correct->correct, wrong->wrong) are unchanged answers.
Ribbon widths are the change rates.

Reads results/dermatology/reader_study/responses.csv (from 08_analyze_results.py)
and writes plots/dermatology/reader_study/reader_study_change_flows.png.

Usage:
  python scripts/reader_study/plot_change_flows.py
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.path import Path as MPath
import matplotlib.patches as patches

GREEN = "#2E8B57"   # beneficial
RED = "#B22222"     # harmful
STAY_OK = "#9FB8AD"  # stayed correct (muted green-grey)
STAY_BAD = "#C9A9A9"  # stayed wrong (muted red-grey)


def ribbon(ax, x0, y0a, y0b, x1, y1a, y1b, color, alpha=0.85, label=None):
    """Draw a smooth flow ribbon from segment [y0a,y0b]@x0 to [y1a,y1b]@x1."""
    cx = (x0 + x1) / 2
    verts = [
        (x0, y0a),
        (cx, y0a), (cx, y1a), (x1, y1a),   # top edge bezier
        (x1, y1b),
        (cx, y1b), (cx, y0b), (x0, y0b),   # bottom edge bezier
        (x0, y0a),
    ]
    codes = [
        MPath.MOVETO,
        MPath.CURVE4, MPath.CURVE4, MPath.CURVE4,
        MPath.LINETO,
        MPath.CURVE4, MPath.CURVE4, MPath.CURVE4,
        MPath.CLOSEPOLY,
    ]
    ax.add_patch(patches.PathPatch(MPath(verts, codes), facecolor=color,
                                   edgecolor="none", alpha=alpha, zorder=2))


def draw_changes_only(out, n, cc, cw, wc, ww):
    """Zoomed view: only the two changed flows. Nodes are sized to the changed
    cases alone (harmful=cw, beneficial=wc); rates are shown against the relevant
    initial base so the context isn't lost."""
    init_correct, init_wrong = cc + cw, wc + ww
    changed = cw + wc

    gap = changed * 0.18
    bar_w = 0.05
    x_left, x_right = 0.14, 0.86
    xl, xr = x_left + bar_w, x_right

    # Left: correct-that-flipped (cw) on top, wrong-that-flipped (wc) below.
    top = cw + gap + wc
    Lc_hi, Lc_lo = top, top - cw            # initially correct & changed
    Lw_hi, Lw_lo = Lc_lo - gap, Lc_lo - gap - wc  # initially wrong & changed
    # Right: finally correct (wc, the beneficials) on top, finally wrong (cw) below.
    Rc_hi, Rc_lo = top, top - wc
    Rw_hi, Rw_lo = Rc_lo - gap, Rc_lo - gap - cw

    fig, ax = plt.subplots(figsize=(11, 6))
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    ribbon(ax, xl, Lw_hi, Lw_lo, xr, Rc_hi, Rc_lo, GREEN, alpha=0.92)  # BENEFICIAL
    ribbon(ax, xl, Lc_hi, Lc_lo, xr, Rw_hi, Rw_lo, RED, alpha=0.92)    # HARMFUL

    def bar(x, hi, lo, color):
        ax.add_patch(patches.Rectangle((x, lo), bar_w, hi - lo, facecolor=color,
                                       edgecolor="white", lw=1.2, zorder=3))
    bar(x_left, Lc_hi, Lc_lo, "#2C3E50")
    bar(x_left, Lw_hi, Lw_lo, "#7F8C8D")
    bar(x_right, Rc_hi, Rc_lo, "#2C3E50")
    bar(x_right, Rw_hi, Rw_lo, "#7F8C8D")

    def node_label(x, hi, lo, text, ha, dx):
        ax.text(x + dx, (hi + lo) / 2, text, ha=ha, va="center",
                fontsize=10.5, fontweight="bold", color="#222222")
    node_label(x_left, Lc_hi, Lc_lo,
               f"Initially CORRECT\nthat flipped\n{cw} of {init_correct} ({100*cw/init_correct:.1f}%)",
               "right", -0.018)
    node_label(x_left, Lw_hi, Lw_lo,
               f"Initially WRONG\nthat flipped\n{wc} of {init_wrong} ({100*wc/init_wrong:.1f}%)",
               "right", -0.018)
    node_label(x_right, Rc_hi, Rc_lo, f"→ now CORRECT\n{wc}", "left", bar_w + 0.018)
    node_label(x_right, Rw_hi, Rw_lo, f"→ now WRONG\n{cw}", "left", bar_w + 0.018)

    def on_ribbon(lo_a, hi_a, lo_b, hi_b, t):
        yL, yR = (lo_a + hi_a) / 2, (lo_b + hi_b) / 2
        return xl + t * (xr - xl), yL + t * (yR - yL)

    bx, by = on_ribbon(Lw_lo, Lw_hi, Rc_lo, Rc_hi, 0.30)
    hx, hy = on_ribbon(Lc_lo, Lc_hi, Rw_lo, Rw_hi, 0.70)
    ax.annotate(f"BENEFICIAL\nwrong → correct\n{wc} ({100*wc/n:.1f}% of all)",
                xy=(bx, by), ha="center", va="center",
                fontsize=12, fontweight="bold", color="white",
                bbox=dict(boxstyle="round,pad=0.45", fc=GREEN, ec="white", lw=1.5, alpha=0.97), zorder=6)
    ax.annotate(f"HARMFUL\ncorrect → wrong\n{cw} ({100*cw/n:.1f}% of all)",
                xy=(hx, hy), ha="center", va="center",
                fontsize=12, fontweight="bold", color="white",
                bbox=dict(boxstyle="round,pad=0.45", fc=RED, ec="white", lw=1.5, alpha=0.97), zorder=6)

    ax.text(0.5, top + gap * 0.9, "→  physician sees LLM answer + cited sources  →",
            ha="center", va="center", fontsize=10, style="italic", color="#555555")

    net = wc - cw
    ax.set_title(
        f"Answer changes after seeing the LLM — changed responses only "
        f"({changed} of {n})\n"
        f"Beneficial {wc} vs harmful {cw}  →  net +{net} correct  "
        f"({wc/cw:.1f}× more help than harm)",
        fontsize=13, fontweight="bold", pad=16)

    ax.set_xlim(0, 1)
    ax.set_ylim(Rw_lo - gap * 0.5, top + gap * 1.5)
    ax.axis("off")

    out.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(out, dpi=200, bbox_inches="tight")
    print(f"Saved {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--responses", type=Path,
                    default=Path("results/dermatology/reader_study/responses.csv"))
    ap.add_argument("--out", type=Path, default=None,
                    help="output path (defaults depend on --changes-only)")
    ap.add_argument("--changes-only", action="store_true",
                    help="drop the unchanged ribbons and zoom in on just the two crossing flows")
    args = ap.parse_args()
    if args.out is None:
        args.out = Path("plots/dermatology/reader_study/reader_study_change_flows_zoom.png" if args.changes_only
                        else "plots/dermatology/reader_study/reader_study_change_flows.png")

    df = pd.read_csv(args.responses)
    a = df[df["answered"]].copy()
    n = len(a)
    cc = int((a["initial_correct"] & a["final_correct"]).sum())
    cw = int((a["initial_correct"] & ~a["final_correct"]).sum())
    wc = int((~a["initial_correct"] & a["final_correct"]).sum())
    ww = int((~a["initial_correct"] & ~a["final_correct"]).sum())

    init_correct, init_wrong = cc + cw, wc + ww
    fin_correct, fin_wrong = cc + wc, cw + ww

    if args.changes_only:
        draw_changes_only(args.out, n, cc, cw, wc, ww)
        return

    # Vertical layout: 1 unit = 1 case-response, with a gap between the two nodes.
    gap = n * 0.10
    bar_w = 0.045
    x_left, x_right = 0.10, 0.90

    # Node y-extents (top = correct, stacked downward). Top of figure at 0 going down,
    # but we use math coords (up = larger y), so place correct node on top.
    top = init_correct + gap + init_wrong  # total stack height
    # Left nodes
    Lc_hi, Lc_lo = top, top - init_correct
    Lw_hi, Lw_lo = Lc_lo - gap, Lc_lo - gap - init_wrong
    # Right nodes
    Rc_hi, Rc_lo = top, top - fin_correct
    Rw_hi, Rw_lo = Rc_lo - gap, Rc_lo - gap - fin_wrong

    fig, ax = plt.subplots(figsize=(11, 7))
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    # Outgoing stacks (left side, top->down within each node): order chosen so
    # the crossing ribbons read cleanly.
    # Left correct: CC (top) then CW (bottom).
    lc_cc = (Lc_hi, Lc_hi - cc)
    lc_cw = (Lc_hi - cc, Lc_lo)
    # Left wrong: WC (top) then WW (bottom).
    lw_wc = (Lw_hi, Lw_hi - wc)
    lw_ww = (Lw_hi - wc, Lw_lo)
    # Incoming stacks (right side). Right correct: CC then WC. Right wrong: CW then WW.
    rc_cc = (Rc_hi, Rc_hi - cc)
    rc_wc = (Rc_hi - cc, Rc_lo)
    rw_cw = (Rw_hi, Rw_hi - cw)
    rw_ww = (Rw_hi - cw, Rw_lo)

    xl = x_left + bar_w
    xr = x_right
    # Draw "stayed" flows first (muted), then crossing flows on top.
    ribbon(ax, xl, *lc_cc, xr, *rc_cc, STAY_OK, alpha=0.55)     # correct stays correct
    ribbon(ax, xl, *lw_ww, xr, *rw_ww, STAY_BAD, alpha=0.55)    # wrong stays wrong
    ribbon(ax, xl, *lw_wc, xr, *rc_wc, GREEN, alpha=0.92)       # BENEFICIAL
    ribbon(ax, xl, *lc_cw, xr, *rw_cw, RED, alpha=0.92)         # HARMFUL

    # Node bars
    def bar(x, hi, lo, color):
        ax.add_patch(patches.Rectangle((x, lo), bar_w, hi - lo, facecolor=color,
                                       edgecolor="white", lw=1.2, zorder=3))
    bar(x_left, Lc_hi, Lc_lo, "#2C3E50")
    bar(x_left, Lw_hi, Lw_lo, "#7F8C8D")
    bar(x_right, Rc_hi, Rc_lo, "#2C3E50")
    bar(x_right, Rw_hi, Rw_lo, "#7F8C8D")

    # Node labels (counts + %)
    def node_label(x, hi, lo, title, count, ha, dx):
        ymid = (hi + lo) / 2
        ax.text(x + dx, ymid, f"{title}\n{count}  ({100*count/n:.0f}%)",
                ha=ha, va="center", fontsize=11, fontweight="bold", color="#222222")
    node_label(x_left, Lc_hi, Lc_lo, "Initially\nCORRECT", init_correct, "right", -0.015)
    node_label(x_left, Lw_hi, Lw_lo, "Initially\nWRONG", init_wrong, "right", -0.015)
    node_label(x_right, Rc_hi, Rc_lo, "Finally\nCORRECT", fin_correct, "left", bar_w + 0.015)
    node_label(x_right, Rw_hi, Rw_lo, "Finally\nWRONG", fin_wrong, "left", bar_w + 0.015)

    # Flow callouts. The ribbons only overlap near the centre, so each label is
    # slid onto an off-centre stretch of its own ribbon (beneficial low-left,
    # harmful low-right) where the two flows are well separated. Position is a
    # linear interpolation between the ribbon's two end-centres.
    def on_ribbon(end_lo, end_hi, t):
        yL, yR = np.mean(end_lo), np.mean(end_hi)
        return xl + t * (xr - xl), yL + t * (yR - yL)

    bx, by = on_ribbon(lw_wc, rc_wc, 0.28)   # beneficial: left third, where green is low
    hx, hy = on_ribbon(lc_cw, rw_cw, 0.72)   # harmful: right third, where red is low
    ax.annotate(f"BENEFICIAL\nwrong → correct\n{wc} ({100*wc/n:.1f}%)",
                xy=(bx, by), ha="center", va="center",
                fontsize=11, fontweight="bold", color="white",
                bbox=dict(boxstyle="round,pad=0.4", fc=GREEN, ec="white", lw=1.5, alpha=0.97), zorder=6)
    ax.annotate(f"HARMFUL\ncorrect → wrong\n{cw} ({100*cw/n:.1f}%)",
                xy=(hx, hy), ha="center", va="center",
                fontsize=11, fontweight="bold", color="white",
                bbox=dict(boxstyle="round,pad=0.4", fc=RED, ec="white", lw=1.5, alpha=0.97), zorder=6)

    # Header arrow indicating the LLM intervention
    ax.text(0.5, top + gap * 0.7, "→  physician sees LLM answer + cited sources  →",
            ha="center", va="center", fontsize=10, style="italic", color="#555555",
            transform=ax.transData)

    net = wc - cw
    ax.set_title(
        f"How seeing the LLM changed physician answers  (n={n} case-responses)\n"
        f"Beneficial {wc} vs harmful {cw}  →  net +{net} correct "
        f"({100*net/n:+.1f} pp);  {cc+ww} answers unchanged",
        fontsize=13, fontweight="bold", pad=16)

    ax.set_xlim(0, 1)
    ax.set_ylim(Rw_lo - gap * 0.4, top + gap * 1.3)
    ax.axis("off")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(args.out, dpi=200, bbox_inches="tight")
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
