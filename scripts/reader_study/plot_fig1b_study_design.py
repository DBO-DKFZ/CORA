"""
Fig 1b: reader-study design schematic.

  Unaided -> Intervention (CORA answer + cited sources) -> LLM-assisted -> 4 outcomes

Drawn at final print size (7.2 in = full page width), so the font sizes below are the
printed sizes: nothing smaller than 7.5 pt. Text is dark on light fills (no mid-grey).

Writes PNG + PDF + SVG to plots/final/fig1b_study_design.

Usage:
  python scripts/reader_study/plot_fig1b_study_design.py
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, PathPatch, Wedge
from matplotlib.path import Path as MPath

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "plots/final/fig1b_study_design"

plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42, "svg.fonttype": "none"})

W, H = 7.2, 1.76
INK = "#1b2330"          # body text
SUB = "#334155"          # secondary text (dark slate, not grey)
LINE = "#475569"         # arrows, bracket

FS_HEAD, FS_TITLE, FS_BODY, FS_SMALL = 8, 9, 8, 7.5

# panel styles: (edge, fill, header colour)
ARM = ("#3f5f8f", "#edf2f9", "#2c4a78")
INT = ("#cc7a12", "#fcf0dc", "#a85b00")
OUTCOMES = [  # (top line, bottom line, edge, fill, text colour, curve colour)
    ("wrong → correct", "beneficial change", "#2e8b4f", "#e2f3e7", "#17602f", "#2e8b4f"),
    ("correct → correct", "unchanged", "#5b6b82", "#eef2f7", INK, "#5b6b82"),
    ("wrong → wrong", "unchanged", "#5b6b82", "#eef2f7", INK, "#5b6b82"),
    ("correct → wrong", "harmful change", "#c0392b", "#fae3e0", "#962a1e", "#c0392b"),
]

# geometry (inches; y up)
Y0, Y1 = 0.06, 1.46                       # main panels
BOX1 = (0.04, 1.48)
BOX2 = (1.76, 3.64)
BOX3 = (3.92, 5.36)
OX = (5.72, 7.16)                         # outcome boxes
OH, OGAP = 0.31, 0.053
YB = 1.58                                 # bracket


def panel(ax, x, style, lw=1.2):
    edge, fill, _ = style
    ax.add_patch(FancyBboxPatch((x[0], Y0), x[1] - x[0], Y1 - Y0,
                                boxstyle="round,pad=0,rounding_size=0.07",
                                fc=fill, ec=edge, lw=lw, zorder=2))


def person(ax, cx, cy, color):
    ax.add_patch(Circle((cx, cy + 0.075), 0.055, fc=color, ec="none", zorder=3))
    ax.add_patch(Wedge((cx, cy - 0.105), 0.105, 0, 180, fc=color, ec="none", zorder=3))


def arrow(ax, x0, x1, y):
    ax.add_patch(FancyArrowPatch((x0, y), (x1, y), arrowstyle="-|>", mutation_scale=11,
                                 color=LINE, lw=1.3, shrinkA=0, shrinkB=1, zorder=1))


def arm_panel(ax, x, head, body, foot):
    panel(ax, x, ARM)
    cx = (x[0] + x[1]) / 2
    ax.text(cx, Y1 - 0.14, head, ha="center", va="center", fontsize=FS_HEAD,
            fontweight="bold", color=ARM[2])
    ym = (Y0 + Y1) / 2 + 0.03
    person(ax, x[0] + 0.24, ym, ARM[0])
    ax.text(x[0] + 0.44, ym, body, ha="left", va="center", fontsize=FS_BODY,
            color=INK, linespacing=1.35)
    ax.text(cx, Y0 + 0.14, foot, ha="center", va="center", fontsize=FS_SMALL,
            style="italic", color=SUB)


def main():
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")

    # bracket over the three study stages
    yb = YB
    ax.plot([BOX1[0] + 0.03, BOX1[0] + 0.03, BOX3[1] - 0.03, BOX3[1] - 0.03],
            [yb - 0.06, yb, yb, yb - 0.06], color=LINE, lw=0.9)
    ax.text((BOX1[0] + BOX3[1]) / 2, yb + 0.09,
            "same physician · same question · both conditions",
            ha="center", va="center", fontsize=FS_SMALL, color=SUB)

    # 1. unaided
    arm_panel(ax, BOX1, "UNAIDED", "Physician\nanswers the\nquestion alone", "records answer")

    # 2. intervention
    panel(ax, BOX2, INT, lw=1.5)
    cx = (BOX2[0] + BOX2[1]) / 2
    ax.text(cx, Y1 - 0.14, "INTERVENTION", ha="center", va="center", fontsize=FS_HEAD,
            fontweight="bold", color=INT[2])
    ax.text(cx, 1.065, "CORA answer +\ncited sources shown", ha="center", va="center",
            fontsize=FS_TITLE, fontweight="bold", color=INK, linespacing=1.15)
    for i, (yy, frac) in enumerate([(0.82, 0.80), (0.71, 0.60)]):
        bx0, bw = BOX2[0] + 0.26, (BOX2[1] - BOX2[0] - 0.52) * frac
        ax.add_patch(FancyBboxPatch((bx0, yy - 0.03), bw, 0.06,
                                    boxstyle="round,pad=0,rounding_size=0.03",
                                    fc="#e9b766", ec="none", zorder=3))
        ax.add_patch(Circle((bx0 + bw + 0.07, yy), 0.055, fc=INT[0], ec="none", zorder=4))
        ax.text(bx0 + bw + 0.07, yy, str(i + 1), ha="center", va="center",
                fontsize=FS_SMALL, fontweight="bold", color="white", zorder=5)
    ax.text(cx, 0.445, "physician reviews the\nanswer and its citations", ha="center",
            va="center", fontsize=FS_BODY, color=INK, linespacing=1.2)
    ax.text(cx, Y0 + 0.14, "rates citation support", ha="center", va="center",
            fontsize=FS_SMALL, style="italic", color=SUB)

    # 3. LLM-assisted
    arm_panel(ax, BOX3, "LLM-ASSISTED", "Physician\nre-answers,\nkeeps or revises",
              "records final answer")

    ymid = (Y0 + Y1) / 2
    arrow(ax, BOX1[1], BOX2[0], ymid)
    arrow(ax, BOX2[1], BOX3[0], ymid)

    # outcomes
    total = 4 * OH + 3 * OGAP
    ytop = ymid + total / 2
    ax.text(OX[1], yb + 0.09, "outcome: unaided → LLM-assisted",
            ha="right", va="center", fontsize=FS_SMALL, color=SUB)
    for i, (top, bot, edge, fill, tc, cc) in enumerate(OUTCOMES):
        y = ytop - i * (OH + OGAP) - OH
        ax.add_patch(FancyBboxPatch((OX[0], y), OX[1] - OX[0], OH,
                                    boxstyle="round,pad=0,rounding_size=0.05",
                                    fc=fill, ec=edge, lw=1.1, zorder=2))
        ax.text(OX[0] + 0.08, y + OH * 0.68, top, ha="left", va="center",
                fontsize=FS_BODY, fontweight="bold", color=tc)
        ax.text(OX[0] + 0.08, y + OH * 0.29, bot, ha="left", va="center",
                fontsize=FS_SMALL, color=tc if i in (0, 3) else SUB,
                style="italic" if i in (1, 2) else "normal")
        # S-curve from the LLM-assisted panel to the outcome box
        x0, y0, x1, y1 = BOX3[1], ymid, OX[0], y + OH / 2
        xm = (x0 + x1) / 2
        path = MPath([(x0, y0), (xm, y0), (xm, y1), (x1, y1)],
                     [MPath.MOVETO, MPath.CURVE4, MPath.CURVE4, MPath.CURVE4])
        ax.add_patch(PathPatch(path, fc="none", ec=cc, lw=1.3, zorder=1))

    OUT.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf", "svg"):
        fig.savefig(OUT.with_suffix(f".{ext}"), dpi=600 if ext == "png" else None)
    plt.close(fig)
    print("wrote", OUT.with_suffix(".{png,pdf,svg}"))


if __name__ == "__main__":
    main()
