"""
Fig 1b (print version): reader-study design schematic.

  Unaided -> Intervention (CORA answer + cited sources) -> LLM-assisted -> 4 outcomes

Drawn at its printed size: the full usable width of the Fig. 1 table row (494 pt).
Style shared with Fig. 1a (fig1_style.py): Inter, physician steps in slate with the person
on a neutral disc, CORA's intervention in its light-blue accent, outcome cards tinted with
an accent stripe, green / red only for beneficial / harmful change; text 6 pt or larger.

Geometry is in points (x right, y up), so every size below is the printed size.

Writes PDF + SVG + PNG (600 dpi) to plots/final/fig1b_study_design_print.

Usage:
  python scripts/reader_study/plot_fig1b_study_design_print.py
"""

from pathlib import Path

from matplotlib.patches import Arc, Circle, FancyBboxPatch, PathPatch
from matplotlib.path import Path as MPath

from fig1_style import (BAD, BAD_TINT, CORA, CORA_EDGE, CORA_SOFT, CORA_TINT, DOC, FS_BODY,
                        FS_LABEL, FS_SMALL, FS_TITLE, GOOD, GOOD_TINT, HAIR, LINE, LW_ARROW,
                        NEUTRAL_SOFT, NEUTRAL_TINT, SLATE, W_TITLE, arrow, badge, canvas, card,
                        disc, line, save, text)

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "plots/final/fig1b_study_design_print"

W, H = 494, 102

Y0, Y1 = 2, 82                        # phase cards, bottom / top
UNAIDED = (1, 104)                    # x0, x1
INTERV = (122, 252)
ASSIST = (270, 373)
OX = (398, 493)                       # outcome cards
OH, OGAP = 18.25, 2.33
YB = 89                               # bracket
YA = 43                               # arrow / curve height
OUTCOMES = [  # top line, bottom line, fill, bottom-line colour, curve colour
    ("wrong → correct", "beneficial change", GOOD_TINT, GOOD, GOOD),
    ("correct → correct", "stayed correct", NEUTRAL_TINT, SLATE, LINE),
    ("wrong → wrong", "stayed incorrect", NEUTRAL_TINT, SLATE, LINE),
    ("correct → wrong", "harmful change", BAD_TINT, BAD, BAD),
]


def person(ax, cx, cy, s, c, lw=0.8):
    """Outline person, as in Fig. 1a; s = height."""
    ax.add_patch(Circle((cx, cy + 0.2 * s), 0.17 * s, fill=False, ec=c, lw=lw, zorder=5))
    ax.add_patch(Arc((cx, cy - 0.5 * s), 0.7 * s, 0.9 * s, theta1=0, theta2=180, ec=c, lw=lw,
                     zorder=5))


def frame(ax, xs, header, color, foot, **kw):
    """Phase card: small-caps header, hairline above a one-line footnote."""
    card(ax, xs[0], Y0, xs[1] - xs[0], Y1 - Y0, **kw)
    cx = (xs[0] + xs[1]) / 2
    text(ax, cx, Y1 - 8.5, header, size=FS_LABEL, color=color, weight=W_TITLE)
    line(ax, [xs[0] + 7, xs[1] - 7], [Y0 + 13.5] * 2, kw.get("ec", HAIR), lw=0.5, z=3)
    text(ax, cx, Y0 + 7, foot, size=FS_SMALL, color=SLATE)
    return cx


def phase(ax, xs, header, body, foot):
    frame(ax, xs, header, DOC, foot)
    disc(ax, xs[0] + 16, YA + 1, 10, NEUTRAL_SOFT)
    person(ax, xs[0] + 16, YA + 0.5, 15, DOC)
    text(ax, xs[0] + 31, YA + 1, body, ha="left")


def draw():
    fig, ax = canvas(W, H)

    phase(ax, UNAIDED, "UNAIDED", "Physician answers\nthe question alone", "records answer")
    phase(ax, ASSIST, "LLM-ASSISTED", "Physician re-answers,\nkeeps or revises",
          "records final answer")

    # intervention (CORA)
    cx = frame(ax, INTERV, "INTERVENTION", CORA, "rates citation support", ec=CORA_EDGE,
               fc=CORA_TINT)
    text(ax, cx, 59.5, "CORA answer +\ncited sources shown", size=FS_TITLE, weight=W_TITLE)
    for k, (w, y) in enumerate(((60, 45), (46, 39))):     # citation bars with badges
        x0 = cx - 35
        ax.add_patch(FancyBboxPatch((x0, y - 1.5), w, 3, boxstyle="round,pad=0,rounding_size=1.5",
                                    fc=CORA_EDGE, ec="none", zorder=4))
        badge(ax, x0 + w + 4.8, y, k + 1, r=3.5)
    text(ax, cx, 25.5, "Physician reviews the\nanswer and its citations")

    arrow(ax, (UNAIDED[1] + 1, YA), (INTERV[0] - 1, YA))
    arrow(ax, (INTERV[1] + 1, YA), (ASSIST[0] - 1, YA))

    # bracket over the three phases
    xb0, xb1 = UNAIDED[0] + 2, ASSIST[1] - 2
    ax.plot([xb0, xb0, xb1, xb1], [YB - 3, YB, YB, YB - 3], color=HAIR, lw=0.7, zorder=3,
            solid_joinstyle="round", solid_capstyle="round")
    text(ax, (xb0 + xb1) / 2, YB + 6, "same physician · same question · both conditions",
         size=FS_SMALL, color=SLATE)

    # outcomes
    text(ax, OX[1], YB + 6, "outcome: unaided → LLM-assisted", size=FS_SMALL, color=SLATE,
         ha="right")
    for k, (l1, l2, fc, c2, cc) in enumerate(OUTCOMES):
        y1 = Y1 - k * (OH + OGAP)
        y0 = y1 - OH
        card(ax, OX[0], y0, OX[1] - OX[0], OH, ec="none", fc=fc, r=2.5)
        ax.add_patch(FancyBboxPatch((OX[0], y0), 2, OH, boxstyle="round,pad=0,rounding_size=1",
                                    fc=cc if c2 != SLATE else HAIR, ec="none", zorder=3))
        text(ax, OX[0] + 6.5, y1 - 5.4, l1, weight=W_TITLE, ha="left")
        text(ax, OX[0] + 6.5, y0 + 4.8, l2, size=FS_SMALL, color=c2, ha="left",
             weight="normal" if c2 == SLATE else W_TITLE)
        ym = (y0 + y1) / 2
        sx, xm = ASSIST[1] + 0.5, (ASSIST[1] + OX[0]) / 2
        path = MPath([(sx, YA), (xm, YA), (xm, ym), (OX[0] - 5, ym)],
                     [MPath.MOVETO, MPath.CURVE4, MPath.CURVE4, MPath.CURVE4])
        ax.add_patch(PathPatch(path, fc="none", ec=cc, lw=LW_ARROW, zorder=3,
                               capstyle="round"))
        arrow(ax, (OX[0] - 5.5, ym), (OX[0] - 1, ym), color=cc)
    return fig


if __name__ == "__main__":
    save(draw(), OUT, W, H)
