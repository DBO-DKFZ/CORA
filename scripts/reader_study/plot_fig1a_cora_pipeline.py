"""
Fig 1a: CORA architecture and agentic retrieval loop.

  Input -> 1 Plan -> [2 Retrieve -> 3 Critique --not sufficient--> 4 Refine query -> 2]
        --sufficient--> Output;  offline: knowledge corpus -> embeddings & vector index -> 2

Same content and wording as the panel in the manuscript Google Doc, redrawn as vector at
its printed size: the full usable width of the Fig. 1 table row (494 pt). Style shared
with Fig. 1b (fig1_style.py): Inter, white cards with hairline borders, CORA's steps
numbered in its light-blue accent with icons on tinted discs, the retrieval loop and the
offline indexing as borderless tinted regions, green / red only for the sufficient /
not-sufficient branches; text 6 pt or larger.

Geometry is in points (x right, y up), so every size below is the printed size.

Writes PDF + SVG + PNG (600 dpi) to plots/final/fig1a_cora_pipeline.

Usage:
  python scripts/reader_study/plot_fig1a_cora_pipeline.py
"""

import math
from pathlib import Path

from matplotlib.patches import Arc, Circle, Ellipse, Polygon

from fig1_style import (BAD, CORA, CORA_SOFT, CORA_TINT, FS_BODY, FS_LABEL, FS_SMALL,
                        FS_TITLE, GOOD, LW_ICON, NEUTRAL_SOFT, REGION, SLATE, W_TITLE, arrow,
                        badge, canvas, card, disc, line, save, text, width)

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "plots/final/fig1a_cora_pipeline"

W, H = 494, 146

Y0, BH = 46, 55                       # main row: bottom, height
BOXES = {"input": (1, 66), "plan": (81, 88), "retrieve": (189, 88),
         "critique": (293, 88), "output": (427, 66)}            # name: (x, w)
YM = Y0 + BH / 2
LOOP = (181, 40, 208, 104)             # x, y, w, h
RF = (256, 114, 127, 24)              # refine card: x, y, w, h
BAND = (1, 1, 318, 36)                # offline indexing region
CORPUS = (6, 4, 160, 20)
INDEX = (189, 4, 124, 20)
DASH = (0, (2.4, 1.6))


# ---------------- icons (s = icon height, centred on cx, cy) ----------------
def icon_person_question(ax, cx, cy, s, c, bg):
    px = cx - 0.2 * s
    ax.add_patch(Circle((px, cy + 0.1 * s), 0.15 * s, fill=False, ec=c, lw=LW_ICON, zorder=5))
    ax.add_patch(Arc((px, cy - 0.48 * s), 0.6 * s, 0.8 * s, theta1=0, theta2=180, ec=c,
                     lw=LW_ICON, zorder=5))
    bx, by, bw, bh = cx + 0.04 * s, cy + 0.08 * s, 0.44 * s, 0.38 * s
    card(ax, bx, by, bw, bh, ec=c, fc=bg, lw=LW_ICON, r=0.08 * s, z=5)
    line(ax, [bx + 0.06 * s, bx + 0.02 * s, bx + 0.15 * s], [by, by - 0.1 * s, by], c)
    text(ax, bx + bw / 2, by + bh / 2 - 0.2, "?", size=0.34 * s, color=c, weight="semibold")


def icon_clipboard(ax, cx, cy, s, c, bg):
    w, h = 0.6 * s, 0.82 * s
    card(ax, cx - w / 2, cy - h / 2, w, h, ec=c, fc=bg, lw=LW_ICON, r=0.08 * s, z=5)
    card(ax, cx - 0.13 * s, cy + h / 2 - 0.07 * s, 0.26 * s, 0.13 * s, ec=c, fc=bg, lw=LW_ICON,
         r=0.03 * s, z=6)
    for dy in (0.15, -0.03, -0.21):
        y = cy + dy * s
        line(ax, [cx - 0.18 * s, cx - 0.13 * s, cx - 0.05 * s], [y, y - 0.05 * s, y + 0.05 * s], c)
        line(ax, [cx + 0.0 * s, cx + 0.18 * s], [y, y], c)


def icon_doc_search(ax, cx, cy, s, c, bg):
    x0, y0, w, h, f = cx - 0.38 * s, cy - 0.42 * s, 0.52 * s, 0.82 * s, 0.16 * s
    ax.add_patch(Polygon([(x0, y0), (x0 + w, y0), (x0 + w, y0 + h - f), (x0 + w - f, y0 + h),
                          (x0, y0 + h)], closed=True, fc=bg, ec=c, lw=LW_ICON,
                         joinstyle="round", zorder=5))
    for dy in (0.62, 0.47, 0.32):
        line(ax, [x0 + 0.1 * s, x0 + 0.3 * s], [y0 + dy * s] * 2, c)
    lx, ly, r = cx + 0.12 * s, cy - 0.08 * s, 0.19 * s
    ax.add_patch(Circle((lx, ly), r, fc=bg, ec=c, lw=LW_ICON, zorder=6))
    line(ax, [lx + 0.7 * r, lx + 1.8 * r], [ly - 0.7 * r, ly - 1.8 * r], c, LW_ICON * 1.5, z=6)


def icon_scale(ax, cx, cy, s, c, bg):
    top, base = cy + 0.36 * s, cy - 0.42 * s
    line(ax, [cx, cx], [base, top], c)
    line(ax, [cx - 0.2 * s, cx + 0.2 * s], [base, base], c)
    line(ax, [cx - 0.4 * s, cx + 0.4 * s], [top - 0.06 * s] * 2, c)
    for sx in (-1, 1):
        hx, py = cx + sx * 0.36 * s, cy - 0.1 * s
        line(ax, [hx - 0.13 * s, hx, hx + 0.13 * s], [py, top - 0.06 * s, py], c, LW_ICON * 0.8)
        ax.add_patch(Arc((hx, py), 0.3 * s, 0.22 * s, theta1=180, theta2=360, ec=c,
                         lw=LW_ICON, zorder=5))
        line(ax, [hx - 0.15 * s, hx + 0.15 * s], [py, py], c)


def icon_list(ax, cx, cy, s, c, bg):
    w, h = 0.8 * s, 0.74 * s
    card(ax, cx - w / 2, cy - h / 2, w, h, ec=c, fc=bg, lw=LW_ICON, r=0.08 * s, z=5)
    for dy in (0.19, 0, -0.19):
        y = cy + dy * s
        ax.add_patch(Circle((cx - 0.22 * s, y), 0.055 * s, fc=c, ec="none", zorder=6))
        line(ax, [cx - 0.1 * s, cx + 0.26 * s], [y, y], c)


def icon_layers(ax, cx, cy, s, c, bg):
    w, h = 0.48 * s, 0.19 * s
    for k, dy in enumerate((-0.22, -0.03, 0.16)):
        y = cy + dy * s
        ax.add_patch(Polygon([(cx - w, y), (cx, y - h), (cx + w, y), (cx, y + h)], closed=True,
                             fc=bg, ec=c, lw=LW_ICON, joinstyle="round", zorder=5 + k))


def icon_database(ax, cx, cy, s, c, bg):
    w, eh, top, bot = 0.6 * s, 0.2 * s, cy + 0.3 * s, cy - 0.3 * s
    ax.add_patch(Ellipse((cx, top), w, eh, fc=bg, ec=c, lw=LW_ICON, zorder=5))
    for y in (cy, bot):
        ax.add_patch(Arc((cx, y), w, eh, theta1=180, theta2=360, ec=c, lw=LW_ICON, zorder=5))
    line(ax, [cx - w / 2] * 2, [bot, top], c)
    line(ax, [cx + w / 2] * 2, [bot, top], c)


# ---------------- panel ----------------
def fit(ax, t, room):
    if width(ax, t) > room:
        print(f"  warning: {t.get_text()!r} is {width(ax, t):.1f} pt wide, room {room:.1f}")


def titled(ax, cx, y, title, n=None, size=FS_TITLE):
    """Title centred on cx; with a step number, badge + title are centred as a unit."""
    if n is None:
        text(ax, cx, y, title, size=size, weight=W_TITLE)
        return
    t = text(ax, 0, y, title, size=size, weight=W_TITLE, ha="left")
    gap, r = 3, 4.2
    x0 = cx - (2 * r + gap + width(ax, t)) / 2
    badge(ax, x0 + r, y, n)
    t.set_position((x0 + 2 * r + gap, y))


def step(ax, name, title, body, icon, n=None):
    x, w = BOXES[name]
    card(ax, x, Y0, w, BH)
    cx, top = x + w / 2, Y0 + BH
    titled(ax, cx, top - 8.5, title, n)
    c, bg = (CORA, CORA_SOFT) if n else (SLATE, NEUTRAL_SOFT)
    disc(ax, cx, top - 25, 9.5, bg)
    icon(ax, cx, top - 25, 13.5, c, bg)
    fit(ax, text(ax, cx, Y0 + 10, body, color=SLATE), w - 6)


def region(ax, x, y, w, h, fc, label, color):
    card(ax, x, y, w, h, ec="none", fc=fc, r=5, z=0)
    text(ax, x + 6, y + h - 6.5, label, size=FS_LABEL, color=color, weight=W_TITLE, ha="left")


def draw():
    fig, ax = canvas(W, H)

    lx, ly, lw, lh = LOOP
    region(ax, lx, ly, lw, lh, CORA_TINT, "Agentic retrieval loop", CORA)

    step(ax, "input", "Input", "Clinical question", icon_person_question)
    step(ax, "plan", "Plan", "Identify the\ninformation needed", icon_clipboard, 1)
    step(ax, "retrieve", "Retrieve", "Search the curated\nknowledge corpus", icon_doc_search, 2)
    step(ax, "critique", "Critique", "Is the evidence\nsufficient?", icon_scale, 3)
    step(ax, "output", "Output", "Answer with\nsource citations", icon_list)

    # refine query
    rx, ry, rw, rh = RF
    card(ax, rx, ry, rw, rh)
    badge(ax, rx + 9.5, ry + rh / 2, 4)
    text(ax, rx + 18, ry + rh - 7.5, "Refine query", size=FS_TITLE, weight=W_TITLE, ha="left")
    fit(ax, text(ax, rx + 18, ry + 6.5, "Reformulate or decompose the query", size=FS_SMALL,
                 color=SLATE, ha="left"), rw - 21)

    # main row
    order = ["input", "plan", "retrieve", "critique"]
    for a, b in zip(order, order[1:]):
        arrow(ax, (sum(BOXES[a]) + 1, YM), (BOXES[b][0] - 1, YM))
    arrow(ax, (sum(BOXES["critique"]) + 1, YM), (BOXES["output"][0] - 1, YM), color=GOOD)
    text(ax, (sum(BOXES["critique"]) + BOXES["output"][0]) / 2 + 3, YM + 5, "Sufficient",
         size=FS_SMALL, color=GOOD, weight=W_TITLE)

    # loop: critique --not sufficient--> refine --> retrieve
    xu = sum(BOXES["critique"]) - 20
    arrow(ax, (xu, Y0 + BH + 1), (xu, ry - 1), color=BAD, ls=DASH)
    text(ax, xu - 3.5, (Y0 + BH + ry) / 2, "Not sufficient", size=FS_SMALL, color=BAD,
         weight=W_TITLE, ha="right")
    xd = rx + 9.5
    arrow(ax, (xd, ry - 1), (xd, Y0 + BH + 1), color=CORA, ls=DASH)

    # offline indexing
    bx, by, bw, bh = BAND
    region(ax, bx, by, bw, bh, REGION, "Offline indexing", SLATE)
    for (x, y, w, h), icon, title, body in (
            (CORPUS, icon_layers, "Curated clinical knowledge corpus",
             "Guidelines · Textbooks · Case reports"),
            (INDEX, icon_database, "Embeddings & vector index",
             "Embedded and stored for retrieval")):
        card(ax, x, y, w, h)
        disc(ax, x + 10.5, y + h / 2, 7.2, NEUTRAL_SOFT)
        icon(ax, x + 10.5, y + h / 2, 11, SLATE, NEUTRAL_SOFT)
        fit(ax, text(ax, x + 21, y + h - 6.3, title, size=FS_BODY, weight=W_TITLE, ha="left"),
            w - 24)
        fit(ax, text(ax, x + 21, y + 5.6, body, size=FS_SMALL, color=SLATE, ha="left"), w - 24)
    arrow(ax, (sum(CORPUS[::2]) + 1, CORPUS[1] + CORPUS[3] / 2),
          (INDEX[0] - 1, INDEX[1] + INDEX[3] / 2))
    xr = BOXES["retrieve"][0] + BOXES["retrieve"][1] / 2
    arrow(ax, (xr, INDEX[1] + INDEX[3] + 1), (xr, Y0 - 1), ls=DASH)
    return fig


if __name__ == "__main__":
    save(draw(), OUT, W, H)
