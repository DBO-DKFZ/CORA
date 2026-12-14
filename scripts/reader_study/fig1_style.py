"""
Shared look for the Fig. 1 schematics (panels a and b), drawn at printed size in points.

  cards     white, hairline border, soft radius; grouping regions are borderless tints
  type      Inter: titles SemiBold ink, labels Medium, descriptions Regular slate;
            nothing under 6 pt (Inter's large x-height reads about 0.5 pt bigger than
            Helvetica at the same size). Inter here has no italic, so none is used.
  colour    one accent per role: CORA = light blue, physician = slate; green / red only
            where they carry meaning (sufficient / not sufficient, beneficial / harmful
            change). Icons sit on a soft disc of their role's tint.
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch

plt.rcParams.update({"font.family": ["Inter", "DejaVu Sans"], "pdf.fonttype": 42,
                     "svg.fonttype": "none"})

FS_TITLE, FS_BODY, FS_SMALL, FS_LABEL = 7.5, 6.5, 6, 6
W_TITLE, W_LABEL = "semibold", "medium"

INK = "#18212f"            # titles, main text
SLATE = "#556072"          # descriptions, secondary text
LINE = "#7b8595"           # arrows
HAIR = "#d4dae2"           # card borders
REGION = "#f3f5f8"         # neutral grouping region
NEUTRAL_SOFT = "#e9edf2"   # icon disc, neutral

CORA = "#2b80c4"           # CORA accent (badges, icons, labels): light blue
CORA_TINT = "#eef6fc"      # CORA region / card fill
CORA_SOFT = "#d9eaf8"      # icon disc, citation bars
CORA_EDGE = "#b6d8f1"
DOC = "#3c4656"            # physician accent: slate, kept apart from CORA
GOOD, GOOD_TINT = "#23855a", "#e8f4ed"
BAD, BAD_TINT = "#c4432f", "#fbebe7"
NEUTRAL_TINT = "#f2f4f7"

LW_CARD, LW_ARROW, LW_ICON = 0.55, 0.75, 0.7
HEAD_L, HEAD_W = 3.4, 1.7


def canvas(w, h):
    fig = plt.figure(figsize=(w / 72, h / 72))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, w); ax.set_ylim(0, h); ax.set_aspect("equal"); ax.axis("off")
    return fig, ax


def card(ax, x, y, w, h, ec=HAIR, fc="white", lw=LW_CARD, r=3.5, ls="-", z=2):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                                ec=ec, fc=fc, lw=lw, ls=ls, zorder=z))


def text(ax, x, y, s, size=FS_BODY, color=INK, weight="normal", ha="center", va="center",
         z=5, **kw):
    return ax.text(x, y, s, fontsize=size, color=color, fontweight=weight,
                   ha=ha, va=va, linespacing=1.2, zorder=z, **kw)


def width(ax, t):
    """Rendered width of a text artist, in points."""
    fig = ax.figure
    return t.get_window_extent(fig.canvas.get_renderer()).width * 72 / fig.dpi


def disc(ax, cx, cy, r, fc, z=4):
    ax.add_patch(Circle((cx, cy), r, fc=fc, ec="none", zorder=z))


def arrow(ax, p0, p1, color=LINE, lw=LW_ARROW, ls="-"):
    """Straight arrow; a dashed one gets a dashed shaft and a solid head."""
    (x0, y0), (x1, y1) = p0, p1
    if ls != "-":
        d = ((x1 - x0) ** 2 + (y1 - y0) ** 2) ** 0.5
        ux, uy = (x1 - x0) / d, (y1 - y0) / d
        xm, ym = x1 - ux * (HEAD_L + 0.4), y1 - uy * (HEAD_L + 0.4)
        ax.plot([x0, xm], [y0, ym], color=color, lw=lw, ls=ls, zorder=4,
                dash_capstyle="round")
        p0 = (xm - ux * 0.5, ym - uy * 0.5)
    ax.add_patch(FancyArrowPatch(p0, p1, color=color, lw=lw, shrinkA=0, shrinkB=0.3,
                                 arrowstyle=f"-|>,head_length={HEAD_L},head_width={HEAD_W}",
                                 mutation_scale=1, zorder=4, joinstyle="miter"))


def badge(ax, x, y, n, color=CORA, r=4.2):
    ax.add_patch(Circle((x, y), r, fc=color, ec="none", zorder=6))
    text(ax, x, y - 0.1, str(n), size=6, color="white", weight="semibold", z=7)


def line(ax, xs, ys, color, lw=LW_ICON, z=5):
    ax.plot(xs, ys, color=color, lw=lw, solid_capstyle="round", solid_joinstyle="round",
            zorder=z)


def check_text_fits(fig):
    """Warn about any label that runs past the panel edge, and report the smallest size."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    sizes = []
    for t in fig.findobj(plt.Text):
        if not t.get_text():
            continue
        sizes.append(t.get_fontsize())
        bb = t.get_window_extent(r)
        if bb.x0 < 0 or bb.y0 < 0 or bb.x1 > fig.bbox.x1 or bb.y1 > fig.bbox.y1:
            print(f"  warning: {t.get_text()!r} extends past the panel edge")
    print(f"  font sizes: {min(sizes):g}-{max(sizes):g} pt")


def save(fig, out, w, h):
    check_text_fits(fig)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out.with_suffix(".pdf"))
    fig.savefig(out.with_suffix(".svg"))
    fig.savefig(out.with_suffix(".png"), dpi=600)
    plt.close(fig)
    print(f"wrote {out}.{{pdf,svg,png}} ({w} x {h} pt)")
