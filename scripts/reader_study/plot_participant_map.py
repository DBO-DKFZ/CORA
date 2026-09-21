"""
Supplementary figure: geographic distribution of the reader-study physicians.

Affiliations were collected outside Jotform and are NOT keyed to PID, so this
figure is descriptive only -- it cannot be joined to per-physician accuracy.
42 of the 45 completers supplied an affiliation.

Panels: (A) world choropleth, (B) Europe inset, (C) ranked bar by country.

Usage:
  python scripts/reader_study/plot_participant_map.py \
      --affiliations results/dermatology/reader_study/affiliations.txt \
      --countries    scripts/reader_study/ne_110m_admin_0_countries.shp \
      --out          results/dermatology/reader_study/fig_participant_map
"""

import argparse
import collections
from pathlib import Path

import geopandas as gpd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import Patch

# ── Sequential blue ramp, ordinal steps (validated: monotone L, dL >= 0.06,
# light end 2.06:1 on surface, single hue 4deg spread). Only four counts occur in
# the data (1, 2, 4, 11), so each swatch is labelled with its exact value rather
# than a range -- no reader has to guess what a bin covers.
RAMP = ["#86b6ef", "#3987e5", "#256abf", "#0d366b"]
BINS = [1, 2, 4, 11]
SURFACE = "#fcfcfb"
NO_DATA = "#ececea"  # countries with no participant
EDGE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
GRID = "#d8d7d3"

# Country strings as written by participants -> Natural Earth ADMIN.
CANON = {"Macedonia": "North Macedonia", "Republic of North Macedonia": "North Macedonia"}

# Countries framing the panel-b zoom (every European/W-Asian participant country).
EURO_PANEL = [
    "Finland", "Sweden", "Latvia", "Poland", "Germany", "Belgium", "Switzerland",
    "Austria", "Hungary", "Croatia", "North Macedonia", "Bulgaria", "Greece",
    "Turkey",
]


def parse_countries(path):
    """One affiliation per line; country = text after the last comma.

    A few participants listed two affiliations joined by ' AND '; only the first
    is used, since the participant is counted once.
    """
    counts = collections.Counter()
    n = 0
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        n += 1
        country = line.split(" AND ")[0].rsplit(",", 1)[-1].strip()
        counts[CANON.get(country, country)] += 1
    # Return a PLAIN dict: Series.map() on a Counter yields 0 (not NaN) for
    # unmatched keys, because Counter.__missing__ returns 0 -- which would drop
    # every non-participating country into the lowest colour bin.
    return dict(counts), n


def style():
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Inter", "Helvetica Neue", "Arial", "DejaVu Sans"],
        "font.size": 9,
        "axes.edgecolor": GRID,
        "axes.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
    })


def panel_label(fig, x, y, text):
    """Panel letters live at figure level.

    A map axes uses aspect='equal' with adjustable='box', so matplotlib shrinks
    the axes box to fit the projection -- ax.set_title(loc='left') would then sit
    at the shrunken box edge and drift inward, misaligning the panel letters.
    """
    fig.text(x, y, text, ha="left", va="top", fontsize=10, color=INK)


def draw_map(ax, world, crs, extent=None, title=None):
    w = world.to_crs(crs)
    cmap = ListedColormap(RAMP)
    norm = BoundaryNorm([0.5, 1.5, 3.0, 6.0, 12.0], cmap.N)

    w[w.n.isna()].plot(ax=ax, color=NO_DATA, edgecolor=EDGE, linewidth=0.4)
    has = w[w.n.notna()]
    if len(has):
        has.plot(ax=ax, column="n", cmap=cmap, norm=norm, edgecolor=EDGE, linewidth=0.5)

    if extent is not None:
        ax.set_xlim(extent[0], extent[1])
        ax.set_ylim(extent[2], extent[3])
    ax.set_axis_off()
    if title:
        ax.set_title(title, loc="left", fontsize=10, color=INK, pad=6)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--affiliations", default="results/dermatology/reader_study/affiliations.txt")
    ap.add_argument("--countries", required=True, help="Natural Earth admin_0 shapefile")
    ap.add_argument("--out", default="results/dermatology/reader_study/fig_participant_map")
    args = ap.parse_args()

    counts, n_affil = parse_countries(args.affiliations)
    n_phys = sum(counts.values())

    world = gpd.read_file(args.countries)
    world = world[world.ADMIN != "Antarctica"].copy()
    world["n"] = world.ADMIN.map(counts)

    unmatched = set(counts) - set(world.ADMIN)
    if unmatched:
        raise SystemExit(f"country names not in Natural Earth ADMIN: {sorted(unmatched)}")

    style()
    fig = plt.figure(figsize=(13, 7.2))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.85, 1], height_ratios=[1.0, 1.0],
                          wspace=0.04, hspace=0.03,
                          left=0.01, right=0.975, top=0.885, bottom=0.055)

    # ── A: world, Robinson ────────────────────────────────────────────────────
    ax_w = fig.add_subplot(gs[0, 0])
    draw_map(ax_w, world, "+proj=robin")
    panel_label(fig, 0.012, 0.905, "a   Worldwide distribution")

    # ── B: Europe, LAEA (EPSG:3035). Extent is derived from the participating
    # countries themselves (padded) so nothing is clipped by a hard-coded box --
    # Turkey in particular sits far east of a conventional "Europe" frame.
    ax_e = fig.add_subplot(gs[1, 0])
    euro = world[world.ADMIN.isin(EURO_PANEL)].to_crs("EPSG:3035")
    x0, y0, x1, y1 = euro.total_bounds
    padx, pady = (x1 - x0) * 0.06, (y1 - y0) * 0.06
    draw_map(ax_e, world, "EPSG:3035",
             extent=(x0 - padx, x1 + padx, y0 - pady, y1 + pady))
    # Deliberately NOT stretched to fill the cell width: widening the x-range to
    # the box aspect drags in Russia and Central Asia and shrinks the countries the
    # panel exists to show. Centred with side margins keeps the detail legible.
    panel_label(fig, 0.012, 0.475, "b   Europe and Western Asia (detail)")

    # ── C: ranked bar ─────────────────────────────────────────────────────────
    ax_b = fig.add_subplot(gs[:, 1])
    # Descending by count, alphabetical within ties, then reversed so barh (which
    # fills bottom-up) reads largest-at-top with ties alphabetical top-down.
    order = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[::-1]
    labels = [k for k, _ in order]
    vals = [v for _, v in order]
    colors = [RAMP[sum(v > b for b in BINS[:-1])] for v in vals]

    ax_b.barh(range(len(vals)), vals, color=colors, height=0.62)
    ax_b.set_yticks(range(len(vals)), labels, fontsize=8.5, color=INK)
    ax_b.set_xlabel("Physicians", fontsize=9, color=INK_2)
    ax_b.set_xlim(0, max(vals) * 1.14)
    ax_b.set_xticks(range(0, max(vals) + 1, 2))
    ax_b.tick_params(axis="x", colors=INK_2, labelsize=8.5)
    ax_b.tick_params(axis="y", length=0)
    ax_b.xaxis.grid(True, color=GRID, linewidth=0.6, alpha=0.7)
    ax_b.set_axisbelow(True)
    ax_b.spines["left"].set_color(GRID)
    ax_b.spines["bottom"].set_visible(False)
    for i, v in enumerate(vals):  # direct-label every bar: 21 short integers
        ax_b.text(v + max(vals) * 0.02, i, str(v), va="center",
                  fontsize=8.5, color=INK_2)
    panel_label(fig, 0.655, 0.905, f"c   Physicians per country (n = {n_phys})")

    # ── legend, placed inside the map over empty South-Pacific ocean so it can
    # never collide with the panel-b title. Identity is never colour-alone: panel
    # c names and labels every country.
    handles = [Patch(facecolor=c, edgecolor=EDGE, label=str(v))
               for c, v in zip(RAMP, BINS)]
    handles.append(Patch(facecolor=NO_DATA, edgecolor=EDGE, label="none"))
    leg = ax_w.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.005, 0.0),
                      ncol=1, frameon=False, fontsize=8, handlelength=1.0,
                      handleheight=1.0, labelspacing=0.42, labelcolor=INK_2,
                      title="Physicians", title_fontsize=8, alignment="left")
    leg.get_title().set_color(INK_2)

    fig.text(0.012, 0.975,
             f"Geographic distribution of participating physicians",
             ha="left", va="top", fontsize=12.5, color=INK)
    fig.text(0.012, 0.941,
             f"{n_phys} of 45 physicians who completed the study reported an "
             f"affiliation, spanning {len(counts)} countries",
             ha="left", va="top", fontsize=9.5, color=INK_2)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(f"{out}.{ext}", dpi=400 if ext == "png" else None,
                    bbox_inches="tight")
    print(f"wrote {out}.png / {out}.pdf  ({n_phys} physicians, {len(counts)} countries)")

    for c, k in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])):
        print(f"  {k:>3}  {c}")


if __name__ == "__main__":
    main()
