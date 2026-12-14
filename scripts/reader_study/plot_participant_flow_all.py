"""
Participant flow across all four reader studies (dermatology, gastroenterology,
urology, ophthalmology) in one figure.

A root node (every physician analysed) feeds one column per specialty. Each
specialty node carries a spine that drops down past its arms, with an elbow out
to each arm box -- the same visual language as plot_participant_flow.py and
plot_item_flow.py, so the figures read as one set.

Only completed-and-analysed counts are shown. Invitation and registration counts
are not recorded in the repo for the three newer studies, so no upstream boxes
are drawn for any study. (The dermatology-only figure, plot_participant_flow.py,
keeps its invited/registered chain.)

Everything is read from the data:
  n physicians       unique pids in each arm's responses CSV (participant IDs
                     are disjoint across arms and specialties)
  paired decisions   rows in that CSV (one per physician x case; each holds a
                     pre- and post-AI answer)
  role mix           the self-reported role column: "... resident" -> resident,
                     "Retired" -> retired, anything else -> specialist
  blocks             groups answered vs group_* folders the arm was built from

Writes a PNG (slides, preprints) and a PDF (vector, manuscript). No title or
caption -- the manuscript supplies both.

Usage:
  python scripts/reader_study/plot_participant_flow_all.py
  python scripts/reader_study/plot_participant_flow_all.py --merge-arms   # specialties -> one node, no arms
  python scripts/reader_study/plot_participant_flow_all.py --out plots/reader_study/participant_flow_all --dpi 400
"""

import argparse
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

# (specialty, display name, reader noun, [(arm label, responses csv, folder with group_* block folders)])
STUDIES = [
    ("dermatology", "Dermatology", "Dermatologists", [
        ("MCQ arm", "results/dermatology/reader_study/responses.csv",
         "reader_studies/dermatology/materials/en"),
    ]),
    ("gastroenterology", "Gastroenterology", "Gastroenterologists", [
        ("MCQ arm", "results/gastroenterology/reader_study/mcq/gastroenterology_mcq_responses.csv",
         "reader_studies/gastroenterology/mcq/4_final"),
        ("Ranking arm", "results/gastroenterology/reader_study/ranking/gastroenterology_ranking_responses.csv",
         "reader_studies/gastroenterology/ranking/4_final"),
    ]),
    ("urology", "Urology", "Urologists", [
        ("MCQ arm", "results/urology/reader_study/mcq/urology_mcq_responses.csv",
         "reader_studies/urology/mcq/4_final"),
        ("Ranking arm", "results/urology/reader_study/ranking/urology_ranking_responses.csv",
         "reader_studies/urology/ranking/4_final"),
    ]),
    ("ophthalmology", "Ophthalmology", "Ophthalmologists", [
        ("MCQ arm", "results/ophthalmology/reader_study/mcq/ophthalmology_mcq_responses.csv",
         "reader_studies/ophthalmology/mcq/4_final"),
        ("Ranking arm", "results/ophthalmology/reader_study/ranking/ophthalmology_ranking_responses.csv",
         "reader_studies/ophthalmology/ranking/4_final"),
    ]),
]

# Same palette as plot_participant_flow.py.
SPINE = "#9aa4b2"
NODE_BG, NODE_FG, NODE_SUB = "#2b323d", "#f2f4f7", "#b3bcc9"
KEEP_BG, KEEP_FG, KEEP_SUB = "#0d5f52", "#eaf7f3", "#a3d3c8"

# Geometry in inches (axes scaled 1:1 to the figure).
W = 14.0
MARGIN = 0.15
COL_GAP = 0.30
COL_W = (W - 2 * MARGIN - 3 * COL_GAP) / 4
ARM_INDENT = 0.32          # arm boxes sit right of the specialty spine
STEM_DX = 0.16             # spine x, measured from the column's left edge
ROOT_H, SPEC_H, ARM_H = 0.78, 0.78, 1.18
V_GAP = 0.42
PAD_X = 0.16


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", default=None,
                   help="default plots/reader_study/participant_flow_all[_merged]")
    p.add_argument("--merge-arms", action="store_true",
                   help="ignore arms: the four specialties flow into one analysed node")
    p.add_argument("--dpi", type=int, default=400)
    return p.parse_args()


def role_class(role):
    r = str(role).lower()
    if "resident" in r:
        return "resident"
    if "retired" in r:
        return "retired"
    return "specialist"


def plural(n, word):
    return f"{n} {word}" + ("" if n == 1 else "s")


def arm_stats(csv, truth_dir):
    d = pd.read_csv(csv)
    people = d.drop_duplicates("pid")
    roles = Counter(people["role"].map(role_class))
    built = sum(1 for g in Path(truth_dir).glob("group_*") if g.is_dir())
    if built == 0:
        raise SystemExit(f"no group_* folders in {truth_dir}")
    return dict(n=people["pid"].nunique(), rows=len(d), roles=roles, mix=role_mix(roles),
                used=d["group"].nunique(), built=built)


def role_mix(roles):
    return " · ".join(plural(int(roles[k]), k) for k in ("specialist", "resident", "retired")
                      if roles.get(k, 0))


def fmt(n):
    return f"{n:,}"


def arrow(ax, p0, p1):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=12,
                                 shrinkA=0, shrinkB=0, color=SPINE,
                                 linewidth=1.3, zorder=1))


def line(ax, xs, ys):
    ax.plot(xs, ys, color=SPINE, linewidth=1.3, zorder=1, solid_capstyle="butt")


def draw_box(ax, x0, yt, w, h, title, lines, *, bg, fg, sub, title_size=11.5):
    """Box with its top-left corner at (x0, yt); y grows downward."""
    ax.add_patch(FancyBboxPatch((x0, yt), w, h, boxstyle="round,pad=0,rounding_size=0.07",
                                facecolor=bg, edgecolor="none", zorder=2))
    ax.text(x0 + PAD_X, yt + 0.25, title, color=fg, fontsize=title_size,
            fontweight="semibold", va="center", zorder=3)
    for i, txt in enumerate(lines):
        ax.text(x0 + PAD_X, yt + 0.52 + 0.23 * i, txt, color=sub, fontsize=8.4,
                family="monospace", va="center", zorder=3)


def build_merged(stats):
    """Four specialty boxes converging into one analysed node; arms ignored."""
    specs = []
    for _, name, noun, arms in stats:
        roles = sum((s["roles"] for _, s in arms), Counter())
        specs.append(dict(noun=noun, n=sum(s["n"] for _, s in arms),
                          rows=sum(s["rows"] for _, s in arms), roles=roles))
    all_roles = sum((s["roles"] for s in specs), Counter())
    n_total = sum(s["n"] for s in specs)
    rows_total = sum(s["rows"] for s in specs)

    spec_h, end_h, gap = 1.00, 1.00, 0.70
    y_spec = MARGIN
    y_bus = y_spec + spec_h + gap / 2
    y_end = y_spec + spec_h + gap
    H = y_end + end_h + MARGIN

    fig = plt.figure(figsize=(W, H), facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(H, 0)
    ax.axis("off")

    col_x0 = [MARGIN + i * (COL_W + COL_GAP) for i in range(4)]
    for x0, s in zip(col_x0, specs):
        draw_box(ax, x0, y_spec, COL_W, spec_h, s["noun"],
                 [f"n = {s['n']} · {fmt(s['rows'])} paired decisions", role_mix(s["roles"])],
                 bg=NODE_BG, fg=NODE_FG, sub=NODE_SUB)
        xm = x0 + COL_W / 2
        line(ax, [xm, xm], [y_spec + spec_h, y_bus])
    line(ax, [col_x0[0] + COL_W / 2, col_x0[-1] + COL_W / 2], [y_bus, y_bus])
    arrow(ax, (W / 2, y_bus), (W / 2, y_end))

    draw_box(ax, MARGIN, y_end, W - 2 * MARGIN, end_h,
             "Completed the study and analysed",
             [f"n = {n_total} · {fmt(rows_total)} paired decisions · {len(specs)} specialties",
              role_mix(all_roles)],
             bg=KEEP_BG, fg=KEEP_FG, sub=KEEP_SUB, title_size=12)

    for s in specs:
        print(f"{s['noun']:20s} n={s['n']:3d} rows={s['rows']:4d}  {role_mix(s['roles'])}")
    print(f"total n={n_total} rows={rows_total}  {role_mix(all_roles)}")
    return fig


def save(fig, out, dpi):
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    png, pdf = out.with_suffix(".png"), out.with_suffix(".pdf")
    fig.savefig(png, dpi=dpi, facecolor="white")
    fig.savefig(pdf, facecolor="white")
    plt.close(fig)
    print(f"wrote {png} ({dpi} dpi) and {pdf}")


def main():
    a = parse_args()
    stats = [(spec, name, noun, [(lab, arm_stats(c, t)) for lab, c, t in arms])
             for spec, name, noun, arms in STUDIES]
    if a.merge_arms:
        save(build_merged(stats), a.out or "plots/reader_study/participant_flow_all_merged", a.dpi)
        return
    n_total = sum(s["n"] for *_, arms in stats for _, s in arms)
    rows_total = sum(s["rows"] for *_, arms in stats for _, s in arms)
    max_arms = max(len(arms) for *_, arms in stats)

    # Vertical layout, top down.
    y_root = MARGIN + ROOT_H
    y_bus = y_root + V_GAP / 2
    y_spec = y_root + V_GAP + SPEC_H
    H = y_spec + max_arms * (V_GAP + ARM_H) + MARGIN

    fig = plt.figure(figsize=(W, H), facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(H, 0)   # y grows downward
    ax.axis("off")

    # Root node across the full width.
    root_x0, root_w = MARGIN, W - 2 * MARGIN
    ax.add_patch(FancyBboxPatch(
        (root_x0, y_root - ROOT_H), root_w, ROOT_H,
        boxstyle="round,pad=0,rounding_size=0.07",
        facecolor=NODE_BG, edgecolor="none", zorder=2))
    ax.text(root_x0 + PAD_X, y_root - ROOT_H + 0.25,
            "Physicians who completed a reader study and were analysed",
            color=NODE_FG, fontsize=12, fontweight="semibold", va="center", zorder=3)
    ax.text(root_x0 + PAD_X, y_root - ROOT_H + 0.52,
            f"n = {n_total} · {fmt(rows_total)} paired decisions · "
            f"{len(stats)} specialties · {sum(len(a_) for *_, a_ in stats)} arms",
            color=NODE_SUB, fontsize=8.6, family="monospace", va="center", zorder=3)

    # Bus from the root down to each specialty column.
    col_x0 = [MARGIN + i * (COL_W + COL_GAP) for i in range(4)]
    stems = [x + STEM_DX for x in col_x0]
    root_drop = W / 2
    line(ax, [root_drop, root_drop], [y_root, y_bus])
    line(ax, [stems[0], stems[-1]], [y_bus, y_bus])

    for x0, stem, (spec, name, noun, arms) in zip(col_x0, stems, stats):
        arrow(ax, (stem, y_bus), (stem, y_spec - SPEC_H))
        n_spec = sum(s["n"] for _, s in arms)
        rows_spec = sum(s["rows"] for _, s in arms)
        # Specialty node: matplotlib text y is the baseline centre, so place
        # lines relative to the box top (smaller y = higher, axis inverted).
        yt = y_spec - SPEC_H
        ax.add_patch(FancyBboxPatch((x0, yt), COL_W, SPEC_H,
                     boxstyle="round,pad=0,rounding_size=0.07",
                     facecolor=NODE_BG, edgecolor="none", zorder=2))
        ax.text(x0 + PAD_X, yt + 0.25, noun, color=NODE_FG, fontsize=11.5,
                fontweight="semibold", va="center", zorder=3)
        ax.text(x0 + PAD_X, yt + 0.52,
                f"n = {n_spec} · {fmt(rows_spec)} paired decisions",
                color=NODE_SUB, fontsize=8.4, family="monospace", va="center", zorder=3)

        # Spine down the column, elbow out to each arm.
        y = y_spec
        mids = []
        for label, s in arms:
            yt = y + V_GAP
            mids.append(yt + ARM_H / 2)
            ax_x = x0 + ARM_INDENT
            aw = COL_W - ARM_INDENT
            ax.add_patch(FancyBboxPatch((ax_x, yt), aw, ARM_H,
                         boxstyle="round,pad=0,rounding_size=0.07",
                         facecolor=KEEP_BG, edgecolor="none", zorder=2))
            ax.text(ax_x + PAD_X, yt + 0.25, label, color=KEEP_FG, fontsize=11,
                    fontweight="semibold", va="center", zorder=3)
            ax.text(ax_x + PAD_X, yt + 0.50,
                    f"n = {s['n']} · {fmt(s['rows'])} paired decisions",
                    color=KEEP_SUB, fontsize=8.2, family="monospace", va="center", zorder=3)
            ax.text(ax_x + PAD_X, yt + 0.73,
                    s["mix"],
                    color=KEEP_SUB, fontsize=8.2, family="monospace", va="center", zorder=3)
            ax.text(ax_x + PAD_X, yt + 0.96,
                    f"{s['used']} of {s['built']} blocks answered",
                    color=KEEP_SUB, fontsize=8.2, family="monospace", va="center", zorder=3)
            y = yt + ARM_H
        line(ax, [stem, stem], [y_spec, mids[-1]])
        for m in mids:
            arrow(ax, (stem, m), (x0 + ARM_INDENT, m))

        for label, s in arms:
            print(f"{name:17s} {label:12s} n={s['n']:3d} rows={s['rows']:4d} "
                  f"blocks={s['used']}/{s['built']}  {s['mix']}")
    print(f"total n={n_total} rows={rows_total}")

    save(fig, a.out or "plots/reader_study/participant_flow_all", a.dpi)


if __name__ == "__main__":
    main()
