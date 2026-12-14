"""
Participant flow pooled over all four reader studies (dermatology,
gastroenterology, urology, ophthalmology), in the style of
plot_participant_flow.py. Arms (MCQ / ranking) are not distinguished.

Three spine nodes -- signed up, participant ID issued, completed and analysed --
with the losses at each step branching off to the right. The upstream counts
come from the recruitment sheet "LLM Study Participants" (Google Sheets, not in
the repo; read 2026-12-10), so they are hard-coded here:

The three non-dermatologist readers of the dermatology study (p47
rheumatologist, p51 / p54 GPs) are left out of every count: they are not part of
the study population, so they appear nowhere in this figure.

  signed up (156)      dermatology: 62 rows in "Signed Up" (65 less the three
                       non-dermatologists); new studies: one
                       row per person in the gastro (19) / uro (44) / ophtho
                       (31) sheets. The 2 "Oncology" rows in the "New Studies"
                       sign-up form were test entries and are not counted.
                       Sign-ups whose form
                       email differs from the ID-sheet email were matched by
                       surname and counted once.
  no ID issued (5)     dermatology sign-ups without a participant ID.
  ID issued (151)      rows with an ID in the recruitment sheets: derm 57
                       (p1-p60 less p47, p51, p54) / gastro 19 / uro 44 / ophtho 31. Numbering
                       jumps between specialties (p80, p81, p126 unused) are
                       not participants and are not counted anywhere.
  did not complete (41) issued IDs with no submission. 8 had told us they were
                       opting out (gastro 4, uro 4); the dermatology sheet has
                       no opt-out column, so its 11 count as no submission.
                       p112 (uro ranking) is marked opted out in the sheet but
                       went on to finish; it counts as completed and analysed.
  completed and analysed (110)  unique PIDs in the seven per-arm responses CSVs.

Analysed (and per-specialty analysed) counts are checked against the response
files at run time. Writes a PNG and a PDF; no title or caption.

Usage:
  python scripts/reader_study/plot_participant_flow_merged.py
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

SPECS = ["derm", "gastro", "uro", "ophth"]
N_SIGNED_UP = dict(derm=62, gastro=19, uro=44, ophth=31)
N_NO_ID = dict(derm=5)
N_ID = dict(derm=57, gastro=19, uro=44, ophth=31)
N_OPTED_OUT = 8
N_ANALYSED = dict(derm=46, gastro=13, uro=23, ophth=28)

RESPONSES = dict(
    derm=["results/dermatology/reader_study/responses.csv"],
    gastro=["results/gastroenterology/reader_study/mcq/gastroenterology_mcq_responses.csv",
            "results/gastroenterology/reader_study/ranking/gastroenterology_ranking_responses.csv"],
    uro=["results/urology/reader_study/mcq/urology_mcq_responses.csv",
         "results/urology/reader_study/ranking/urology_ranking_responses.csv"],
    ophth=["results/ophthalmology/reader_study/mcq/ophthalmology_mcq_responses.csv",
           "results/ophthalmology/reader_study/ranking/ophthalmology_ranking_responses.csv"],
)

# Same palette and geometry language as plot_participant_flow.py.
SPINE = "#9aa4b2"
NODE_BG, NODE_FG, NODE_SUB = "#2b323d", "#f2f4f7", "#b3bcc9"
KEEP_BG, KEEP_FG, KEEP_SUB = "#0d5f52", "#eaf7f3", "#a3d3c8"
EXCL_BG, EXCL_FG, EXCL_SUB, EXCL_EDGE = "#f3e6e2", "#7a3428", "#96574a", "#dcc2ba"

SPINE_X = (0.02, 0.53)
ASIDE_X = (0.60, 0.99)
BOX_H = 0.200
SPINE_Y = [0.885, 0.500, 0.115]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", default="plots/reader_study/participant_flow_merged")
    p.add_argument("--dpi", type=int, default=400)
    return p.parse_args()


def check_counts():
    """Fail loudly if the analysed counts have drifted from the response files."""
    rows = 0
    for spec, files in RESPONSES.items():
        ds = [pd.read_csv(f) for f in files]
        n = sum(d["pid"].nunique() for d in ds)
        rows += sum(len(d) for d in ds)
        if n != N_ANALYSED[spec]:
            raise SystemExit(f"{spec}: {n} physicians in the responses, figure says "
                             f"{N_ANALYSED[spec]}. Update the constants.")
    assert sum(N_SIGNED_UP.values()) - sum(N_NO_ID.values()) == sum(N_ID.values())
    return rows


def breakdown(d):
    return " · ".join(f"{k} {d[k]}" for k in SPECS if d.get(k))


def box(ax, x_span, y_mid, label, lines, *, facecolor, labelcolor, countcolor,
        edgecolor="none"):
    x0, x1 = x_span
    ax.add_patch(FancyBboxPatch(
        (x0, y_mid - BOX_H / 2), x1 - x0, BOX_H,
        boxstyle="round,pad=0,rounding_size=0.022",
        facecolor=facecolor, edgecolor=edgecolor,
        linewidth=1.6 if edgecolor != "none" else 0,
        mutation_aspect=1 / 1.4, zorder=2,
    ))
    top = y_mid + (0.040 if len(lines) > 1 else 0.026)
    ax.text(x0 + 0.028, top, label, color=labelcolor, zorder=3,
            fontsize=11.5, fontweight="semibold", va="center", ha="left")
    for i, txt in enumerate(lines):
        ax.text(x0 + 0.028, top - 0.050 - 0.036 * i, txt, color=countcolor, zorder=3,
                fontsize=8.6, family="monospace", va="center", ha="left")


def spine_node(ax, y, label, lines, terminal=False):
    box(ax, SPINE_X, y, label, lines,
        facecolor=KEEP_BG if terminal else NODE_BG,
        labelcolor=KEEP_FG if terminal else NODE_FG,
        countcolor=KEEP_SUB if terminal else NODE_SUB)


def branch(ax, y_from, y_to, label, lines):
    x_stem = SPINE_X[0] + 0.055
    y_top, y_bot = y_from - BOX_H / 2, y_to + BOX_H / 2
    y_elbow = (y_top + y_bot) / 2
    for p0, p1 in [((x_stem, y_top), (x_stem, y_bot)),
                   ((x_stem, y_elbow), (ASIDE_X[0], y_elbow))]:
        ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=13,
                                     shrinkA=0, shrinkB=0, color=SPINE,
                                     linewidth=1.3, zorder=1))
    box(ax, ASIDE_X, y_elbow, label, lines, facecolor=EXCL_BG,
        labelcolor=EXCL_FG, countcolor=EXCL_SUB, edgecolor=EXCL_EDGE)


def build(fig, n_decisions):
    ax = fig.add_axes([0.02, 0.02, 0.96, 0.96])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    y_sign, y_id, y_ana = SPINE_Y
    n = lambda d: sum(d.values())

    spine_node(ax, y_sign, "Physicians signed up",
               [f"n = {n(N_SIGNED_UP)} · 4 specialties",
                breakdown(N_SIGNED_UP)])
    branch(ax, y_sign, y_id, "No participant ID issued",
           [f"n = {n(N_NO_ID)}", "all dermatology sign-ups"])

    n_not_done = n(N_ID) - n(N_ANALYSED)
    spine_node(ax, y_id, "Participant ID issued",
               [f"n = {n(N_ID)} · study link sent", breakdown(N_ID)])
    branch(ax, y_id, y_ana, "Did not complete the study",
           [f"n = {n_not_done}",
            f"{N_OPTED_OUT} opted out · {n_not_done - N_OPTED_OUT} no submission"])

    spine_node(ax, y_ana, "Completed the study and analysed",
               [f"n = {n(N_ANALYSED)} · {n_decisions:,} paired decisions",
                breakdown(N_ANALYSED)], terminal=True)


def main():
    a = parse_args()
    n_decisions = check_counts()
    fig = plt.figure(figsize=(10.0, 5.0), facecolor="white")
    build(fig, n_decisions)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    png, pdf = out.with_suffix(".png"), out.with_suffix(".pdf")
    fig.savefig(png, dpi=a.dpi, facecolor="white")
    fig.savefig(pdf, facecolor="white")
    plt.close(fig)
    print(f"wrote {png} ({a.dpi} dpi) and {pdf}")


if __name__ == "__main__":
    main()
