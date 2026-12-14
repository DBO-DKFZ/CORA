"""
Fig 1d: question-type make-up of the question pools and the two reader-study formats
(single best answer, diagnosis ranking), for all four domains (rows) by stage (columns).
Two variants; one goes in the paper.

  C1  Question pool | Single best answer | Diagnosis ranking
      case reports folded into the pool bar as a hatched diagnosis slice
  C2  Benchmarks | Case reports | Single best answer | Diagnosis ranking
      case reports as their own narrow column

Every bar is 100% wide, segments in one fixed order (clinical types first), n to the
right. Hatching = items from PubMed case reports (all diagnosis by design).

Data (all read from disk, nothing hard-coded):
  pools         questions whose agentic retrieval reached final_sufficient == True
                (same definition as the original derma question_type figure), typed with
                results/<specialty>/question_categories*.csv; case reports = same filter
                over the PubMed retrieval dirs
  single best   unique question_ids in results/reader_study_pooled/pooled_mcq_all4_responses.csv
  ranking       unique question_ids in results/<specialty>/reader_study/ranking/*_responses.csv;
                PMC-prefixed ids are case reports

question_type is an LLM label (categorize_questions.py), not a human one.

Drawn at the panel's printed size in Fig. 1 (241.5 x 128 pt; the manuscript uses the
case_report_column variant), so font sizes in the script are printed sizes (5-6.5 pt).

Writes PNG (600 dpi) + PDF to plots/final/fig1d_question_types_{pool_merged,case_report_column}.

Usage:
  python scripts/reader_study/plot_fig1d_question_types.py
"""

import collections
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import FancyArrowPatch, Patch

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "plots/final"

ORDER = ["diagnosis", "treatment", "prognosis", "mechanism", "epidemiology", "other"]
# Same category -> colour mapping as plots/dermatology/question_pool/question_type.png
COL = {"diagnosis": "#2f7cc0", "mechanism": "#3aa597", "treatment": "#e9a23b",
       "epidemiology": "#86b35a", "prognosis": "#7457b8", "other": "#a7aeb9"}
DOMAINS = [("dermatology", "Dermatology"), ("urology", "Urology"),
           ("gastroenterology", "Gastroenterology"), ("ophthalmology", "Ophthalmology")]
# (MedQA retrieval dir, category csv, case-report retrieval dir) per specialty
SOURCES = {
    "dermatology": ("retrieved_docs_medqa_qwenagent", "question_categories_cleaned.csv",
                    "retrieved_docs_pubmed_qwenagent"),
}
DEFAULT_SOURCES = ("retrieved_docs", "question_categories.csv", "retrieved_docs_pubmed_all")
HATCH = "////"


# ---------------- data ----------------
def sufficient_ids(retr_dir):
    for fn in os.listdir(retr_dir):
        x = json.load(open(retr_dir / fn))
        if x["retrieval_result"].get("final_sufficient") is True:
            yield str(x["question_id"])


def load():
    mcq = (pd.read_csv(ROOT / "results/reader_study_pooled/pooled_mcq_all4_responses.csv")
           .drop_duplicates("question_id"))
    data = {}
    for sp, name in DOMAINS:
        medqa_dir, cat_csv, cr_dir = SOURCES.get(sp, DEFAULT_SOURCES)
        cats = pd.read_csv(ROOT / f"results/{sp}/{cat_csv}", dtype={"question_id": str})
        qtype = dict(zip(cats.question_id, cats.question_type))
        pool = collections.Counter(qtype[q] for q in sufficient_ids(ROOT / f"results/{sp}/{medqa_dir}"))
        n_cr_pool = sum(1 for _ in sufficient_ids(ROOT / f"results/{sp}/{cr_dir}"))

        m = mcq[mcq.specialty == name]
        assert (m[m.source == "Case report"].question_type == "diagnosis").all()
        mcq_arm = (collections.Counter(m.question_type), int((m.source == "Case report").sum()))

        rank_arm = None
        p = ROOT / f"results/{sp}/reader_study/ranking/{sp}_ranking_responses.csv"
        if p.exists():
            r = pd.read_csv(p).drop_duplicates("question_id")
            n_cr = int(r.question_id.astype(str).str.startswith("PMC").sum())
            rank_arm = (collections.Counter({"diagnosis": len(r)}), n_cr)

        data[sp] = dict(pool=pool, n_cr_pool=n_cr_pool, mcq=mcq_arm, rank=rank_arm)
        print(f"{name:<17} pool {sum(pool.values()):>5} + {n_cr_pool:>3} case reports | "
              f"MCQ {sum(mcq_arm[0].values()):>3} ({mcq_arm[1]} CR) | "
              f"ranking {'-' if rank_arm is None else f'{len(r)} ({n_cr} CR)'}")
    return data


# ---------------- drawing ----------------
# Drawn at the panel's printed size in Fig. 1 (241.5 x 128 pt), so every size below is
# the printed size, in points: text 5-6.5 pt, nothing is rescaled afterwards.
W_PT, H_PT = 241.5, 128
FS = dict(bar=5.5, n=5, title=6, group=6.5, ylab=6, legend=5.5, note=5)
FONT = ["Inter", "DejaVu Sans"]   # same face as Figs 1a/1b (fig1_style.py)
INK, NCOL = "#18212f", "#556072"
# horizontal layout, pt
Y_LABEL_PAD = 3           # specialty name -> first bar
N_GAP = 1.5               # bar end -> n label
COL_GAP = 4               # between columns within a group
SPACER = 22               # between the two groups (holds the "sampled" arrow)
RIGHT = 1
# row labels: the two long names hyphenated onto two lines, so "Dermatology" sets the
# label width (rotating doesn't fit: a 6 pt "Dermatology" is longer than a bar row is tall)
YLABEL = {"gastroenterology": "Gastro-\nenterology", "ophthalmology": "Ophthal-\nmology"}
# vertical layout, pt
TOP_BAND = 25             # group header + two-line column titles
BOTTOM_BAND = 17          # legend
plt.rcParams.update({"font.size": FS["bar"], "font.family": FONT, "hatch.linewidth": 0.4,
                     "hatch.color": "white", "pdf.fonttype": 42})
_measure_fig = plt.figure()


def text_w(s, fs, weight="normal"):
    """Width of s in points at the given size."""
    t = _measure_fig.text(0, 0, s, fontsize=fs, fontweight=weight)
    w = t.get_window_extent(_measure_fig.canvas.get_renderer()).width * 72 / _measure_fig.dpi
    t.remove()
    return w


def draw_bar(ax, y, counter, n_cr, n_offset, h=0.66, label_min=19):
    """100% stacked bar in fixed ORDER; n_cr case-report items drawn hatched at the right
    end of the diagnosis segment. Segments >= label_min % get an inline label; returns
    (text, left, right) so labels that don't fit their segment can be dropped."""
    tot = sum(counter.values())
    labels = []
    x = 0
    for c in ORDER:
        v = counter.get(c, 0)
        if not v:
            continue
        w = 100 * v / tot
        ax.barh(y, w, left=x, height=h, color=COL[c], edgecolor="white", lw=0.35)
        cx, x1 = x + w / 2, x + w
        if c == "diagnosis" and n_cr:
            wc = 100 * n_cr / tot
            ax.barh(y, wc, left=x + w - wc, height=h, color=COL[c], hatch=HATCH,
                    edgecolor="white", lw=0)
            ax.plot([x + w - wc] * 2, [y - h / 2, y + h / 2], color="white", lw=0.5)
            if w - wc >= label_min:            # keep the label on the solid part
                cx, x1 = x + (w - wc) / 2, x + w - wc
        if w >= label_min:
            t = ax.text(cx, y, f"{w:.0f}%", ha="center", va="center", color="white",
                        fontsize=FS["bar"], fontweight="semibold")
            labels.append((t, x, x1))
        x += w
    ax.text(100 + n_offset, y, f"{tot:,}", ha="left", va="center", fontsize=FS["n"],
            color=NCOL)
    return labels


def drop_overflowing(fig, labels, pad_pt=1.5):
    """Remove % labels wider than their segment."""
    r = fig.canvas.get_renderer()
    pad = pad_pt * fig.dpi / 72
    for t, x0, x1 in labels:
        tr = t.axes.transData
        seg = tr.transform((x1, 0))[0] - tr.transform((x0, 0))[0]
        if t.get_window_extent(r).width + 2 * pad > seg:
            t.remove()


def legend_handles():
    hs = [Patch(fc=COL[c], ec="none", label=c.capitalize()) for c in ORDER]
    hs.append(Patch(fc=COL["diagnosis"], ec="white", hatch=HATCH, lw=0,
                    label="from case reports"))
    return hs


def grid(cols, widths, fname, n_eval):
    """cols: list of (title, fn(sp) -> (Counter, n_case_reports) | None, label_min).
    The first n_eval columns are model-evaluation data, the rest reader-study data; the
    two groups get a header each, and an arrow between them shows that the reader-study
    items were sampled from the evaluation sets. Bar widths share what is left of
    W_PT after the fixed parts, in the proportions given by widths."""
    vals = [[fn(sp) for sp, _ in DOMAINS] for _, fn, _ in cols]
    n_room = [N_GAP + max(text_w(f"{sum(v[0].values()):,}", FS["n"]) for v in col if v)
              for col in vals]
    ylabels = [YLABEL.get(sp, n) for sp, n in DOMAINS]
    left = max(text_w(n, FS["ylab"]) for n in ylabels) + Y_LABEL_PAD
    fixed = left + sum(n_room) + COL_GAP * (len(cols) - 2) + SPACER + RIGHT
    bar_w = [(W_PT - fixed) * w / sum(widths) for w in widths]

    fig = plt.figure(figsize=(W_PT / 72, H_PT / 72))
    y0, y1 = BOTTOM_BAND / H_PT, 1 - TOP_BAND / H_PT
    axes, x = [], left
    for k, (bw, nr) in enumerate(zip(bar_w, n_room)):
        if k == n_eval:
            spacer_x = x - COL_GAP
            x += SPACER - COL_GAP
        ax = fig.add_axes([x / W_PT, y0, (bw + nr) / W_PT, y1 - y0])
        ax.set_xlim(0, 100 * (bw + nr) / bw)
        ax.set_ylim(-0.5, len(DOMAINS) - 0.5)
        axes.append(ax)
        x += bw + nr + COL_GAP

    labels = []
    for ax, (title, _, label_min), col, bw in zip(axes, cols, vals, bar_w):
        for i, v in enumerate(col):
            y = len(DOMAINS) - 1 - i
            if v is None:
                ax.text(50, y, "—", ha="center", va="center", color=NCOL, fontsize=FS["n"])
                continue
            labels += draw_bar(ax, y, *v, n_offset=100 * N_GAP / bw, label_min=label_min)
        ax.set_title(title, fontsize=FS["title"], color=INK, pad=2.5,
                     linespacing=1.05)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_xticks([]); ax.set_yticks([])
    drop_overflowing(fig, labels)
    axes[0].set_yticks(range(len(DOMAINS)))
    axes[0].set_yticklabels(ylabels[::-1], fontsize=FS["ylab"], color=INK, linespacing=1.0)
    axes[0].tick_params(length=0, pad=Y_LABEL_PAD)

    # "sampled" arrow in the gap between the groups, at the middle of the bar rows
    ym = (y0 + y1) / 2
    xa, xb = (spacer_x + 2) / W_PT, (spacer_x + SPACER - 2) / W_PT
    fig.add_artist(FancyArrowPatch((xa, ym), (xb, ym), transform=fig.transFigure,
                                   arrowstyle="-|>,head_length=2.2,head_width=1.2",
                                   color=NCOL, lw=0.6, shrinkA=0, shrinkB=0))
    fig.text((xa + xb) / 2, ym + 1.2 / H_PT, "sampled", ha="center", va="bottom",
             fontsize=FS["note"], style="italic", color=NCOL)

    # group headers above the column titles, centred over their columns
    r = fig.canvas.get_renderer()
    inv = fig.transFigure.inverted()
    top = max(inv.transform(a.title.get_window_extent(r))[1, 1] for a in axes)
    for name, grp in (("Model evaluation", axes[:n_eval]), ("Reader studies", axes[n_eval:])):
        xl, xr = grp[0].get_position().x0, grp[-1].get_position().x1
        fig.text((xl + xr) / 2, top + 2.5 / H_PT, name, ha="center", va="bottom",
                 fontsize=FS["group"], fontweight="semibold", color=INK)

    fig.legend(handles=legend_handles(), loc="lower center", ncol=4, frameon=False,
               fontsize=FS["legend"], handlelength=1.1, handleheight=0.9,
               handletextpad=0.4, columnspacing=1.0, labelspacing=0.25,
               borderaxespad=0, bbox_to_anchor=(0.5 * (left + W_PT) / W_PT, 0.5 / H_PT),
               labelcolor=INK)
    fig.canvas.draw()                          # final positions, legend included
    r = fig.canvas.get_renderer()
    for t in fig.findobj(plt.Text):
        if t.get_text() and t.get_visible():
            bb = t.get_window_extent(r)
            if bb.x0 < -0.5 or bb.x1 > fig.bbox.x1 + 0.5 or bb.y0 < -0.5 or bb.y1 > fig.bbox.y1 + 0.5:
                print(f"  warning: {t.get_text()!r} extends past the panel edge")
    fig.savefig(OUT / f"{fname}.pdf")
    fig.savefig(OUT / f"{fname}.png", dpi=600)
    plt.close(fig)
    print("wrote", OUT / f"{fname}.{{png,pdf}}", f"({W_PT} x {H_PT} pt)")


def main():
    D = load()
    OUT.mkdir(parents=True, exist_ok=True)
    mcq = ("Single best\nanswer", lambda sp: D[sp]["mcq"], 19)
    # all diagnosis by design: only the case-report split matters, so a narrow
    # column with no % label
    rank = ("Diagnosis\nranking", lambda sp: D[sp]["rank"], 101)

    def pool_merged(sp):
        c = collections.Counter(D[sp]["pool"])
        c["diagnosis"] += D[sp]["n_cr_pool"]
        return c, D[sp]["n_cr_pool"]

    grid([("Question\npool", pool_merged, 19), mcq, rank], [3, 3, 1.5],
         "fig1d_question_types_pool_merged", n_eval=1)
    # the variant in the manuscript
    grid([("Benchmarks", lambda sp: (D[sp]["pool"], 0), 19),
          ("Case\nreports", lambda sp: (collections.Counter({"diagnosis": D[sp]["n_cr_pool"]}),
                                        D[sp]["n_cr_pool"]), 101),   # all diagnosis: no label
          mcq, rank], [3, 0.8, 3, 1.8],
         "fig1d_question_types_case_report_column", n_eval=2)


if __name__ == "__main__":
    main()
