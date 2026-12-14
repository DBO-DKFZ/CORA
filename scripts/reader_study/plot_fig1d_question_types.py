"""
Fig 1d: question-type make-up of the question pools and the two reader-study arms,
for all four domains (rows) by stage (columns). Two variants; one goes in the paper.

  C1  Question pool | MCQ arm | Ranking arm
      case reports folded into the pool bar as a hatched diagnosis slice
  C2  Benchmarks | Case reports | MCQ arm | Ranking arm
      case reports as their own narrow column

Every bar is 100% wide, segments in one fixed order (clinical types first), n to the
right. Hatching = items from PubMed case reports (all diagnosis by design).

Data (all read from disk, nothing hard-coded):
  pools         questions whose agentic retrieval reached final_sufficient == True
                (same definition as the original derma question_type figure), typed with
                results/<specialty>/question_categories*.csv; case reports = same filter
                over the PubMed retrieval dirs
  MCQ arm       unique question_ids in results/reader_study_pooled/pooled_mcq_all4_responses.csv
  ranking arm   unique question_ids in results/<specialty>/reader_study/ranking/*_responses.csv;
                PMC-prefixed ids are case reports

question_type is an LLM label (categorize_questions.py), not a human one.

Writes PNG + PDF to plots/final/fig1d_question_types_{pool_merged,case_report_column}.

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
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "plots/final"

ORDER = ["diagnosis", "treatment", "prognosis", "mechanism", "epidemiology", "other"]
# Same category -> colour mapping as plots/dermatology/question_pool/question_type.png
COL = {"diagnosis": "#2a78d6", "mechanism": "#1baf7a", "treatment": "#eda100",
       "epidemiology": "#008300", "prognosis": "#4a3aa7", "other": "#e34948"}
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
plt.rcParams.update({"font.size": 7, "font.family": "DejaVu Sans", "hatch.linewidth": 0.6,
                     "hatch.color": "white", "figure.dpi": 200, "pdf.fonttype": 42})


def draw_bar(ax, y, counter, n_cr, h=0.68, label_min=19, fs=7):
    """100% stacked bar in fixed ORDER; n_cr case-report items drawn hatched at the right
    end of the diagnosis segment. Segments >= label_min % get an inline label."""
    tot = sum(counter.values())
    x = 0
    for c in ORDER:
        v = counter.get(c, 0)
        if not v:
            continue
        w = 100 * v / tot
        ax.barh(y, w, left=x, height=h, color=COL[c], edgecolor="white", lw=0.6)
        cx = x + w / 2
        if c == "diagnosis" and n_cr:
            wc = 100 * n_cr / tot
            ax.barh(y, wc, left=x + w - wc, height=h, color=COL[c], hatch=HATCH,
                    edgecolor="white", lw=0)
            ax.plot([x + w - wc] * 2, [y - h / 2, y + h / 2], color="white", lw=0.8)
            if w - wc >= label_min:            # keep the label on the solid part
                cx = x + (w - wc) / 2
        if w >= label_min:
            ax.text(cx, y, f"{w:.0f}%", ha="center", va="center", color="white",
                    fontsize=fs, fontweight="bold")
        x += w
    ax.text(101.5, y, f"{tot:,}", ha="left", va="center", fontsize=7.5, color="#555")


def legend_handles():
    hs = [Patch(fc=COL[c], ec="none", label=c.capitalize()) for c in ORDER]
    hs.append(Patch(fc=COL["diagnosis"], ec="white", hatch=HATCH, label="from case reports"))
    return hs


def grid(cols, widths, fname, figw):
    """cols: list of (title, fn(sp) -> (Counter, n_case_reports) | None, label_min)."""
    fig, axes = plt.subplots(1, len(cols), figsize=(figw, 2.6), sharey=True,
                             gridspec_kw=dict(wspace=0.16, width_ratios=widths))
    for ax, (title, fn, label_min), w in zip(axes, cols, widths):
        for i, (sp, _) in enumerate(DOMAINS):
            y = len(DOMAINS) - 1 - i
            v = fn(sp)
            if v is None:
                ax.text(50, y, "—", ha="center", va="center", color="#999")
                continue
            draw_bar(ax, y, *v, label_min=label_min)
        # narrow columns: two-line title so it doesn't run into its neighbours
        ax.set_title(title.replace(" ", "\n") if w < 2 else title, fontsize=9.5,
                     fontweight="bold", pad=3)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_xticks([]); ax.tick_params(length=0)
        ax.set_xlim(0, 100 + 48 / w)           # room for the n label, whatever the column width
    axes[0].set_yticks(range(len(DOMAINS)))
    axes[0].set_yticklabels([n for _, n in DOMAINS][::-1], fontsize=9)
    fig.legend(handles=legend_handles(), loc="lower center", ncol=4, frameon=False,
               fontsize=8, handlelength=1.2, columnspacing=1.2, bbox_to_anchor=(0.5, -0.09))
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{fname}.{ext}", bbox_inches="tight")
    plt.close(fig)
    print("wrote", OUT / f"{fname}.{{png,pdf}}")


def main():
    D = load()
    OUT.mkdir(parents=True, exist_ok=True)
    mcq = ("MCQ arm", lambda sp: D[sp]["mcq"], 19)
    # all diagnosis by design: only the case-report split matters, so a half-width
    # column with no % label
    rank = ("Ranking arm", lambda sp: D[sp]["rank"], 101)

    def pool_merged(sp):
        c = collections.Counter(D[sp]["pool"])
        c["diagnosis"] += D[sp]["n_cr_pool"]
        return c, D[sp]["n_cr_pool"]

    grid([("Question pool", pool_merged, 19), mcq, rank], [3, 3, 1.5],
         "fig1d_question_types_pool_merged", 5.4)
    grid([("Benchmarks", lambda sp: (D[sp]["pool"], 0), 19),
          ("Case reports", lambda sp: (collections.Counter({"diagnosis": D[sp]["n_cr_pool"]}),
                                       D[sp]["n_cr_pool"]), 101),   # all diagnosis: no label
          mcq, rank], [3, 1, 3, 1.5],
         "fig1d_question_types_case_report_column", 5.5)


if __name__ == "__main__":
    main()
