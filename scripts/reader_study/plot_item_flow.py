"""
CONSORT-AI-style item flow for one specialty's reader-study question pools.

One trunk -- pooled QA sources, then the specialty slice -- splits into the two
arms. Each arm runs down its own column with the losses at each step branching
outward (MCQ to the left, ranking to the right), ending in the pool the
reader-study sampler draws from:

  MCQ arm       original MedQA vignettes, options and key untouched
                -> agentic retrieval -> sufficient evidence -> Llama 4 answer
  Ranking arm   text-only adult diagnosis vignettes -> paired-item generation
                (diagnosis item + next-investigation item) -> pairs kept ->
                diagnosis item exported -> agentic retrieval -> Llama 4 answer

Every count is read from the files the pipeline wrote, and each exclusion is
checked to add up, so the figure cannot drift from the data. Rejected pairs are
assigned to one reason each: the pipeline stops at the first failed check, and
a pair that is both out of scope and fails the vignette review is counted as
out of scope (scope is the more fundamental reason).

Writes a PNG (slides, preprints) and a PDF (vector, manuscript). No title or
caption -- the manuscript supplies both.

Usage:
  python scripts/reader_study/plot_item_flow.py --specialty gastroenterology
  python scripts/reader_study/plot_item_flow.py --specialty urology
"""

import argparse
import glob
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

DATA = Path("/home/t252a/data")

# Per-specialty wording. Model names are the ones each step actually ran with:
# categorisation from its config, generation/review from the model fields that
# generate_paired_items.py stamps on every output row.
SPEC = {
    "gastroenterology": dict(
        name="Gastroenterology", short="gastroenterology",
        categoriser="Claude Haiku 4.5",
        corpus="EASL/UEG/BSG guidelines + textbook",
    ),
    "urology": dict(
        name="Urology", short="urology",
        categoriser="Claude Sonnet 4.6",
        corpus="EAU guidelines + Smith & Tanagho",
    ),
}

# Same palette as plot_participant_flow.py so the figures read as one set.
SPINE = "#9aa4b2"
NODE_BG, NODE_FG, NODE_SUB = "#2b323d", "#f2f4f7", "#b3bcc9"
KEEP_BG, KEEP_FG, KEEP_SUB = "#0d5f52", "#eaf7f3", "#a3d3c8"
EXCL_BG, EXCL_FG, EXCL_SUB, EXCL_EDGE = "#f3e6e2", "#7a3428", "#96574a", "#dcc2ba"
CHIP_BG, CHIP_FG = "#e6e9ee", "#2b323d"

# Geometry in inches (the axes are scaled 1:1 to the figure).
W = 13.0
COL_EXL = (0.15, 3.25)     # MCQ exclusions
COL_L = (3.50, 6.30)       # MCQ spine
COL_R = (6.70, 9.50)       # ranking spine
COL_EXR = (9.75, 12.85)    # ranking exclusions
TRUNK = (COL_L[0], COL_R[1])
PAD = 0.12
TITLE_H, N_H, DETAIL_H = 0.25, 0.22, 0.185
MIN_GAP = 0.42             # vertical gap between spine nodes with no exclusion
EXCL_MARGIN = 0.16         # clearance above and below an exclusion box


def fmt(n):
    return f"{n:,}"


# ------------------------------------------------------------------ counts

def is_correct(df):
    return (df["llm_response"].astype(str).str.strip()
            == df["correct_choice"].astype(str).str.strip())


def sufficient_ids(folder):
    ids, ok = set(), set()
    for f in glob.glob(f"{folder}/*.json"):
        d = json.load(open(f))
        qid = str(d["question_id"])
        ids.add(qid)
        if d.get("retrieval_result", d).get("final_sufficient"):
            ok.add(qid)
    return ids, ok


def load_counts(sp):
    c = {}
    full = json.load(open(DATA / "shared" / "medqa_full.json"))
    full = full.get("questions", full)
    src = pd.Series([q.get("source", "") for q in full.values()])
    c["full"] = len(full)
    c["medmcqa"] = int((src == "MedMCQA").sum())
    c["medqa"] = int((src == "MedQA").sum())
    c["mmlu"] = int(src.str.startswith("mmlu").sum())
    assert c["medmcqa"] + c["medqa"] + c["mmlu"] == c["full"]

    spq = json.load(open(DATA / sp / f"medqa_{sp}.json"))
    spq = spq.get("questions", spq)
    c["specialty"] = len(spq)
    c["not_specialty"] = c["full"] - c["specialty"]

    cats = pd.read_csv(f"results/{sp}/question_categories.csv", dtype={"question_id": str})
    assert len(cats) == c["specialty"] and cats["question_id"].isin(spq).all()
    vig = cats[cats["question_structure"] == "vignette"]
    c["one_liner"] = int((cats["question_structure"] == "one_liner").sum())
    c["short_stem"] = int((cats["question_structure"] == "short_stem").sum())
    c["vignette"] = len(vig)
    c["not_vignette"] = c["specialty"] - c["vignette"]
    assert c["one_liner"] + c["short_stem"] == c["not_vignette"]

    # --- MCQ arm
    retrieved, _ = sufficient_ids(f"results/{sp}/retrieved_docs")
    vig_ids = set(vig["question_id"])
    assert retrieved <= vig_ids
    c["mcq_retrieved"] = len(retrieved)
    c["mcq_not_retrieved"] = c["vignette"] - c["mcq_retrieved"]
    rag = pd.read_csv(f"results/{sp}/results_llama4_{sp}_rag.csv", dtype={"question_id": str})
    assert set(rag["question_id"]) <= retrieved
    c["mcq_answered"] = len(rag)
    c["mcq_insufficient"] = c["mcq_retrieved"] - c["mcq_answered"]
    c["mcq_correct"] = int(is_correct(rag).sum())
    c["mcq_incorrect"] = c["mcq_answered"] - c["mcq_correct"]

    # --- Ranking arm
    dx = vig[vig["question_type"] == "diagnosis"]
    elig = dx[dx["requires_visual_reasoning"].astype(str) == "False"]
    c["vig_not_dx"] = c["vignette"] - len(dx)
    c["dx_needs_image"] = len(dx) - len(elig)
    c["eligible"] = len(elig)
    c["not_eligible"] = c["specialty"] - c["eligible"]

    # Same paediatric rule the generator applied before any paid call.
    import importlib, sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    gpi = importlib.import_module("item_generation.medqa.generate_paired_items")
    paed = {qid for qid in elig["question_id"] if gpi.is_paediatric(spq[qid]["question"])}
    c["paediatric_regex"] = len(paed)
    c["adult"] = c["eligible"] - c["paediatric_regex"]

    rows = [json.loads(l) for l in open(f"Data/medqa/{sp}/generated/paired_items_full.jsonl")]
    processed = {r["source_question_id"] for r in rows}
    assert processed <= set(elig["question_id"]) - paed
    c["processed"] = len(rows)
    c["not_processed"] = c["adult"] - c["processed"]
    c["gen_model"] = {r["gen_model"] for r in rows}
    c["ver_model"] = {r.get("verifier_model") for r in rows} - {None}

    reasons = {
        "ans_not_dx": {"SOURCE_ANSWER_NOT_DIAGNOSIS"},
        "out_of_scope": {"OUT_OF_SCOPE"},
        "too_short": {"STEM_TOO_SHORT_AFTER_CUT", "EMPTY_STEM"},
        "paed_model": {"PAEDIATRIC_SOURCE", "PAEDIATRIC_VIGNETTE"},
        "invalid": {"INVALID_SOURCE_KEY", "INVALID_SOURCE_OPTIONS", "META_OPTION_IN_SOURCE"},
        "no_inv": {"NO_INVESTIGATION_ITEM"},
        "dx_eq_inv": {"DIAGNOSIS_EQUALS_INVESTIGATION"},
    }
    rej = {k: 0 for k in reasons} | {"review": 0}
    for r in rows:
        if r["pair_kept"]:
            continue
        flags = set(r.get("flags") or [])
        hit = [k for k, fs in reasons.items() if flags & fs]
        assert len(hit) <= 1, (r["source_question_id"], flags)
        rej[hit[0] if hit else "review"] += 1
    c["rej"] = rej
    c["kept"] = sum(r["pair_kept"] for r in rows)
    c["rejected"] = c["processed"] - c["kept"]
    assert sum(rej.values()) == c["rejected"]

    rk_retrieved, _ = sufficient_ids(f"results/{sp}/retrieved_docs_ranked_choice")
    assert len(rk_retrieved) == c["kept"]
    rc = pd.read_csv(f"results/{sp}/results_llama4_{sp}_ranked_choice.csv", dtype={"question_id": str})
    c["rk_answered"] = len(rc)
    c["rk_insufficient"] = c["kept"] - c["rk_answered"]
    c["rk_correct"] = int(is_correct(rc).sum())
    c["rk_incorrect"] = c["rk_answered"] - c["rk_correct"]
    return c


# ------------------------------------------------------------------ drawing

class Box:
    def __init__(self, title, n, details=(), kind="node"):
        self.title, self.n, self.details, self.kind = title, n, list(details), kind

    @property
    def h(self):
        return 2 * PAD + TITLE_H + N_H + DETAIL_H * len(self.details)


def draw_box(ax, span, y_top, b):
    x0, x1 = span
    bg, fg, sub, edge = {
        "node": (NODE_BG, NODE_FG, NODE_SUB, "none"),
        "keep": (KEEP_BG, KEEP_FG, KEEP_SUB, "none"),
        "excl": (EXCL_BG, EXCL_FG, EXCL_SUB, EXCL_EDGE),
    }[b.kind]
    ax.add_patch(FancyBboxPatch(
        (x0, y_top - b.h), x1 - x0, b.h,
        boxstyle="round,pad=0,rounding_size=0.08",
        facecolor=bg, edgecolor=edge, linewidth=1.2 if edge != "none" else 0, zorder=2,
    ))
    x, y = x0 + 0.14, y_top - PAD
    ax.text(x, y - TITLE_H / 2, b.title, color=fg, fontsize=10.2,
            fontweight="semibold", va="center", ha="left", zorder=3)
    y -= TITLE_H
    ax.text(x, y - N_H / 2, f"n = {b.n}", color=fg, fontsize=9.6,
            family="monospace", va="center", ha="left", zorder=3)
    y -= N_H
    for d in b.details:
        ax.text(x, y - DETAIL_H / 2, d, color=sub, fontsize=8.0,
                va="center", ha="left", zorder=3)
        y -= DETAIL_H


def arrow(ax, p0, p1, head=True):
    ax.add_patch(FancyArrowPatch(
        p0, p1, arrowstyle="-|>" if head else "-", mutation_scale=11,
        shrinkA=0, shrinkB=0, color=SPINE, linewidth=1.2, zorder=1,
    ))


def chip(ax, span, y_mid, text):
    x0, x1 = span
    ax.add_patch(FancyBboxPatch(
        (x0, y_mid - 0.17), x1 - x0, 0.34, boxstyle="round,pad=0,rounding_size=0.17",
        facecolor=CHIP_BG, edgecolor="none", zorder=2,
    ))
    ax.text((x0 + x1) / 2, y_mid, text, color=CHIP_FG, fontsize=9.6,
            fontweight="semibold", va="center", ha="center", zorder=3)


def build(c, s):
    """Lay out top-down in a y-down coordinate, then flip once at the end."""
    # drop the provider prefix ("zai-org/GLM-5.3" -> "GLM-5.3")
    gen = " / ".join(sorted(m.split("/")[-1] for m in c["gen_model"]))
    ver = " / ".join(sorted(m.split("/")[-1] for m in c["ver_model"]))
    r = c["rej"]

    t1 = Box("Pooled medical QA questions", fmt(c["full"]),
             [f"MedMCQA {fmt(c['medmcqa'])} · MedQA {fmt(c['medqa'])} · MMLU {fmt(c['mmlu'])}"])
    tx = Box(f"Not classified as {s['short']}", fmt(c["not_specialty"]),
             ["LLM yes/no specialty gate, one call per question"], "excl")
    t2 = Box(f"{s['name']} questions", fmt(c["specialty"]),
             [f"labelled by {s['categoriser']}: structure, question type,",
              "image need, disease category"])

    rej_lines = [(r["ans_not_dx"], "keyed answer is not a diagnosis"),
                 (r["out_of_scope"], f"case owned by another discipline"),
                 (r["too_short"], "stem too short after leak removal"),
                 (r["paed_model"], "paediatric (model-detected)"),
                 (r["invalid"], "invalid source item"),
                 (r["no_inv"], "no valid next-investigation item"),
                 (r["review"], "failed vignette review (leak/image)"),
                 (r["dx_eq_inv"], "diagnosis same as investigation")]
    rej_details = [f"{fmt(n):>5}  {t}" for n, t in sorted(rej_lines, key=lambda x: -x[0]) if n]

    # rows: (left_excl, left_node, right_excl, right_node); None = column passes through
    rows = [
        (Box("Not a clinical vignette", fmt(c["not_vignette"]),
             [f"one-liner {fmt(c['one_liner'])} · short stem {fmt(c['short_stem'])}"], "excl"),
         Box("Clinical vignettes", fmt(c["vignette"]),
             ["original options and answer key kept"]),
         Box("Not eligible for pairing", fmt(c["not_eligible"]),
             [f"not a vignette {fmt(c['not_vignette'])}",
              f"not a diagnosis question {fmt(c['vig_not_dx'])}",
              f"needs an image {fmt(c['dx_needs_image'])}"], "excl"),
         Box("Text-only diagnosis vignettes", fmt(c["eligible"]))),
        (None, None,
         Box("Paediatric source", fmt(c["paediatric_regex"]),
             ["age under 18 stated in stem"], "excl"),
         Box("Adult diagnosis vignettes", fmt(c["adult"]))),
        (Box("Retrieval did not complete", fmt(c["mcq_not_retrieved"]), [], "excl"),
         Box("Agentic retrieval completed", fmt(c["mcq_retrieved"]),
             ["minimax-m3 agent", s["corpus"]]),
         Box("Not processed", fmt(c["not_processed"]),
             ["failed generation checks on every retry"], "excl"),
         Box("Paired items generated", fmt(c["processed"]),
             [f"{gen}: leak cut + next-test question",
              f"{ver}: vignette review"])),
        (None, None,
         Box("Pair rejected", fmt(c["rejected"]), rej_details, "excl"),
         Box("Pairs kept", fmt(c["kept"]),
             ["diagnosis item carried forward", f"agentic retrieval (minimax-m3)"])),
        (Box("Evidence judged insufficient", fmt(c["mcq_insufficient"]),
             ["retrieval agent stopped without", "sufficient sources"], "excl"),
         Box("MCQ arm item pool", fmt(c["mcq_answered"]),
             ["answered by Llama 4 Scout with sources",
              f"AI correct {fmt(c['mcq_correct'])} · AI incorrect {fmt(c['mcq_incorrect'])}"],
             "keep"),
         Box("Evidence judged insufficient", fmt(c["rk_insufficient"]),
             ["retrieval agent stopped without", "sufficient sources"], "excl"),
         Box("Ranking arm item pool", fmt(c["rk_answered"]),
             ["answered by Llama 4 Scout with sources",
              f"AI correct {fmt(c['rk_correct'])} · AI incorrect {fmt(c['rk_incorrect'])}"],
             "keep")),
    ]

    placed = []          # (span, y_top, box) in y-down coords
    links = []           # (x, y_from, y_to, excl_side, excl_y_mid) spine arrows

    y = 0.1
    placed.append((TRUNK, y, t1))
    y_t1_bot = y + t1.h
    gap = max(MIN_GAP, tx.h + 2 * EXCL_MARGIN)
    y_t2 = y_t1_bot + gap
    x_trunk = (TRUNK[0] + TRUNK[1]) / 2
    links.append((x_trunk, y_t1_bot, y_t2, "R", y_t1_bot + gap / 2, tx))
    placed.append((TRUNK, y_t2, t2))
    y = y_t2 + t2.h

    # split into the two arms
    y_bar = y + 0.28
    y_chip = y_bar + 0.42
    xl, xr = (COL_L[0] + COL_L[1]) / 2, (COL_R[0] + COL_R[1]) / 2
    split = dict(y_top=y, y_bar=y_bar, y_chip=y_chip, xl=xl, xr=xr, x_trunk=x_trunk)
    y = y_chip + 0.17

    last = {"L": y, "R": y}      # bottom of the previous box in each column
    pending = {"L": None, "R": None}
    for le, ln, re_, rn in rows:
        excl_h = max([b.h for b in (le, re_) if b] + [0])
        gap = max(MIN_GAP, excl_h + 2 * EXCL_MARGIN)
        y_node = max(last.values()) + gap
        for side, excl, node, x in (("L", le, ln, xl), ("R", re_, rn, xr)):
            if excl is not None:
                pending[side] = excl
            if node is None:
                continue
            excl = pending[side]
            pending[side] = None
            # exclusion sits in the gap just above this node
            links.append((x, last[side], y_node, side, y_node - gap / 2, excl))
            placed.append((COL_L if side == "L" else COL_R, y_node, node))
            last[side] = y_node + node.h
    height = max(last.values()) + 0.1
    return placed, links, split, height


def render(c, s, out, dpi):
    placed, links, split, H = build(c, s)
    fig = plt.figure(figsize=(W, H), facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")
    fy = lambda y: H - y          # y-down -> matplotlib y-up

    for span, y_top, b in placed:
        draw_box(ax, span, fy(y_top), b)

    for x, y0, y1, side, y_mid, excl in links:
        arrow(ax, (x, fy(y0)), (x, fy(y1)))
        if excl is not None:
            span = COL_EXR if side == "R" else COL_EXL
            x_edge = span[0] if side == "R" else span[1]
            arrow(ax, (x, fy(y_mid)), (x_edge, fy(y_mid)))
            draw_box(ax, span, fy(y_mid - excl.h / 2), excl)

    # split: trunk -> bar -> one arrow down to each arm chip
    sp = split
    arrow(ax, (sp["x_trunk"], fy(sp["y_top"])), (sp["x_trunk"], fy(sp["y_bar"])), head=False)
    arrow(ax, (sp["xl"], fy(sp["y_bar"])), (sp["xr"], fy(sp["y_bar"])), head=False)
    for x in (sp["xl"], sp["xr"]):
        arrow(ax, (x, fy(sp["y_bar"])), (x, fy(sp["y_chip"] - 0.17)))
    chip(ax, COL_L, fy(sp["y_chip"]), "MCQ arm · original items")
    chip(ax, COL_R, fy(sp["y_chip"]), "Ranking arm · paired items")

    out.parent.mkdir(parents=True, exist_ok=True)
    png, pdf = out.with_suffix(".png"), out.with_suffix(".pdf")
    fig.savefig(png, dpi=dpi, facecolor="white")
    fig.savefig(pdf, facecolor="white")
    plt.close(fig)
    print(f"wrote {png} ({dpi} dpi) and {pdf}")


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--specialty", required=True, choices=sorted(SPEC))
    p.add_argument("--out", default=None, help="default: plots/<specialty>/reader_study/item_flow_<specialty>")
    p.add_argument("--dpi", type=int, default=300)
    a = p.parse_args()
    c = load_counts(a.specialty)
    print(json.dumps({k: (sorted(v) if isinstance(v, set) else v) for k, v in c.items()}, indent=1))
    render(c, SPEC[a.specialty], Path(a.out or f"plots/{a.specialty}/reader_study/item_flow_{a.specialty}"), a.dpi)


if __name__ == "__main__":
    main()
