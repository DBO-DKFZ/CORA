"""Flow diagram of the PubMed case-report item pipeline, for the post-cutoff cases only.

Draws fetch -> date audit -> prescreen -> generate + verify -> postprocess ->
blind reverify -> kept items, with the number of cases at each step and what was
dropped, and why. Every count is read from the pipeline's own files (paths come
from the paired-items config), so rerunning after a later stage has finished fills
in its numbers. Stages whose output does not exist yet are drawn dashed.

The older case reports fetched for the RAG corpus are not part of this picture.

Usage:
    python -m item_generation.pubmed_cases.plot_pipeline_flow \
        --config configs/item_generation/pubmed_paired_items_urology.yaml \
        --out plots/urology/pubmed_case_pipeline
"""

import argparse
import ast
import collections
import json
from pathlib import Path

import matplotlib.pyplot as plt
import yaml
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

# Colors (reference palette, light mode).
INK = "#0b0b0b"
INK_2 = "#52514e"
INK_MUTED = "#8a8986"
SURFACE = "#fcfcfb"
KEPT_EDGE, KEPT_FILL = "#2a78d6", "#eaf2fb"
DROP_EDGE, DROP_FILL = "#a9a8a4", "#f3f3f1"
PAID_EDGE = "#eb6834"

# Flags that drop a row at each stage after generation.
POSTPROCESS_DROPS = {"DEGENERATE", "PAEDIATRIC"}
REVERIFY_DROPS = {"CIRCULAR", "CONTRADICTED", "STEM_NAMES_OPTION"}

PRESCREEN_LABELS = {
    "paediatric": "paediatric patient",
    "multi_patient": "more than one patient",
    "case_series": "case series",
    "undescribed_entity": "novel / undescribed entity",
    "secondary_research": "review or secondary research",
    "non_research_article_type": "not a research article",
    "autopsy_or_forensic": "autopsy or forensic",
}


def read_jsonl(path):
    path = Path(path)
    if not path.exists():
        return None
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def as_list(x):
    if isinstance(x, list):
        return x
    if isinstance(x, str) and x.startswith("["):
        return ast.literal_eval(x)
    return [x] if x else []


def count_stages(cfg):
    """Counts for every stage, or None where that stage's output doesn't exist yet."""
    s = {}
    raw = read_jsonl(cfg["raw_jsonl"])
    s["fetched"] = len(raw) if raw is not None else None

    audit = read_jsonl(cfg["dateaudit_jsonl"])
    if audit is not None:
        s["audit_clean"] = sum(r.get("verdict") == "clean" for r in audit)
        s["audit_flagged"] = len(audit) - s["audit_clean"]

    corpus = read_jsonl(cfg["input_jsonl"])
    excluded = read_jsonl(str(Path(cfg["input_jsonl"]).with_suffix("")) + "_excluded.jsonl")
    if corpus is not None:
        s["prescreen_kept"] = len(corpus)
        s["prescreen_dropped"] = len(excluded or [])
        s["prescreen_reasons"] = collections.Counter(
            r for e in (excluded or []) for r in as_list(e.get("exclusion_reasons")))

    items = read_jsonl(cfg["output_jsonl"])
    if items:
        # A resume appends a fresh row for each retried case (e.g. DEGENERATE) and
        # leaves the old one in place, so keep only the newest row per case.
        items = list({r.get("source_pmcid"): r for r in items}.values())
        flags = [set(as_list(r.get("flags"))) for r in items]
        too_long = sum("TOO_LONG" in f for f in flags)
        kept = sum(bool(r.get("pair_kept")) for r in items)
        post = sum(bool(f & POSTPROCESS_DROPS) and not r.get("pair_kept") for r, f in zip(items, flags))
        rev = sum(bool(r.get("blind_check")) and bool(f & REVERIFY_DROPS) and not r.get("pair_kept")
                  for r, f in zip(items, flags))
        passed_verify = kept + post + rev
        generated = len(items) - too_long
        s["unprocessed"] = (s.get("prescreen_kept") or len(items)) - len(items)
        failed = [f for r, f in zip(items, flags)
                  if not r.get("pair_kept") and "TOO_LONG" not in f
                  and not (f & POSTPROCESS_DROPS) and not (bool(r.get("blind_check")) and f & REVERIFY_DROPS)]
        s.update(
            too_long=too_long, generated=generated, passed_verify=passed_verify,
            verify_dropped=generated - passed_verify,
            verify_out_of_scope=sum("OUT_OF_SCOPE" in f for f in failed),
            post_dropped=post, after_post=passed_verify - post,
            reverify_run=any(r.get("blind_check") for r in items),
            reverify_dropped=rev, kept=kept,
            post_reasons=collections.Counter(x for f in flags for x in f & POSTPROCESS_DROPS),
            reverify_reasons=collections.Counter(x for f in flags for x in f & REVERIFY_DROPS),
        )
    return s


def n(x):
    return "not run yet" if x is None else f"{x:,}"


def draw(cfg, s, out):
    specialty = cfg["specialty"]
    model = cfg.get("model", "").split("/")[-1]
    provider = cfg.get("provider", "")
    has_items = "kept" in s

    # One entry per stage: (title, detail, count text, cost, done, drop box or None).
    stages = [
        ("1  Fetch from PubMed Central",
         f"Case reports on {specialty} topics (MeSH major topic),\npublished 2025 or later, open access, full text",
         n(s.get("fetched")), "free", s.get("fetched") is not None, None),
        ("2  Date audit",
         "Earliest date the text was public (PubMed + Crossref,\nincl. preprints); keep only first public on/after 2025-01-01",
         n(s.get("audit_clean")), "free", "audit_clean" in s,
         ("Public before 2025", [f"{s['audit_flagged']:,} cases (earlier e-pub or preprint)"] if "audit_flagged" in s else [],
          s.get("audit_flagged"))),
        ("3  Prescreen",
         "Rule-based: keep genuine single-patient\nadult case reports",
         n(s.get("prescreen_kept")), "free", "prescreen_kept" in s,
         ("Not a single adult case",
          [f"{PRESCREEN_LABELS.get(k, k)}: {v}" for k, v in s.get("prescreen_reasons", {}).most_common()]
          + (["(a case can have several reasons)"] if s.get("prescreen_reasons") else []),
          s.get("prescreen_dropped"))),
        ("4  Generate + verify items",
         "Writes a vignette with a diagnosis and a next-\ninvestigation question; a verifier that sees the source\nchecks answer, leakage, grounding and scope",
         n(s.get("passed_verify")), f"paid · {model} ({provider})", has_items,
         ("Rejected at generation",
          ([f"no usable model output: {s['unprocessed']}"] * bool(s["unprocessed"]) +
           [f"too long to process: {s['too_long']}",
            f"out of scope (not {specialty}): {s['verify_out_of_scope']}",
            f"failed other verifier checks: {s['verify_dropped'] - s['verify_out_of_scope']}"]
           if has_items else ["too long (>30k chars)", f"out of scope (not {specialty})",
                              "leakage, no single best answer,", "not grounded in the source"]),
          (s["unprocessed"] + s["too_long"] + s["verify_dropped"]) if has_items else None)),
        ("5  Postprocess",
         "Deterministic clean-up: stray lead-in text,\nschema echoes, paediatric leaks",
         n(s.get("after_post")), "free", has_items,
         ("Removed in clean-up",
          [f"{k.lower()}: {v}" for k, v in s["post_reasons"].most_common()] if has_items
          else ["model echoed the template", "paediatric leak"],
          s.get("post_dropped"))),
        ("6  Blind re-verify",
         "A reviewer sees only what the physician sees\n(no source) and checks the item is answerable",
         n(s.get("kept")) if s.get("reverify_run") else "not run yet",
         f"paid · {model} ({provider})", bool(s.get("reverify_run")),
         ("Fails blind check",
          [f"{k.lower().replace('_', ' ')}: {v}" for k, v in s["reverify_reasons"].most_common()]
          if s.get("reverify_run") else ["circular (stem gives away answer)", "contradicted", "stem names an option"],
          s.get("reverify_dropped") if s.get("reverify_run") else None)),
    ]

    box_h, gap = 1.25, 0.4

    def drop_height(drop):
        return max(box_h, 0.5 + 0.19 * len(drop[1])) if drop else box_h

    fig_h = sum(drop_height(st[5]) + gap for st in stages) + 0.85 + 1.4
    fig, ax = plt.subplots(figsize=(11, fig_h), dpi=200)
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)
    ax.set_xlim(0, 11)
    ax.set_ylim(0, fig_h)
    ax.axis("off")

    top = fig_h - 0.75
    ax.text(0.3, top + 0.35, f"PubMed case-report items: {specialty}, cases published 2025 onward",
            fontsize=14, fontweight="bold", color=INK, va="bottom")
    ax.text(0.3, top + 0.08, "Number of cases left after each step. Dashed: step not run yet.",
            fontsize=9.5, color=INK_2, va="bottom")

    main_x, main_w = 0.3, 6.1
    drop_x, drop_w = 7.0, 3.7
    y = top - 0.35

    def box(x, y_top, w, h, done, edge, fill):
        ax.add_patch(FancyBboxPatch(
            (x, y_top - h), w, h, boxstyle="round,pad=0,rounding_size=0.08",
            linewidth=1.4 if done else 1.1, edgecolor=edge if done else INK_MUTED,
            facecolor=fill if done else SURFACE, linestyle="-" if done else (0, (4, 3))))

    def arrow(p, q, color=INK_MUTED):
        ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=11,
                                     linewidth=1.2, color=color, shrinkA=0, shrinkB=0))

    for i, (title, detail, count, cost, done, drop) in enumerate(stages):
        box(main_x, y, main_w, box_h, done, KEPT_EDGE, KEPT_FILL)
        ax.text(main_x + 0.18, y - 0.16, title, fontsize=11, fontweight="bold", color=INK, va="top")
        ax.text(main_x + 0.18, y - 0.45, detail, fontsize=8.3, color=INK_2, va="top", linespacing=1.3)
        ax.text(main_x + main_w - 0.18, y - 0.14, count, fontsize=15 if done else 10,
                fontweight="bold" if done else "normal", color=INK if done else INK_MUTED, ha="right", va="top")
        paid = cost.startswith("paid")
        ax.text(main_x + main_w - 0.18, y - box_h + 0.14, cost, fontsize=7.5, color=INK_2, ha="right", va="bottom",
                bbox=dict(boxstyle="round,pad=0.25,rounding_size=0.3", facecolor=SURFACE,
                          edgecolor=PAID_EDGE if paid else DROP_EDGE, linewidth=0.9))

        if drop:
            d_title, d_lines, d_count = drop
            d_h = drop_height(drop)
            d_top = y
            box(drop_x, d_top, drop_w, d_h, d_count is not None, DROP_EDGE, DROP_FILL)
            ax.text(drop_x + 0.15, d_top - 0.14, d_title, fontsize=9.5, fontweight="bold", color=INK, va="top")
            ax.text(drop_x + drop_w - 0.15, d_top - 0.14, f"−{d_count:,}" if d_count is not None else "",
                    fontsize=10.5, fontweight="bold", color=INK_2, ha="right", va="top")
            ax.text(drop_x + 0.15, d_top - 0.40, "\n".join(d_lines), fontsize=7.8, color=INK_2,
                    va="top", linespacing=1.35)
            arrow((main_x + main_w, y - box_h / 2), (drop_x, y - box_h / 2))

        nxt = y - drop_height(drop) - gap
        arrow((main_x + main_w / 2, y - box_h), (main_x + main_w / 2, nxt))
        y = nxt

    # Final output box.
    done = bool(s.get("reverify_run"))
    box(main_x, y, main_w, 0.85, done, KEPT_EDGE, KEPT_FILL)
    ax.text(main_x + 0.18, y - 0.16, "Kept item pairs", fontsize=11, fontweight="bold", color=INK, va="top")
    ax.text(main_x + 0.18, y - 0.45, "One diagnosis + one next-investigation question per case,\n"
            "exported for retrieval, answering and the reader study", fontsize=8.3, color=INK_2,
            va="top", linespacing=1.3)
    ax.text(main_x + main_w - 0.18, y - 0.14, n(s.get("kept")) if done else "not run yet",
            fontsize=15 if done else 10, fontweight="bold" if done else "normal",
            color=INK if done else INK_MUTED, ha="right", va="top")

    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "svg"):
        fig.savefig(out.with_suffix(f".{ext}"), facecolor=SURFACE, bbox_inches="tight")
    print(f"wrote {out}.png and {out}.svg")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, help="paired-items config (paths and specialty come from it)")
    ap.add_argument("--out", required=True, help="output path without extension")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    draw(cfg, count_stages(cfg), args.out)


if __name__ == "__main__":
    main()
