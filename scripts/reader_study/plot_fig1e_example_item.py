"""
Fig 1e: representative reader-study item (rosacea), in the manuscript's design.

  clinical vignette, key findings in bold
  speech-bubble card: an excerpt of the source CORA cited, the sentence that supports the
                      answer highlighted, labelled "Cited Source"
  ANSWER  CORA's answer

Item: dermatology group 05, case 08 (question 4341). Source: CORA's first cited passage
(document 1), which contrasts erythematotelangiectatic and papulopustular rosacea.

The wording follows the manuscript panel, which lightly edits the survey text for
reading at panel size: "h/o" -> "history of", "&" -> "and", "the" added before
"convexities"; in the source, "(ETR)"/"(PPR)" dropped and the first sentence shortened
to its first three features. The script checks that each source sentence still matches
the cited passage in the survey materials (after those edits), so the excerpt cannot
drift from what CORA cited.

Drawn at the subpanel's size in the manuscript (254 x 86 pt = 3.53 x 1.19 in), so font
sizes below are printed sizes.

Writes PDF + PNG to plots/final/fig1e_example_item.

Usage:
  python scripts/reader_study/plot_fig1e_example_item.py
"""

import json
import re
from pathlib import Path

import fitz  # pymupdf
import weasyprint

ROOT = Path(__file__).resolve().parents[2]
MATERIALS = ROOT / "reader_studies/dermatology/materials/en/group_05/group_05.json"
OUT = ROOT / "plots/final/fig1e_example_item"
CASE, SOURCE = 8, 0
W_PT, H_PT = 254, 86             # subpanel size in the manuscript

STEM = ("A <b>40-year-old woman</b> presents with a <b>2-year</b> history of "
        "<b>erythematous papulopustular lesions</b> on the <b>convexities of the face</b>. "
        "There is a <b>background of erythema</b> and <b>telangiectasia</b>. "
        "The most likely diagnosis is:")
SRC_PLAIN = ("Erythematotelangiectatic rosacea is characterized by persistent facial "
             "erythema and flushing, telangiectases, and central-face edema.")
SRC_MARK = ("In contrast, papulopustular rosacea presents with persistent central facial "
            "erythema accompanied by papules and pustules that predominantly affect convex "
            "areas of the face.")
ANSWER = "Rosacea"

CSS = f"""
@page {{ size: {W_PT}pt {H_PT}pt; margin: 0; }}
* {{ box-sizing: border-box; }}
body {{ margin: 0; padding: 1pt 2pt 0; color: #18212f; }}
strong, b {{ font-weight: 600; }}
.stem {{ font-family: 'Inter', 'Nimbus Sans', sans-serif; font-size: 5.6pt;
         line-height: 1.28; margin: 0 0 4.5pt; }}
.bubble {{ position: relative; background: #f4f5f7; border-radius: 5pt;
           padding: 3.5pt 6pt 2.5pt; }}
.bubble::before {{ content: ""; position: absolute; top: -3pt; left: 10pt;
                   border-left: 3pt solid transparent; border-right: 3pt solid transparent;
                   border-bottom: 3pt solid #f4f5f7; }}
.src {{ font-family: 'Liberation Serif', serif; font-size: 5.5pt;
        line-height: 1.5; color: #5f6368; margin: 0; }}
mark {{ background: #e3edfb; color: #1f3556; padding: 0.4pt 1pt; border-radius: 1.5pt; }}
.rule {{ border-top: 0.5pt solid #dfe2e6; margin: 2.5pt 0 1.5pt; }}
.label {{ font-family: 'Liberation Mono', monospace; font-size: 5pt; color: #8a8f98; }}
.ans {{ margin-top: 3pt; font-family: 'Inter', 'Nimbus Sans', sans-serif; }}
.ans .label {{ letter-spacing: 0.04em; margin-right: 4pt; }}
.ans b {{ font-size: 7.5pt; }}
"""


def check_against_survey():
    """Each excerpt sentence must match the cited passage once the documented edits are
    undone (ETR/PPR abbreviations dropped; first sentence shortened)."""
    cases = json.load(open(MATERIALS))
    c = next(x for x in cases if x["case_index"] == CASE)
    assert c["llm_chosen_answer"] == c["correct_choice"]
    assert c["answer_options"][c["llm_chosen_answer"]] == ANSWER
    src = re.sub(r"</?mark>", "", c["used_sources"][SOURCE]["text"])
    src = re.sub(r"\s*\((ETR|PPR)\)", "", re.sub(r"\s+", " ", src))
    assert SRC_MARK in src, "highlighted sentence no longer matches the cited source"
    # first sentence: the manuscript keeps its first three features ("..., and
    # central-face edema."); the source lists them as "..., central face edema, ..."
    assert ("Erythematotelangiectatic rosacea is characterized by persistent facial "
            "erythema and flushing, telangiectases, central face edema") in src, \
        "first sentence no longer matches the cited source"
    return c["question_id"]


def main():
    qid = check_against_survey()
    page = f"""<!DOCTYPE html><html><head><meta charset="utf-8"><style>{CSS}</style></head>
<body>
  <p class="stem">{STEM}</p>
  <div class="bubble">
    <p class="src">{SRC_PLAIN} <mark>{SRC_MARK}</mark></p>
    <div class="rule"></div>
    <div class="label">Cited Source</div>
  </div>
  <div class="ans"><span class="label">ANSWER</span><b>{ANSWER}</b></div>
</body></html>"""
    OUT.parent.mkdir(parents=True, exist_ok=True)
    pdf = OUT.with_suffix(".pdf")
    doc = weasyprint.HTML(string=page).render()
    assert len(doc.pages) == 1, "content overflows the subpanel: reduce font sizes"
    doc.write_pdf(pdf)
    fitz.open(pdf)[0].get_pixmap(dpi=600).save(OUT.with_suffix(".png"))
    print(f"question {qid}: wrote {OUT}.{{pdf,png}} ({W_PT} x {H_PT} pt)")


if __name__ == "__main__":
    main()
