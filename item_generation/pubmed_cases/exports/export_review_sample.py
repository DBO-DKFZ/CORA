"""
export_review_sample.py

Dump a sample of kept paired items as markdown for a specialist to sanity-check.

Answers are held back to a key at the end, so the reviewer can attempt the items
the way a reader-study participant would. That is the only way to find out
whether an item is actually answerable from its vignette -- the thing automated
checks are worst at judging.

    python -m item_generation.pubmed_cases.exports.export_review_sample \
        --input Data/pubmed_cases/gastroenterology/generated/paired_items.jsonl --n 5 \
        --output Data/pubmed_cases/gastroenterology/review/sample.md

    # plain text, for an email
    python -m item_generation.pubmed_cases.exports.export_review_sample \
        --input Data/pubmed_cases/gastroenterology/generated/paired_items.jsonl --n 5 --format text \
        --output Data/pubmed_cases/gastroenterology/review/sample.txt

    # html -- open in a browser, select all, copy, paste into Google Docs.
    # Headings, bold and lists arrive as real Docs styles. Pasting .md or .txt
    # does not, because Docs renders neither markdown nor plain-text layout.
    python -m item_generation.pubmed_cases.exports.export_review_sample \
        --input Data/pubmed_cases/gastroenterology/generated/paired_items.jsonl --n 5 --format html \
        --output Data/pubmed_cases/gastroenterology/review/sample.html
"""

import argparse
import json
import random
import re
import textwrap

CHECKLIST_INTRO = (
    "Please skim each case and answer both questions before looking at the key.")
CHECKLIST_LEAD = (
    "For each item, the things we most need your judgement on:")

# (bolded lead, rest) -- kept as data so the markdown, text and html renderers
# build from one source instead of re-parsing prose.
CHECKLIST_ITEMS = [
    ("Is the vignette a coherent, self-contained case?",
     "It was cut out of a published case report by a language model, so it may "
     "read oddly or be missing something a clinician would always be told."),
    ("Can you reach the diagnosis from the vignette alone?",
     "If you find yourself thinking \"I'd need the biopsy result to say\", the "
     "item is broken, not hard."),
    ("Is there exactly one defensible answer per question,",
     "or are two options equally reasonable?"),
    ("Are the distractors ones you would genuinely consider?",
     "A plausible-looking list that no gastroenterologist would actually "
     "entertain is the failure mode we cannot detect ourselves."),
    ("Is the keyed next investigation the right next step,",
     "and would you order it before the alternatives offered?"),
]
CHECKLIST_CLOSE = (
    "Rough is fine - a sentence per case is plenty. If an item is wrong, why it "
    "is wrong matters more than a verdict.")



def render(rows, specialty):
    out = [f"# Item review sample -- {specialty}", ""]
    out += [
        "These are automatically generated multiple-choice items built from "
        "open-access case reports published after our model's training cutoff. "
        "They are intended for a reader study in which physicians answer, then "
        "see an AI's answer, then may revise.", "",
        "We have filtered them automatically for answer leakage, specialty "
        "scope, and whether the answer is inferable from the stem. What we "
        "cannot check without you is whether they are clinically sound.", "",
        CHECKLIST_INTRO, "", CHECKLIST_LEAD, "",
    ]
    out += [f"{i}. **{lead}** {rest}" for i, (lead, rest)
            in enumerate(CHECKLIST_ITEMS, 1)]
    out += [
        "", CHECKLIST_CLOSE, "", "---", "",
    ]
    for i, r in enumerate(rows, 1):
        out += [f"## Case {i}", "", r["vignette"], ""]
        for name, label in (("diagnosis_item", "Question 1"),
                            ("investigation_item", "Question 2")):
            it = r[name]
            out += [f"**{label}. {it['lead_in']}**", ""]
            out += [f"- {k}. {v}" for k, v in (it["options"] or {}).items()]
            out += [""]
        out += ["Notes:", "", "> ", "", "---", ""]

    out += ["", "# Answer key", ""]
    for i, r in enumerate(rows, 1):
        dx, ix = r["diagnosis_item"], r["investigation_item"]
        out += [
            f"### Case {i}",
            "",
            f"- **Q1 diagnosis:** {dx['correct_choice']}. {dx.get('correct_answer_text')}",
            f"- **Q2 investigation:** {ix['correct_choice']}. {ix.get('correct_answer_text')}",
            f"- Source: {r.get('source_title')} "
            f"(PMC: {r.get('source_pmcid')}, first public {r.get('earliest_public_date')})",
            "",
        ]
    return "\n".join(out)


def render_text(rows, specialty):
    """Plain text for pasting into Google Docs, which renders markdown literally
    unless the document has the markdown preference switched on."""
    rule = "=" * 72
    thin = "-" * 72
    out = [f"ITEM REVIEW SAMPLE - {specialty.upper()}", rule, ""]
    out += [
        "These are automatically generated multiple-choice items built from",
        "open-access case reports published after our model's training cutoff.",
        "They are intended for a reader study in which physicians answer, then",
        "see an AI's answer, then may revise.", "",
        "We have filtered them automatically for answer leakage, specialty scope,",
        "and whether the answer is inferable from the stem. What we cannot check",
        "without you is whether they are clinically sound.", "",
        CHECKLIST_INTRO, "", CHECKLIST_LEAD, "",
    ]
    for i, (lead, rest) in enumerate(CHECKLIST_ITEMS, 1):
        out += [textwrap.fill(f"{lead} {rest}", 68,
                              initial_indent=f"{i}. ", subsequent_indent="   ")]
    out += ["", textwrap.fill(CHECKLIST_CLOSE, 72), "", rule, ""]
    for i, r in enumerate(rows, 1):
        out += [f"CASE {i}", thin, ""]
        out += [textwrap.fill(r["vignette"], 72), ""]
        for name, label in (("diagnosis_item", "QUESTION 1"),
                            ("investigation_item", "QUESTION 2")):
            it = r[name]
            out += [f"{label}.  {it['lead_in']}", ""]
            for k, v in (it["options"] or {}).items():
                body = textwrap.fill(v, 68, subsequent_indent="     ")
                out += [f"  {k}. {body}"]
            out += [""]
        out += ["Notes:", "", "", "", thin, ""]

    out += ["", "ANSWER KEY", rule, ""]
    for i, r in enumerate(rows, 1):
        dx, ix = r["diagnosis_item"], r["investigation_item"]
        out += [
            f"CASE {i}",
            f"  Q1 diagnosis:     {dx['correct_choice']}. {dx.get('correct_answer_text')}",
            f"  Q2 investigation: {ix['correct_choice']}. {ix.get('correct_answer_text')}",
            textwrap.fill(f"Source: {r.get('source_title')}", 72,
                          initial_indent="  ", subsequent_indent="          "),
            f"  PMC {r.get('source_pmcid')}, first public {r.get('earliest_public_date')}",
            "",
        ]
    return "\n".join(out)


def _esc(t):
    return (t or "").replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def render_html(rows, specialty):
    """HTML whose styles survive a copy-paste into Google Docs."""
    css = (
        "body{font-family:Arial,Helvetica,sans-serif;font-size:11pt;"
        "line-height:1.45;max-width:7in;margin:0 auto;color:#000}"
        "h1{font-size:18pt;margin:0 0 .3em}h2{font-size:14pt;margin:1.4em 0 .4em}"
        "h3{font-size:11.5pt;margin:1em 0 .3em}"
        "ol.opts{list-style:upper-alpha;margin:.2em 0 .9em 1.6em}"
        "ol.opts li{margin:.15em 0}"
        ".note{border:1px solid #bbb;min-height:3.2em;padding:.5em;margin:.4em 0 1.2em}"
        ".lead{font-weight:bold;margin:.8em 0 .2em}"
        "hr{border:0;border-top:1px solid #999;margin:1.6em 0}"
        ".src{color:#555;font-size:10pt}"
    )
    h = ["<!doctype html><html><head><meta charset='utf-8'>",
         f"<title>Item review sample - {_esc(specialty)}</title>",
         f"<style>{css}</style></head><body>",
         f"<h1>Item review sample &mdash; {_esc(specialty)}</h1>"]
    h += [
        "<p>These are automatically generated multiple-choice items built from "
        "open-access case reports published after our model's training cutoff. "
        "They are intended for a reader study in which physicians answer, then "
        "see an AI's answer, then may revise.</p>",
        "<p>We have filtered them automatically for answer leakage, specialty "
        "scope, and whether the answer is inferable from the stem. What we "
        "cannot check without you is whether they are clinically sound.</p>",
    ]
    h.append(f"<p>{_esc(CHECKLIST_INTRO)}</p><p>{_esc(CHECKLIST_LEAD)}</p><ol>")
    for lead, rest in CHECKLIST_ITEMS:
        h.append(f"<li><strong>{_esc(lead)}</strong> {_esc(rest)}</li>")
    h.append("</ol>")
    h.append(f"<p><em>{_esc(CHECKLIST_CLOSE)}</em></p><hr>")

    for i, r in enumerate(rows, 1):
        h.append(f"<h2>Case {i}</h2>")
        h.append(f"<p>{_esc(r['vignette'])}</p>")
        for name, label in (("diagnosis_item", "Question 1"),
                            ("investigation_item", "Question 2")):
            it = r[name]
            h.append(f"<p class='lead'>{label}. {_esc(it['lead_in'])}</p>")
            h.append("<ol class='opts'>")
            h += [f"<li>{_esc(v)}</li>" for v in (it["options"] or {}).values()]
            h.append("</ol>")
        h.append("<p class='lead'>Notes</p><div class='note'></div><hr>")

    h.append("<h2>Answer key</h2>")
    for i, r in enumerate(rows, 1):
        dx, ix = r["diagnosis_item"], r["investigation_item"]
        h += [
            f"<h3>Case {i}</h3><ul>",
            f"<li><strong>Q1 diagnosis:</strong> {dx['correct_choice']}. "
            f"{_esc(dx.get('correct_answer_text'))}</li>",
            f"<li><strong>Q2 investigation:</strong> {ix['correct_choice']}. "
            f"{_esc(ix.get('correct_answer_text'))}</li>",
            f"<li class='src'>{_esc(r.get('source_title'))} "
            f"(PMC {_esc(r.get('source_pmcid'))}, first public "
            f"{_esc(r.get('earliest_public_date'))})</li></ul>",
        ]
    h.append("</body></html>")
    return "\n".join(h)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--format", choices=("markdown", "text", "html"),
                    default="markdown",
                    help="html = open in a browser and copy-paste into Google "
                         "Docs, which keeps headings, bold and lists")
    args = ap.parse_args()

    rows = [json.loads(l) for l in open(args.input, encoding="utf-8")]
    kept = [r for r in rows if r.get("pair_kept")]
    if not kept:
        raise SystemExit("no kept items in " + args.input)

    # Spread the sample across disciplines rather than drawing 5 from the
    # largest bucket, so the reviewer sees the range.
    rng = random.Random(args.seed)
    by_disc = {}
    for r in kept:
        by_disc.setdefault(r["diagnosis_item"].get("owning_discipline"), []).append(r)
    for v in by_disc.values():
        rng.shuffle(v)
    picked, order = [], sorted(by_disc, key=lambda d: -len(by_disc[d]))
    while len(picked) < min(args.n, len(kept)):
        for d in order:
            if by_disc[d] and len(picked) < args.n:
                picked.append(by_disc[d].pop())

    specialty = (picked[0].get("specialty") or "").capitalize()
    renderer = {"text": render_text, "html": render_html}.get(args.format, render)
    body = renderer(picked, specialty)
    open(args.output, "w", encoding="utf-8").write(body)
    print(f"wrote {args.output}  ({len(picked)} cases)")
    for r in picked:
        print(f"  {r['source_pmcid']:<14} {r['diagnosis_item'].get('owning_discipline'):<26}"
              f" {(r['diagnosis_item']['correct_answer_text'] or '')[:44]}")


if __name__ == "__main__":
    main()
