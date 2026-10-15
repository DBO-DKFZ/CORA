"""
build_sample.py

Render selected MedQA-derived paired items as a physician review sheet.

Separate from export_review_sample.py, which serves the case-report arm: the
provenance disclosure a reviewer needs is different here (the stem is an
existing exam item with sentences removed, not prose written from a case
report), so the two exporters share the review checklist and nothing else.

    python -m item_generation.medqa.review.build_sample \
        --input Data/medqa/gastroenterology/generated/paired_items_review.jsonl \
        --ids 202443 200456 199532 56373 200928 \
        --output Data/medqa/gastroenterology/review/sample.html
"""

import argparse
import html
import json
from pathlib import Path

from item_generation.medqa.generate_paired_items import (
    _shuffle_options, build_items, build_vignette, removed_from_stem, split_sentences)

# Shared with the case-report exporter so a reviewer reading both is asked the
# same questions. Item 1 is restated: that exporter tells the reviewer the
# vignette "was cut out of a published case report by a language model", which
# is the wrong provenance here and contradicts this sheet's own introduction.
from item_generation.pubmed_cases.exports.export_review_sample import CHECKLIST_ITEMS as _CASE_REPORT_CHECKLIST

CHECKLIST_ITEMS = [
    ("Is the vignette a coherent, self-contained case?",
     "It is an exam stem with one or more sentences deleted, so it may now be "
     "missing something a clinician would always be told."),
    _CASE_REPORT_CHECKLIST[1],  # can you reach the diagnosis from the vignette alone
    ("Does one diagnosis clearly belong at the top?",
     "Readers score on how highly they rank the correct answer, so if two options "
     "are equally defensible in first place the item cannot be scored fairly."),
    ("Can the options be ordered sensibly at all,",
     "and is the right one too obvious? An option list nobody would seriously "
     "entertain makes the correct answer leap out, and the question then tells us "
     "nothing."),
    _CASE_REPORT_CHECKLIST[4],  # is the keyed next investigation the right next step
]

MEDQA_JSON_TEMPLATE = "/home/t252a/data/{specialty}/medqa_{specialty}.json"


def specialty_from_input_path(input_path):
    """Infer the specialty from the Data/medqa/<specialty>/generated/... convention."""
    parts = Path(input_path).resolve().parts
    if "medqa" in parts:
        return parts[parts.index("medqa") + 1]
    raise ValueError(
        f"could not infer specialty from {input_path!r} -- pass --specialty explicitly"
    )

STYLE = """
:root{
  --ground:#f6f8f7; --surface:#fff; --ink:#1b2422; --muted:#5d6b67;
  --accent:#0f6466; --accent-soft:#e3eeed; --rule:#d5dcd9; --shade:#eef2f0;
}
@media (prefers-color-scheme:dark){:root:not([data-theme="light"]){
  --ground:#121716; --surface:#1a2120; --ink:#e6ecea; --muted:#9aa8a4;
  --accent:#5fb5b3; --accent-soft:#1e2e2e; --rule:#2c3634; --shade:#202927;
}}
:root[data-theme="dark"]{
  --ground:#121716; --surface:#1a2120; --ink:#e6ecea; --muted:#9aa8a4;
  --accent:#5fb5b3; --accent-soft:#1e2e2e; --rule:#2c3634; --shade:#202927;
}
*{box-sizing:border-box}
body{background:var(--ground); color:var(--ink);
  font-family:"Source Sans 3",-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;
  font-size:16px; line-height:1.55; margin:0;}
.wrap{max-width:44rem; margin:0 auto; padding-block:2.5rem 4rem; padding-left:1rem; padding-right:1rem;}
h1{font-family:"Source Serif 4",Georgia,serif; font-weight:600; font-size:1.9rem;
  line-height:1.2; margin:0 0 .4rem; text-wrap:balance;}
.sub{color:var(--muted); font-size:1.02rem; margin:0 0 2rem;}
h2{font-family:"Source Serif 4",Georgia,serif; font-weight:600; font-size:1.3rem;
  margin:0 0 .2rem; text-wrap:balance;}
.eyebrow{font-size:.72rem; font-weight:600; letter-spacing:.09em; text-transform:uppercase;
  color:var(--accent); margin:0 0 .35rem;}
.intro{background:var(--surface); border:1px solid var(--rule); border-radius:3px;
  padding:1.25rem 1.4rem; margin-bottom:2.5rem;}
.intro p{margin:0 0 .85rem;}
.intro p:last-child{margin-bottom:0;}
.intro ol{margin:.4rem 0 .9rem; padding-left:1.3rem;}
.intro li{margin:.4rem 0;}
.case{border-top:2px solid var(--ink); padding-top:1.1rem; margin-top:3rem;}
.vignette{font-size:1.05rem; margin:.9rem 0 1.6rem;}
.lead{font-weight:600; margin:0 0 .5rem;}
ol.opts{list-style:upper-alpha; margin:0 0 1.6rem; padding-left:1.6rem;}
ol.opts li{margin:0; padding-left:.2rem;}
ol.opts label{display:block; cursor:pointer; padding:.28rem .5rem .28rem .3rem;
  border-radius:3px; margin:.1rem 0;}
ol.opts label:hover{background:var(--accent-soft);}
ol.opts input{margin-right:.5rem; accent-color:var(--accent);}
ol.opts label:focus-within{outline:2px solid var(--accent); outline-offset:1px;}
ul.rank{list-style:none; margin:0 0 .7rem; padding:0; display:flex;
  flex-direction:column; gap:.35rem;}
ul.rank button{display:flex; align-items:flex-start; gap:.7rem; width:100%;
  text-align:left; font:inherit; font-weight:400; background:var(--surface);
  color:var(--ink); border:1px solid var(--rule); border-radius:3px;
  padding:.55rem .7rem; cursor:pointer;}
ul.rank button:hover{border-color:var(--accent);}
ul.rank button[data-rank]{border-color:var(--accent); background:var(--accent-soft);}
.badge{flex:0 0 auto; width:1.6rem; height:1.6rem; border-radius:50%;
  border:1px dashed var(--rule); display:grid; place-items:center;
  font-size:.82rem; font-weight:600; font-variant-numeric:tabular-nums;
  color:var(--muted);}
ul.rank button[data-rank] .badge{border:1px solid var(--accent);
  background:var(--accent); color:var(--surface); border-style:solid;}
.rankhint{font-size:.85rem; color:var(--muted); margin:0 0 .5rem;}
.rankstate{font-size:.85rem; color:var(--muted); margin:0 0 1.5rem;
  display:flex; gap:.6rem; align-items:baseline; flex-wrap:wrap;}
.rankstate strong{color:var(--ink); font-variant-numeric:tabular-nums;}
.rankstate button{background:none; border:none; color:var(--accent);
  font-size:.85rem; padding:0; text-decoration:underline; cursor:pointer;}
textarea{width:100%; font:inherit; font-size:.95rem; color:var(--ink);
  background:var(--surface); border:1px solid var(--rule); border-radius:3px;
  padding:.6rem .7rem; resize:vertical; min-height:5rem;}
textarea:focus-visible{outline:2px solid var(--accent); outline-offset:1px;}
.who{background:var(--surface); border:1px solid var(--rule); border-radius:3px;
  padding:1rem 1.2rem; margin-bottom:2rem; display:flex; flex-wrap:wrap;
  align-items:center; gap:.7rem;}
.who label{font-weight:600; font-size:.9rem;}
.who input[type=text]{flex:1; min-width:11rem; font:inherit; color:var(--ink);
  background:var(--ground); border:1px solid var(--rule); border-radius:3px;
  padding:.45rem .6rem;}
.who input[type=text]:focus-visible{outline:2px solid var(--accent); outline-offset:1px;}
.submitbar{position:sticky; bottom:0; background:var(--surface);
  border:1px solid var(--rule); border-radius:3px; padding:.8rem 1rem;
  margin-top:2.5rem; display:flex; flex-wrap:wrap; gap:.8rem; align-items:center;
  padding-bottom:calc(.8rem + env(safe-area-inset-bottom, 0px));}
button{font:inherit; font-weight:600; font-size:.92rem; cursor:pointer;
  background:var(--accent); color:var(--surface); border:1px solid var(--accent);
  border-radius:3px; padding:.5rem 1.1rem;}
button.ghost{background:transparent; color:var(--accent);}
button:focus-visible{outline:2px solid var(--ink); outline-offset:2px;}
button[disabled]{opacity:.5; cursor:default;}
.status{font-size:.85rem; color:var(--muted); flex:1; min-width:9rem;}
.status.ok{color:var(--accent); font-weight:600;}
.warn{background:var(--accent-soft); border-left:3px solid var(--accent);
  padding:.6rem .85rem; font-size:.88rem; border-radius:0 3px 3px 0; margin:.8rem 0 0;}
#copybox{width:100%; margin-top:.8rem; min-height:8rem; font-family:ui-monospace,monospace;
  font-size:.8rem;}
@media (max-width:420px){.submitbar{flex-direction:column; align-items:stretch;}}
details{margin-top:3.5rem; border-top:2px solid var(--ink); padding-top:1.2rem;}
summary{cursor:pointer; font-family:"Source Serif 4",Georgia,serif; font-size:1.25rem;
  font-weight:600;}
summary:focus-visible{outline:2px solid var(--accent); outline-offset:3px;}
.key{margin-top:1.4rem;}
.key h3{font-size:1rem; margin:1.6rem 0 .4rem; font-family:"Source Serif 4",Georgia,serif;}
.key dl{display:grid; grid-template-columns:auto 1fr; gap:.3rem .9rem; margin:0 0 .6rem;}
.key dt{font-size:.72rem; font-weight:600; letter-spacing:.07em; text-transform:uppercase;
  color:var(--muted); padding-top:.2rem; white-space:nowrap;}
.key dd{margin:0;}
.cut{background:var(--shade); border-left:3px solid var(--accent); padding:.5rem .8rem;
  font-size:.9rem; margin:.5rem 0 0; border-radius:0 3px 3px 0;}
.cut em{color:var(--muted); font-style:normal; display:block; font-size:.72rem;
  letter-spacing:.07em; text-transform:uppercase; margin-bottom:.25rem;}
@media print{
  body{background:#fff; font-size:11pt;}
  .case{page-break-inside:avoid;}
  details{page-break-before:always;}
  details[open] summary{list-style:none;}
}
"""

INTRO = """<p>These are candidate items for the {specialty} reader study, in which a
physician answers, then sees an AI's answer, then may revise. Before we build any more of
them, we need to know whether they are clinically sound.</p>

<p><strong>Where they come from.</strong> Each one starts as an existing board-style exam
question. We keep its original stem and all of its original answer options, and change two
things: any sentence that already reported the confirming test's result is removed, so
there is still something to ask; and the second question, on the next investigation, is
written from scratch, since the source has no equivalent. Every diagnosis option you see
is the exam's own, which is why some questions offer four and others five.</p>

<p><strong>How readers will answer.</strong> For the diagnosis, they rank the options from
most to least likely rather than picking one, and score points for how high they place the
correct answer. Each question still has exactly one correct answer — the ranking is just
how it is asked. The next-investigation question stays a single choice.</p>

<p><strong>Two things to ignore.</strong> The source bank has transcription damage, so
some stems have odd spelling or grammar. Please judge the medicine, not the prose. Patient
names and ages are as the source wrote them.</p>"""

CLOSING = """<p><em>Rough is fine — a sentence per case is plenty. If an item is wrong,
why it is wrong matters more than a verdict. A "this is fine" is just as useful to us as
a problem.</em></p>"""


SCRIPT = """
const CASES = __CASES__;
const KEY = "gi-item-review-v1";
const $ = (id) => document.getElementById(id);
const status = $("status");

// Ranked order per diagnosis question: an array of option letters, best first.
const ranks = {};

function listFor(group){ return document.querySelector('ul.rank[data-group="'+group+'"]'); }

function paint(group){
  const ul = listFor(group); if (!ul) return;
  const order = ranks[group] || [];
  ul.querySelectorAll("button").forEach(btn => {
    const at = order.indexOf(btn.dataset.letter);
    const badge = btn.querySelector(".badge");
    if (at === -1){
      btn.removeAttribute("data-rank");
      badge.textContent = "";
      btn.setAttribute("aria-label", "Not yet ranked");
    } else {
      btn.setAttribute("data-rank", String(at+1));
      badge.textContent = String(at+1);
      btn.setAttribute("aria-label", "Ranked " + (at+1));
    }
  });
  const id = group.slice(1, -3);
  const state = $("s"+id);
  if (state) state.querySelector("strong").textContent = String(order.length);
}

function toggleRank(group, letter){
  const order = ranks[group] || (ranks[group] = []);
  const at = order.indexOf(letter);
  if (at === -1) order.push(letter); else order.splice(at, 1);
  paint(group);
  save();
}

function readForm(){
  const out = {reviewer: $("reviewer").value, overall: $("overall").value, cases: {}};
  for (const id of CASES){
    const q2el = document.querySelector('input[name="c'+id+'_q2"]:checked');
    out.cases[id] = {
      q1: (ranks["c"+id+"_q1"] || []).slice(),
      q2: q2el ? q2el.value : "",
      notes: ($("n"+id)||{}).value || ""
    };
  }
  return out;
}

function writeForm(d){
  if (!d) return;
  $("reviewer").value = d.reviewer || "";
  $("overall").value = d.overall || "";
  for (const id of CASES){
    const c = (d.cases || {})[id]; if (!c) continue;
    if (Array.isArray(c.q1)){
      ranks["c"+id+"_q1"] = c.q1.slice();
      paint("c"+id+"_q1");
    }
    if (c.q2){
      const el = document.getElementById("c"+id+"_q2_"+c.q2);
      if (el) el.checked = true;
    }
    const n = $("n"+id); if (n) n.value = c.notes || "";
  }
}

let saveTimer = null;
function save(){
  clearTimeout(saveTimer);
  saveTimer = setTimeout(() => {
    try { localStorage.setItem(KEY, JSON.stringify(readForm())); } catch (e) {}
    const d = readForm();
    const done = CASES.reduce((n,id) => {
      const c = d.cases[id];
      return n + (c.q1.length ? 1 : 0) + (c.q2 ? 1 : 0);
    }, 0);
    status.textContent = done + " of " + (CASES.length*2)
      + " questions answered. Kept in this browser as you type.";
  }, 250);
}

function asText(){
  const d = readForm();
  const lines = ["Gastroenterology item review",
                 "Reviewer: " + (d.reviewer || "(not given)"),
                 "Date: " + new Date().toISOString().slice(0,10), ""];
  CASES.forEach((id, i) => {
    const c = d.cases[id];
    lines.push("Case " + (i+1) + "  [ref " + id + "]");
    lines.push("  Q1 ranking (best first): " + (c.q1.length ? c.q1.join(" > ") : "-"));
    lines.push("  Q2 investigation:        " + (c.q2 || "-"));
    lines.push("  Notes: " + (c.notes.trim() || "-"));
    lines.push("");
  });
  lines.push("Overall: " + (d.overall.trim() || "-"));
  return lines.join("\\n");
}

document.addEventListener("input", (e) => {
  if (e.target.closest(".wrap")) save();
});
document.addEventListener("change", (e) => {
  if (e.target.closest(".wrap")) save();
});

document.addEventListener("click", (e) => {
  const btn = e.target.closest("ul.rank button");
  if (btn){
    toggleRank(btn.closest("ul.rank").dataset.group, btn.dataset.letter);
    return;
  }
  const reset = e.target.closest("[data-reset]");
  if (reset){
    ranks[reset.dataset.reset] = [];
    paint(reset.dataset.reset);
    save();
  }
});

$("copy").addEventListener("click", async () => {
  const text = asText();
  const box = $("copybox");
  try {
    await navigator.clipboard.writeText(text);
    status.textContent = "Copied. Paste it into your reply.";
    status.classList.add("ok");
    setTimeout(() => status.classList.remove("ok"), 4000);
    return;
  } catch (e) {}
  box.value = text;
  box.hidden = false;
  box.focus();
  box.select();
  status.textContent = "Select the text below and copy it into your reply.";
});

$("clear").addEventListener("click", () => {
  if (!confirm("Clear all your answers and notes?")) return;
  try { localStorage.removeItem(KEY); } catch (e) {}
  document.querySelectorAll(".wrap input[type=radio]").forEach(el => el.checked = false);
  document.querySelectorAll(".wrap textarea").forEach(el => el.value = "");
  document.querySelectorAll("ul.rank").forEach(ul => {
    ranks[ul.dataset.group] = [];
    paint(ul.dataset.group);
  });
  $("reviewer").value = "";
  $("copybox").hidden = true;
  status.textContent = "Cleared.";
});

try {
  const saved = localStorage.getItem(KEY);
  if (saved) { writeForm(JSON.parse(saved)); save(); }
} catch (e) {}
"""


def esc(s):
    return html.escape(str(s or ""))


def render(items, specialty="gastroenterology"):
    title = f"{specialty.capitalize()} Item Review"
    out = [
        f'<title>{esc(title)}</title>',
        '<link rel="stylesheet" href="https://fonts.googleapis.com/css2?'
        'family=Source+Serif+4:opsz,wght@8..60,400;8..60,600&'
        'family=Source+Sans+3:wght@400;600&display=swap">',
        f"<style>{STYLE}</style>",
        '<div class="wrap">',
        '<p class="eyebrow">Reader study &middot; candidate items</p>',
        "<h1>Do these questions hold up?</h1>",
        f'<p class="sub">{len(items)} automatically built {esc(specialty)} items, for a '
        'clinical sanity check. Answer them here, then press <strong>Copy my '
        'answers</strong> and send them back. The key is at the end — please try the '
        'questions first.</p>',
        f'<div class="intro">{INTRO.format(specialty=specialty)}',
        "<p><strong>What we most need your judgement on:</strong></p><ol>",
    ]
    out += [f"<li><strong>{esc(lead)}</strong> {esc(rest)}</li>"
            for lead, rest in CHECKLIST_ITEMS]
    out += ["</ol>", CLOSING, "</div>"]

    out += [
        '<div class="who">',
        '<label for="reviewer">Your name or initials</label>',
        '<input type="text" id="reviewer" autocomplete="name" placeholder="so we can '
        'attribute your comments">',
        "</div>",
    ]

    for i, it in enumerate(items, 1):
        cid = esc(it["source_question_id"])
        out += [
            '<section class="case">',
            f'<p class="eyebrow">Case {i} of {len(items)}</p>',
            f'<p class="vignette">{esc(it["vignette"])}</p>',
        ]
        # Q1 is ranked: physicians score for placing the one correct option high,
        # so the control has to capture an order, not a pick.
        dx = it["diagnosis_item"]
        out += [
            f'<p class="lead">Question 1. {esc(dx["lead_in"])}</p>',
            '<p class="rankhint">Rank these from most to least likely — tap in the order '
            'you would put them. Tap again to undo.</p>',
            f'<ul class="rank" data-group="c{cid}_q1">',
        ]
        for letter, v in (dx["options"] or {}).items():
            out.append(
                f'<li><button type="button" id="c{cid}_q1_{esc(letter)}" '
                f'data-letter="{esc(letter)}"><span class="badge" aria-hidden="true">'
                f'</span><span>{esc(v)}</span></button></li>'
            )
        out += [
            "</ul>",
            f'<p class="rankstate" id="s{cid}"><span>Ranked <strong>0</strong> of '
            f'{len(dx["options"] or {})}</span>'
            f'<button type="button" data-reset="c{cid}_q1">reset</button></p>',
        ]

        ix = it["investigation_item"]
        group = f"c{cid}_q2"
        # Repeated here too, matching the Jotform sheet: Q1 may have scrolled
        # well off-screen by the time a reviewer reaches Q2, and they need the
        # case in front of them to pick a test, not a memory of it.
        out.append(f'<p class="vignette">{esc(it["vignette"])}</p>')
        out.append(f'<p class="lead">Question 2. {esc(ix["lead_in"])}</p>')
        out.append('<ol class="opts">')
        for letter, v in (ix["options"] or {}).items():
            oid = f"{group}_{esc(letter)}"
            out.append(
                f'<li><label for="{oid}"><input type="radio" id="{oid}" '
                f'name="{group}" value="{esc(letter)}">{esc(v)}</label></li>'
            )
        out.append("</ol>")
        out += [
            f'<p class="lead"><label for="n{cid}">Notes on this case</label></p>',
            f'<textarea id="n{cid}" data-case="{cid}" placeholder="Is the vignette '
            "coherent? Is the keyed answer the one you would give? Would you have ordered "
            'a different test first?"></textarea>',
            "</section>",
        ]

    out += [
        '<section class="case">',
        '<p class="eyebrow">Finally</p>',
        '<p class="lead"><label for="overall">Anything about the set as a whole?</label></p>',
        '<textarea id="overall" placeholder="Would items like these work in a reader '
        'study? Anything that would put you off using them?"></textarea>',
        "</section>",
        '<div class="submitbar">',
        '<p class="status" id="status">Your answers are kept in this browser as you type.</p>',
        '<button type="button" id="copy">Copy my answers</button>',
        '<button type="button" class="ghost" id="clear">Clear</button>',
        "</div>",
        '<textarea id="copybox" hidden readonly aria-label="Your answers, ready to copy">'
        "</textarea>",
    ]

    out += ['<details><summary>Answer key &amp; what was removed</summary>',
            '<p class="warn">Please answer all ten questions before opening this — '
            'once you have seen the key we can no longer tell whether an item was '
            'answerable.</p>',
            '<div class="key">']
    for i, it in enumerate(items, 1):
        dx, ix = it["diagnosis_item"], it["investigation_item"]
        out += [
            f"<h3>Case {i}</h3>",
            "<dl>",
            f"<dt>Q1</dt><dd>{esc(dx['correct_choice'])}. {esc(dx.get('correct_answer_text'))}</dd>",
            f"<dt>Q2</dt><dd>{esc(ix['correct_choice'])}. {esc(ix.get('correct_answer_text'))}</dd>",
            f"<dt>Options</dt><dd><span style='color:var(--muted)'>all "
            f"{len(dx.get('options') or {})} diagnosis options are the source exam's own; "
            f"the investigation options are ours</span></dd>",
            "</dl>",
        ]
        for cut in removed_from_stem(it):
            out.append(f'<p class="cut"><em>Removed from the stem</em>{esc(cut)}</p>')
    out += ["</div></details>", "</div>"]
    case_ids = json.dumps([it["source_question_id"] for it in items])
    out.append("<script>" + SCRIPT.replace("__CASES__", case_ids) + "</script>")
    return "\n".join(out)


def load_review_items(input_path, ids, specialty=None):
    """The items behind a review sheet, rebuilt to the current rules.

    Shared with build_jotform.py rather than reimplemented there:
    if each exporter rebuilt its own, the two would drift and a reviewer would
    see a different option order for the same item depending on which sheet
    reached them.
    """
    if specialty is None:
        specialty = specialty_from_input_path(input_path)
    rows = {r["source_question_id"]: r
            for r in (json.loads(l) for l in open(input_path, encoding="utf-8"))}
    medqa_json = MEDQA_JSON_TEMPLATE.format(specialty=specialty)
    medqa = json.load(open(medqa_json, encoding="utf-8"))["questions"]

    items = []
    for qid in ids:
        r = rows[qid]
        # Rebuild from the stored `prepared` block rather than trusting what the
        # run wrote, so the sheet reflects the current rules without paying for
        # another generation pass: the lead-in stripping, and the diagnosis
        # options now that no extra distractor is added.
        sentences = split_sentences(medqa[qid]["question"])
        r["vignette"], r["source_edits"] = build_vignette(
            sentences,
            r["prepared"]["leak_sentence_indices"],
            r["prepared"].get("leak_clause_deletions"),
        )

        dx, _ = build_items(medqa[qid], r["prepared"])
        # The pipeline's own shuffler, NOT gpi's: that one restricts itself to
        # sorted(k for k in opts if k in CHOICES) against a 5-letter A-E set,
        # so a 7-option source silently lost F and G on the review sheet while
        # the stored item kept all seven. Both shufflers agree for 4-5 options.
        _shuffle_options(dx, f"medqa_{qid}:diagnosis")
        # Q1 carries the source's own option keys straight through now, so an
        # 8-option source stays 8 options. Verify nothing was lost instead of
        # capping the count: the old 4-5 cap guarded against build_items
        # zipping the diagnosis options onto A-E, which it no longer does
        # (only the generated Q2 options are zipped onto labels).
        n_opts = len(medqa[qid].get("answer_options") or {})
        if len(dx["options"]) != n_opts:
            raise ValueError(
                f"{qid}: source has {n_opts} options but the rebuilt item has "
                f"{len(dx['options'])} -- a physician would be shown a list with "
                f"options silently dropped"
            )
        key = dx["correct_choice"]
        r["diagnosis_item"] = dict(r["diagnosis_item"],
                                   options=dx["options"],
                                   correct_choice=key,
                                   correct_answer_text=dx["options"][key])
        items.append(r)
    return items


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--ids", nargs="+", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--specialty", help="default: inferred from --input's Data/medqa/<specialty>/ path")
    args = ap.parse_args()

    specialty = args.specialty or specialty_from_input_path(args.input)
    items = load_review_items(args.input, args.ids, specialty=specialty)

    Path(args.output).write_text(render(items, specialty=specialty), encoding="utf-8")
    print(f"wrote {args.output} ({len(items)} cases)")


if __name__ == "__main__":
    main()
