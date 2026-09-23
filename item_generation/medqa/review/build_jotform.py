"""
build_jotform.py

Publish selected MedQA-derived paired items as a Jotform physician review form.

The Jotform sibling of build_sample.py, which renders the same
review to a local HTML file. Both draw their items from load_review_items() in
that module, so a reviewer sees the same vignette and the same option order
whichever sheet reaches them.

Q1 is a Top Choice Ranking widget, and a widget cannot be created through the
API (see jotform_api). So this does not build a form from nothing: it clones a
template form you have already built by hand in the Jotform builder, containing
one Top Choice Ranking field per case and nothing else, then repositions those
widgets into the case pages and writes each one's option list.

    # once, to learn how your template stores its widget settings
    python -m item_generation.medqa.review.build_jotform --inspect-template 25xxxxxxxxxxxxx

    # check the five items and the page layout without touching the account
    python -m item_generation.medqa.review.build_jotform \
        --input Data/medqa/gastroenterology/generated/paired_items_review.jsonl \
        --ids 138665 180407 31655 26314 202621 \
        --dry-run

    # build it
    python -m item_generation.medqa.review.build_jotform \
        --input Data/medqa/gastroenterology/generated/paired_items_review.jsonl \
        --ids 138665 180407 31655 26314 202621 \
        --template-form 25xxxxxxxxxxxxx \
        --title "Gastroenterology item review — round 2"
"""

import argparse
import html
import json
import time
from pathlib import Path

from item_generation.common.review import jotform_api as jf

# The reviewer-facing prose and the review checklist are shared with the HTML
# exporter rather than restated, so the two sheets ask for the same thing. They
# are already HTML, which is what a control_text wants.
from item_generation.medqa.review.build_sample import (
    CHECKLIST_ITEMS,
    CLOSING,
    INTRO,
    load_review_items,
    removed_from_stem,
    specialty_from_input_path,
)

REPO_ROOT = Path(__file__).resolve().parents[3]


def rounds_log_path(specialty):
    return REPO_ROOT / f"Data/medqa/{specialty}/review/rounds.json"

# Deliberately no consent block, no role/experience questions and no hidden PID,
# unlike the derm reader-study forms: this asks a colleague for a clinical
# opinion on draft items, it does not enrol a study participant.

FONT = "Arial,sans-serif"


def esc(s):
    return html.escape(str(s or ""))


def _panel(inner):
    return f'<div style="max-width:660px;font-family:{FONT};">{inner}</div>'


def intro_html(specialty):
    checklist = "".join(
        f"<li style='margin:.4rem 0;'><strong>{esc(lead)}</strong> {esc(rest)}</li>"
        for lead, rest in CHECKLIST_ITEMS
    )
    return _panel(
        f'<div style="font-size:14px;color:#374151;line-height:1.7;">'
        f'{INTRO.format(specialty=specialty)}'
        f'<p style="margin:.85rem 0 .4rem;"><strong>What we most need your '
        f'judgement on:</strong></p>'
        f'<ol style="padding-left:1.3rem;margin:.4rem 0 .9rem;">{checklist}</ol>'
        f"{CLOSING}</div>"
    )


def vignette_html(item, i, n):
    return _panel(
        '<div style="font-size:11px;font-weight:600;color:#9ca3af;'
        'text-transform:uppercase;letter-spacing:0.06em;margin-bottom:0.4rem;">'
        f"Case {i} of {n}</div>"
        '<p style="font-size:15px;color:#111;line-height:1.65;margin:0;">'
        f'{esc(item["vignette"])}</p>'
    )


def lead_html(text):
    return _panel(
        f'<p style="font-size:15px;font-weight:600;color:#111;margin:1rem 0 0;">'
        f"{esc(text)}</p>"
    )


def key_html(items):
    parts = [
        '<div style="background:#fff7ed;border:1px solid #fdba74;border-left:5px solid '
        '#f97316;border-radius:6px;padding:1rem 1.25rem;margin:0 0 1.5rem;">'
        '<p style="font-size:13px;color:#374151;line-height:1.7;margin:0;">'
        "Your answers above are already recorded, so reading this cannot affect them "
        "— but please do not go back and revise them once you have seen it, or we can "
        "no longer tell whether an item was answerable.</p></div>"
    ]
    for i, it in enumerate(items, 1):
        dx, ix = it["diagnosis_item"], it["investigation_item"]
        cut = removed_from_stem(it)
        removed = (
            "".join(
                '<p style="background:#f3f4f6;border-left:3px solid #0f6466;'
                'padding:.5rem .8rem;font-size:13px;margin:.5rem 0 0;">'
                f"{esc(c)}</p>"
                for c in cut
            )
            if cut
            else '<p style="font-size:13px;color:#6b7280;margin:.5rem 0 0;">'
                 "Nothing was removed from this stem — the vignette is the source "
                 "question's own wording.</p>"
        )
        parts.append(
            f'<h3 style="font-size:15px;margin:1.6rem 0 .4rem;">Case {i}</h3>'
            f'<p style="font-size:14px;line-height:1.7;margin:0;">'
            f"<strong>Q1 diagnosis:</strong> {esc(dx.get('correct_answer_text'))}<br>"
            f"<strong>Q2 investigation:</strong> {esc(ix.get('correct_answer_text'))}</p>"
            f'<p style="font-size:12px;color:#6b7280;margin:.3rem 0 0;">All '
            f"{len(dx.get('options') or {})} diagnosis options are the source exam's "
            f"own; the investigation options are ours.</p>"
            f'<p style="font-size:11px;font-weight:600;color:#9ca3af;'
            f'text-transform:uppercase;letter-spacing:.06em;margin:.7rem 0 0;">'
            f"Removed from the stem</p>{removed}"
        )
    return _panel(
        f'<div style="font-size:14px;color:#374151;line-height:1.7;">'
        f"{''.join(parts)}</div>"
    )


# ── Layout ────────────────────────────────────────────────────────────────────

WIDGET_SLOT = "__widget__"


def plan_layout(items, specialty):
    """The whole form as a flat list, one entry per question.

    An entry is either a question dict to POST, or (WIDGET_SLOT, case_index)
    marking where a cloned ranking widget has to be moved to. Orders are
    assigned by position afterwards, so the widgets land inside their case page.
    """
    n = len(items)
    out = [
        jf.free_text(intro_html(specialty)),
        jf.textbox("Your name or initials", hint="so we can attribute your comments"),
        jf.page_break("Start"),
    ]

    for i, it in enumerate(items, 1):
        dx, ix = it["diagnosis_item"], it["investigation_item"]
        out += [
            jf.section_header(f"Case {i} of {n}"),
            jf.free_text(vignette_html(it, i, n)),
            jf.free_text(lead_html(f"Question 1. {dx['lead_in']}")),
            (WIDGET_SLOT, i - 1),
            # Q2 sits on its own page so the ranking is locked before the
            # investigations are seen. Q2 now names one test per diagnosis
            # option, so side by side a specialist would read the tests
            # backwards to identify the intended answer to Q1 -- and Q1 is the
            # preregistered measure. Reviewers see the same sequencing that
            # study participants will.
            jf.page_break("Continue"),
            # Repeat the vignette on Q2's own page -- Q1 is a page back by now,
            # and the reviewer needs the case in front of them to pick a test,
            # not a memory of it.
            jf.free_text(vignette_html(it, i, n)),
            jf.free_text(lead_html(f"Question 2. {ix['lead_in']}")),
            jf.radio_question(
                "Select one.",
                {k: f"{k}. {v}" for k, v in (ix["options"] or {}).items()},
            ),
            jf.textarea(
                "Notes on this case",
                hint="Is the vignette coherent? Is the keyed answer the one you would "
                     "give? Would you have ordered a different test first?",
            ),
            jf.page_break("Next case" if i < n else "Finish"),
        ]

    out += [
        jf.section_header("Finally"),
        jf.textarea(
            "Anything about the set as a whole?",
            hint="Would items like these work in a reader study? Anything that would "
                 "put you off using them?",
        ),
        jf.page_break("See the answer key"),
        jf.section_header("Answer key & what was removed"),
        jf.free_text(key_html(items)),
        jf.submit_button("Submit"),
    ]
    return out


def widget_settings(item, i):
    """The Top Choice Ranking settings for one case.

    optionList is newline-separated, and in the order load_review_items
    produced -- that is the seeded shuffle the pipeline applies to counter the
    source pool's heavy bias towards A, so it must not be re-sorted here.
    """
    options = list((item["diagnosis_item"]["options"] or {}).values())
    for o in options:
        if "\n" in o or "\r" in o:
            raise ValueError(
                f"case {i} option contains a newline, which is the optionList "
                f"delimiter: {o!r}"
            )
    n = len(options)
    return {
        "text": "Rank these from most to least likely (1 = most likely).",
        "questionLabel": "Rank these from most to least likely (1 = most likely).",
        "optionList": "\n".join(options),
        # Both bounds at n, so a partial ranking cannot be submitted: an item
        # is only informative if we know where the reviewer put every option.
        "minRankedChoices": str(n),
        "maxRankedChoices": str(n),
        "allowTies": "No",
        # A single human-readable "1. x\n2. y" string, since these submissions
        # get read in Jotform's UI rather than parsed.
        "saveFormat": "ranked_list",
    }


# ── Modes ─────────────────────────────────────────────────────────────────────

def inspect_template(template_id):
    """Print the template's widget fields verbatim.

    This is the one thing the public documentation does not settle: whether a
    widget's settings are ordinary flat question properties (optionList, ...) or
    a single encoded blob. Everything this script writes to a widget depends on
    the answer, so look before building.
    """
    widgets = jf.widget_questions(template_id)
    print(f"{len(widgets)} widget field(s) on form {template_id}\n")
    for w in widgets:
        print(json.dumps(w, indent=2, sort_keys=True))
        print()
    if not widgets:
        print("No control_widget fields found — is this the right form, and does it\n"
              "contain the Top Choice Ranking fields?")
        return
    keys = sorted(set(widgets[0]) - {"qid"})
    print(f"properties present on the first widget:\n  {', '.join(keys)}\n")
    expected = {"optionList", "maxRankedChoices", "minRankedChoices",
                "allowTies", "saveFormat"}
    found = expected & set(keys)
    if found:
        print(f"settings ARE flat question properties (found: {', '.join(sorted(found))})\n"
              "-> this script's widget writes will work as-is")
    else:
        print("none of optionList/maxRankedChoices/minRankedChoices/allowTies/"
              "saveFormat\nappear as flat properties. The settings are stored some "
              "other way, so\nwidget_settings() cannot be written through "
              "update_question as written —\nset the five option lists by hand in the "
              "template instead (use --dry-run\nto print them).")


def dry_run(items, layout):
    n_widgets = sum(1 for e in layout if isinstance(e, tuple))
    pages = sum(1 for e in layout if not isinstance(e, tuple)
                and e.get("type") == "control_pagebreak") + 1
    print(f"{len(items)} cases -> {len(layout)} questions across {pages} pages "
          f"({n_widgets} ranking widgets, {len(layout) - n_widgets} to POST)\n")
    for i, it in enumerate(items, 1):
        dx, ix = it["diagnosis_item"], it["investigation_item"]
        s = widget_settings(it, i)
        cut = removed_from_stem(it)
        print(f"── Case {i}  [ref {it['source_question_id']}]  "
              f"{len(dx['options'])} diagnosis options, {len(cut)} cut(s) removed")
        print(f"   vignette: {it['vignette'][:100]}...")
        print(f"   Q1 key:   {dx.get('correct_answer_text')}")
        print(f"   Q2 key:   {ix.get('correct_answer_text')}")
        print(f"   ranking bounds: min={s['minRankedChoices']} max={s['maxRankedChoices']}")
        print("   optionList, as the widget will receive it:")
        for line in s["optionList"].split("\n"):
            print(f"     | {line}")
        print()
    print("No API calls were made.")


def build(items, layout, template_id, title):
    widgets = jf.widget_questions(template_id)
    slots = [e for e in layout if isinstance(e, tuple)]
    if len(widgets) < len(slots):
        raise SystemExit(
            f"template {template_id} has {len(widgets)} Top Choice Ranking field(s) "
            f"but this form needs {len(slots)}. Add the missing ones in the Jotform "
            f"builder, or pass fewer --ids."
        )

    print(f"Cloning template {template_id}")
    form_id = jf.clone_form(template_id, title)
    print(f"  Form ID: {form_id}")

    cloned = jf.widget_questions(form_id)
    if len(cloned) < len(slots):
        raise SystemExit(
            f"clone carried {len(cloned)} Top Choice Ranking widget(s), expected "
            f"{len(slots)} — form {form_id} left in place for inspection"
        )
    keep = {w["qid"] for w in cloned[:len(slots)]}
    cloned = cloned[:len(slots)]

    # The template may be a clone of an unrelated form (its own intro, consent,
    # other cases, other widget kinds) with the ranking widgets simply added
    # into it. Nothing on it belongs in this review form except those widgets,
    # so strip everything else out of THIS clone before laying it out -- the
    # template itself is untouched and stays reusable.
    all_qs = jf.list_questions(form_id)
    to_strip = [qid for qid in all_qs if qid not in keep]
    if to_strip:
        print(f"  Stripping {len(to_strip)} question(s) carried over from the "
              f"template, keeping only its {len(keep)} Top Choice Ranking widget(s)")
        for qid in to_strip:
            jf.delete_question(form_id, qid)

    # Park the widgets beyond the end of the form before adding anything, so a
    # new question never shares an order with a widget even transiently.
    for k, w in enumerate(cloned):
        jf.update_question(form_id, w["qid"], {"order": 900 + k})

    to_post, orders, widget_orders = [], [], {}
    for pos, entry in enumerate(layout, start=1):
        if isinstance(entry, tuple):
            widget_orders[entry[1]] = pos
        else:
            to_post.append(entry)
            orders.append(pos)

    chunk = 50
    n_chunks = (len(to_post) + chunk - 1) // chunk
    for ci, i in enumerate(range(0, len(to_post), chunk)):
        print(f"  Uploading chunk {ci + 1}/{n_chunks} "
              f"(questions {i + 1}–{min(i + chunk, len(to_post))})")
        jf.add_questions(form_id, to_post[i:i + chunk], orders[i:i + chunk])
        time.sleep(1.0)

    print("  Configuring ranking widgets")
    for case_ix, order in sorted(widget_orders.items()):
        w = cloned[case_ix]
        props = widget_settings(items[case_ix], case_ix + 1)
        props["order"] = order
        jf.update_question(form_id, w["qid"], props)
        print(f"    case {case_ix + 1} -> qid {w['qid']} at order {order}")

    url = f"https://eu.jotform.com/{form_id}"
    print(f"\n  URL: {url}")
    if jf.limit_left is not None:
        print(f"  API calls left today: {jf.limit_left}")
    return form_id, url


def log_round(form_id, url, ids, title, specialty):
    """Record which items were shown. Round 1's set had to be recovered from a
    JS array baked into the rendered HTML, because nothing recorded it."""
    log_path = rounds_log_path(specialty)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    rounds = []
    if log_path.exists():
        rounds = json.loads(log_path.read_text(encoding="utf-8"))
    rounds.append({
        "date": time.strftime("%Y-%m-%d"),
        "channel": "jotform",
        "title": title,
        "form_id": form_id,
        "url": url,
        "ids": list(ids),
    })
    log_path.write_text(json.dumps(rounds, indent=2) + "\n", encoding="utf-8")
    print(f"  recorded in {log_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inspect-template", metavar="FORM_ID",
                    help="print the template's widget fields and exit")
    ap.add_argument("--input")
    ap.add_argument("--ids", nargs="+")
    ap.add_argument("--template-form", help="form id to clone; omit with --dry-run")
    ap.add_argument("--title", help="default: '<Specialty> item review'")
    ap.add_argument("--specialty", help="default: inferred from --input's Data/medqa/<specialty>/ path")
    ap.add_argument("--dry-run", action="store_true",
                    help="build the layout and print it without any API calls")
    args = ap.parse_args()

    if args.inspect_template:
        inspect_template(args.inspect_template)
        return

    if not args.input or not args.ids:
        ap.error("--input and --ids are required unless --inspect-template is given")

    specialty = args.specialty or specialty_from_input_path(args.input)
    title = args.title or f"{specialty.capitalize()} item review"

    items = load_review_items(args.input, args.ids, specialty=specialty)
    layout = plan_layout(items, specialty)

    if args.dry_run:
        dry_run(items, layout)
        return

    if not args.template_form:
        ap.error("--template-form is required to build (or pass --dry-run)")

    form_id, url = build(items, layout, args.template_form, title)
    log_round(form_id, url, args.ids, title, specialty)


if __name__ == "__main__":
    main()
