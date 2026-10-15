"""
Create Jotform reader-study surveys for the RANKING arm.

The ranking arm's sibling of 07_create_jotform_survey.py (the MCQ arm), which
this deliberately does not import from or modify -- see jotform_api.py's
docstring for why: that script has already produced live forms with real
submissions, so it stays untouched and this arm gets its own file.

Each case is ranked TWICE: once before the AI's answer/sources are shown
("first impression") and once after ("final answer"), then gets a Q2
next-investigation question with no AI answer (attached by
01c_ranking_add_investigation.py). The rankings mirror the MCQ arm's
before/after radio design -- this is what the RAIR/RSR reliance metrics in
reader_study_analysis.py need (a pre- and post-AI-exposure answer to measure
how much the AI shifted the physician's differential). That means 2 Top Choice
Ranking widgets per case.

Q1 is a Top Choice Ranking widget, and a widget cannot be created through the
API (see jotform_api's docstring). So, like build_jotform.py, this does not
build a form from nothing: it clones a template form you have already built by
hand in the Jotform builder containing enough Top Choice Ranking fields (2 per
case: one for the before-AI ranking, one for the after-AI ranking), then
repositions those widgets into the case pages and writes each one's option
list. Use --inspect-template once to confirm the template's widget settings
are the flat properties this script expects to write.

    # once, to learn how your template stores its widget settings
    python -m scripts.reader_study.07_create_jotform_survey_ranking --inspect-template 262602567758063

    # check the layout and widget capacity without touching the account
    python -m scripts.reader_study.07_create_jotform_survey_ranking \
        --input-dir reader_studies/gastroenterology/materials_ranked_choice \
        --template-form 262602567758063 --groups group_01 --dry-run

    # build one group's form
    python -m scripts.reader_study.07_create_jotform_survey_ranking \
        --input-dir reader_studies/gastroenterology/materials_ranked_choice \
        --template-form 262602567758063 --specialty gastroenterology --groups group_01
"""

import argparse
import html
import json
import re
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
# item_generation is a top-level package at the repo root, which is only on
# sys.path when this is run as `python -m` or from repo-root cwd -- not when
# invoked as `python scripts/reader_study/07_....py` (the usual way scripts in
# this directory are run), which puts scripts/reader_study/ on sys.path instead.
sys.path.insert(0, str(REPO_ROOT))

from item_generation.common.review import jotform_api as jf  # noqa: E402

# ── Config ─────────────────────────────────────────────────────────────────────
INPUT_DIR = Path("./reader_studies/gastroenterology/materials_ranked_choice")
URL_MAP   = INPUT_DIR / "file_urls.json"   # produced by 06_upload_files.py

# Set to a list of group names to create only those forms, or None for all.
GROUPS_TO_CREATE: list[str] | None = None

# Cap the number of cases per form (for a quick layout/widget-capacity check);
# None builds every case in the group file.
MAX_CASES: int | None = None

# --no-intro: leave out the intro page (role/experience questions, consent) so the
# form opens on case 1. For tutorial/demo forms only, never for study forms.
NO_INTRO: bool = False

SOURCE_DISPLAY: str = "pdf"   # "pdf" (iframe) | "image" (img tag)
DKFZ_LOGO_URL: str = "https://i.ibb.co/gZj2dQVG/DKFZ-Logo-horiz-en-Black-Blue-RGB-Avance.png"
ROLE_Q_TEXT: str = "What best describes your current role?"

# Same shape as 07_create_jotform_survey.py's SPECIALTIES -- duplicated rather
# than imported, for the same "don't couple to the live MCQ script" reason.
# tag: short form used in the Jotform title ("GastroLLM Ranking Study — group_01"),
# matching the MCQ arm's "GastroLLM Study — group_01".
# gp: offer "General Practitioner" as a role and ask GP years (gastro's panel
# is specialists only).
# article: "a" or "an" before the practitioner noun ("worked as an ophthalmologist").
SPECIALTIES: dict[str, dict] = {
    "dermatology":      {"name": "Dermatology",      "practitioner": "Dermatologist",      "tag": "Derma",  "gp": True,  "article": "a"},
    "gastroenterology": {"name": "Gastroenterology", "practitioner": "Gastroenterologist", "tag": "Gastro", "gp": False, "article": "a"},
    "urology":          {"name": "Urology",          "practitioner": "Urologist",          "tag": "Uro",    "gp": False, "article": "a"},
    "ophthalmology":    {"name": "Ophthalmology",    "practitioner": "Ophthalmologist",    "tag": "Ophtho", "gp": False, "article": "an"},
}
SPECIALTY: str = "gastroenterology"
# ──────────────────────────────────────────────────────────────────────────────

WIDGET_SLOT = "__widget__"   # (WIDGET_SLOT, slot_index) marks a widget's position in plan_layout
RANK_CHECK = "_rank_check_slot"   # key on a helper question: which widget slot it checks (stripped before upload)
RANK_CHECK_TEXT = "Ranking status"
RANK_CHECK_DONE = "✓ All options ranked"   # value the condition writes into the field


def rank_check_question(slot_index: int) -> dict:
    """Required, read-only field placed right after a ranking widget.

    Jotform's Next button only checks that a required widget's value is not
    empty -- it never asks the widget whether the ranking is complete -- so a
    physician could rank one option and move on. This field is filled with
    RANK_CHECK_DONE by a form condition only when every option is ranked (see
    rank_check_condition), so an incomplete ranking leaves it empty and Jotform's
    ordinary required check blocks the page."""
    return {
        "type": "control_textbox",
        "text": RANK_CHECK_TEXT,
        "subLabel": "Rank every option above to continue.",
        "required": "Yes",
        "readonly": "Yes",
        "labelAlign": "Left",
        "size": "22",
        RANK_CHECK: slot_index,
    }


def rank_check_condition(widget_qid: str, check_qid: str, n_options: int) -> dict:
    """Fill the check field with RANK_CHECK_DONE when the widget's answer has an "N. " line.

    The widget saves one "rank. option" line per ranked option (saveFormat ranked_list), so rank N appears
    only once all N options are ranked. One condition per check field: two
    calculation conditions writing the same field reset each other in Jotform.
    Jotform empties the field again when the condition stops being true (an
    option removed), which is what keeps Next blocked.

    Every condition needs its own "id": Jotform finds a condition's calculation
    by that id, so with none set all calculations match and every widget
    fires the last one (only the last check field ever fills)."""
    return {
        "type": "calculation", "link": "Any", "priority": "0",
        "terms": json.dumps([{"id": "term_0", "field": widget_qid, "operator": "contains",
                              "value": f"{n_options}. ", "isError": False}]),
        "action": json.dumps([{"id": "action_0", "resultField": check_qid, "equation": RANK_CHECK_DONE,
                               "showBeforeInput": False, "showAfterInput": False, "isError": False}]),
    }

def rank_check_css(check_qids: list[str]) -> str:
    """Form CSS that hides the rank-check fields.

    The field takes no space and shows nothing while the ranking is fine. When
    Next is pressed on an incomplete ranking, only a plain red line appears
    under the widget instead of "This field is required.". The input is shrunk
    to 1px rather than display:none, so Jotform still validates it."""
    sel = lambda suffix: ", ".join(f"#id_{q}{suffix}" for q in check_qids)
    return f"""
/* rank-check fields: invisible until Next is pressed on an incomplete ranking */
{sel('')} {{ padding-top: 0 !important; padding-bottom: 0 !important; margin-top: 0 !important; margin-bottom: 0 !important; min-height: 0 !important; }}
{sel(' .form-label')}, {sel(' .form-sub-label')} {{ display: none !important; }}
{sel(' input')} {{ position: absolute !important; width: 1px !important; height: 1px !important; opacity: 0 !important; pointer-events: none !important; border: 0 !important; }}
{sel('.form-line-error')} {{ background: none !important; box-shadow: none !important; }}
{sel(' .form-error-message')} {{ font-size: 0 !important; background: none !important; box-shadow: none !important; padding: 0 !important; margin: 4px 0 0 !important; position: static !important; }}
{sel(' .form-error-message *')} {{ display: none !important; }}
{sel(' .form-error-message::after')} {{ content: "Please rank all options above before continuing."; font-size: 15px; font-weight: 500; color: #d92d20; }}
"""

# 01c_ranking_add_investigation.py ends every stem with this ranking lead-in. On the
# Q2 page it is dropped (Q2 asks about tests, not ranking). Step 04 may have
# bolded any of its words, so tags are allowed between them.
RANKING_LEAD_IN = "Rank the diagnoses from most to least likely."
_TAGS = r"(?:\s|</?strong>)*"
# Before the lead-in only opening tags: a </strong> there closes the stem's last
# sentence, and cutting it left that sentence's bold open on the Q2 page.
_OPEN_TAGS = r"(?:\s|<strong>)*"
_RANKING_LEAD_IN_RE = re.compile(
    _OPEN_TAGS + _TAGS.join(re.escape(w) for w in RANKING_LEAD_IN.rstrip(".").split())
    + _TAGS + r"\.?" + _TAGS + r"$"   # the full stop can sit outside a closing tag
)


# Q2 question shown on every case, in place of the lead-in stored with the
# investigation item. Q2 is exploratory and unscored, so it asks what the reader
# would order rather than for the keyed test.
Q2_LEAD_IN = "Which test would you order for this patient?"


def stem_without_lead_in(question: str) -> str | None:
    """The stem minus its trailing ranking lead-in, or None if it isn't there."""
    m = _RANKING_LEAD_IN_RE.search(question)
    return question[: m.start()].rstrip() if m else None


# 06b_source_names.py output (group/case_XX_source_N -> {"kind", "name"}), loaded in
# main() when the input dir has one. When loaded, every source must have a name.
SOURCE_NAMES: dict[str, dict] = {}


def source_heading_html(i: int, key: str) -> str:
    """"Cited Source N", plus the document it comes from when source names are loaded."""
    out = (f'<div style="font-size:16px;font-weight:700;color:#1f2937;text-transform:uppercase;'
           f'letter-spacing:0.08em;text-align:center;margin:0 0 8px;">Cited Source {i + 1}</div>')
    if SOURCE_NAMES:
        if key not in SOURCE_NAMES:
            raise KeyError(f"No source name for {key!r} -- rerun 06b_source_names.py")
        out += (f'<div style="font-size:13px;color:#4b5563;text-align:center;line-height:1.5;'
                f'margin:-4px 0 10px;">{html.escape(SOURCE_NAMES[key]["name"])}</div>')
    return out


def load_url_map(path: Path) -> dict[str, str]:
    if not path.exists():
        print(f"  NOTE: {path} not found -- source URLs will show as MISSING "
              f"(fine for --dry-run before 06_upload_files.py has run, not for a real build)")
        return {}
    with open(path, encoding="utf-8") as f:
        return json.load(f)


# ── Intro / outro pages ────────────────────────────────────────────────────────

AI_USE_OPTIONS = "Never|Once or twice|Less than monthly|Monthly|Weekly or more often"
AI_USE_Q_TEXTS = [
    "In the past 12 months, how often have you used an AI chatbot to look up medical information for your clinical work?",
    "In the past 12 months, how often have you used an AI chatbot to help make a decision about a specific patient's diagnosis, investigation, or treatment?",
]


def ai_use_questions() -> list[dict]:
    """Prior generative-AI use, asked right after the background questions."""
    return [{
        "type": "control_radio",
        "text": text,
        "options": AI_USE_OPTIONS,
        "required": "Yes",
        "columns": "1",
        "labelAlign": "Top",
    } for text in AI_USE_Q_TEXTS]


def intro_page_questions(n_cases: int) -> list[dict]:
    sp = SPECIALTIES[SPECIALTY]
    name, practitioner = sp["name"], sp["practitioner"]
    gp_role = "|General Practitioner" if sp["gp"] else ""

    questions = [jf.hidden_field("PID")]
    if DKFZ_LOGO_URL:
        questions.append(jf.free_text(
            f'<img src="{DKFZ_LOGO_URL}" alt="DKFZ" style="height:60px;width:auto;display:block;margin-bottom:1rem;">'
        ))
    questions += [
        jf.section_header(f"{name} LLM Study"),
        {
            "type": "control_radio",
            "text": ROLE_Q_TEXT,
            "options": f"Medical student|Resident (non-{name.lower()})|{name} resident{gp_role}|{practitioner}",
            "required": "Yes",
            "allowOther": "Yes",
            "otherText": "Other",
            "columns": "1",
            "labelAlign": "Top",
        },
        {
            "type": "control_dropdown",
            "text": f"How many years have you worked as {sp['article']} {practitioner.lower()} after completing residency?",
            "options": "< 1 year|1-3 years|4-9 years|10+ years",
            "required": "Yes",
        },
        *([{
            "type": "control_dropdown",
            "text": "How many years have you worked as a General Practitioner after completing residency?",
            "options": "< 1 year|1-3 years|4-9 years|10+ years",
            "required": "Yes",
        }] if sp["gp"] else []),
        {
            "type": "control_radio",
            "text": f"Are you board certified in {name.lower()}?",
            "options": "Yes|No",
            "required": "Yes",
        },
        *ai_use_questions(),
        jf.free_text(f"""<div style="max-width:660px;font-family:Arial,sans-serif;font-size:14px;color:#374151;line-height:1.7;">
  <p style="font-size:16px;font-weight:600;color:#111;margin:0 0 1rem;">Participant Information and Consent</p>
  <p style="margin:0 0 0.85rem;">You are invited to participate in a research study conducted by the German Cancer Research Center (DKFZ) evaluating an LLM system for {name.lower()} question answering.</p>
  <p style="margin:0 0 0.85rem;">Participation involves ranking the differential diagnosis for {n_cases} {name.lower()} cases, both before and after reviewing an LLM-generated answer and its cited texts from clinical literature, and choosing a next diagnostic test for each case. Participation is voluntary, and you may withdraw at any time.</p>
  <p style="margin:0 0 0.85rem;">Your responses will be stored and analyzed in pseudonymized form. Only the research team will have access to the data. Results will be reported only in aggregated form and no participant will be identifiable.</p>
  <p style="margin:0;">By proceeding, you confirm that you have read this information and voluntarily agree to participate in the study.</p>
</div>"""),
        {
            "type": "control_checkbox",
            "text": "Informed consent",
            "options": "I have read the study information and agree to participate",
            "required": "Yes",
        },
        {
            "type": "control_checkbox",
            "text": "Use of AI Tools",
            "options": "I agree not to use ChatGPT or other AI tools to answer the questions",
            "required": "Yes",
        },
        jf.page_break("Start"),
    ]
    return questions


def final_page_questions() -> list[dict]:
    return [
        jf.section_header("Thank you"),
        jf.free_text('<p style="font-family:Arial,sans-serif;font-size:15px;color:#374151;">You have completed all cases. Click <strong>Submit</strong> to send your responses.</p>'),
        jf.textarea(
            "Did you experience any technical difficulties? (e.g. broken or missing images, slow loading, display issues)",
            hint="Leave blank if everything worked fine.",
        ),
        jf.submit_button("Submit"),
    ]


# ── Per-case content ────────────────────────────────────────────────────────────

def question_html(question: str) -> str:
    """The case text as HTML. A <p> collapses line breaks, which ran lab lists and
    urinalysis results into one line, so each one becomes a <br>. A table written into
    the case as one-line HTML (<table>...</table>) is left as it is."""
    return question.strip().replace("\n", "<br>")


def vignette_html(question: str) -> str:
    return f"""<div style="max-width:660px;padding:1.5rem;font-family:Arial,sans-serif;user-select:none;-webkit-user-select:none;">
  <div style="margin-bottom:1.25rem;">
    <div style="font-size:11px;font-weight:600;color:#9ca3af;text-transform:uppercase;letter-spacing:0.06em;margin-bottom:0.4rem;">Question</div>
    <div style="font-size:15px;color:#111;line-height:1.65;margin:0;">{question_html(question)}</div>
  </div>
</div>"""


def sources_html(question: str, llm_ans: str, llm_text: str) -> str:
    return f"""<div style="max-width:660px;padding:1.5rem;font-family:Arial,sans-serif;user-select:none;-webkit-user-select:none;">
  <div style="margin-bottom:1.25rem;">
    <div style="font-size:11px;font-weight:600;color:#9ca3af;text-transform:uppercase;letter-spacing:0.06em;margin-bottom:0.4rem;">Question</div>
    <div style="font-size:15px;color:#111;line-height:1.65;margin:0;">{question_html(question)}</div>
  </div>
  <hr style="border:none;border-top:1px solid #e5e7eb;margin:1.25rem 0;">
  <div style="background:#f3f7fc;border:1px solid #dbeafe;border-radius:10px;padding:1rem 1.25rem;margin-bottom:1.25rem;">
    <div style="font-size:11px;font-weight:600;color:#93afd4;text-transform:uppercase;letter-spacing:0.06em;margin-bottom:0.35rem;">LLM answer</div>
    <div style="font-size:17px;font-weight:600;color:#185FA5;line-height:1.4;">{llm_ans}. {llm_text}</div>
  </div>
    <div style="border-left:3px solid #185FA5;padding:0.75rem 1rem;">
    <p style="font-size:14px;line-height:1.7;font-style:italic;font-weight:600;margin:0;">The LLM cited the following texts from clinical literature when generating its answer.</p>
  </div>
</div>"""


# The Q2 page repeats the reader's final (after-AI) ranking, piped from its
# widget with Jotform's {fieldName} syntax. The widget's name is only known once
# the template is cloned, so the layout carries this per-slot placeholder and
# create_group_form swaps in the real {name} before upload.
CHOSEN_RANKING_TOKEN = "__chosen_ranking_slot_{}__"


def chosen_ranking_html(slot_index: int) -> str:
    return (
        '<p style="max-width:660px;padding:0 1.5rem;font-family:Arial,sans-serif;font-size:15px;'
        'color:#111;line-height:1.65;margin:0 0 0.5rem;">'
        f'<strong>Your chosen ranking:</strong><br>{CHOSEN_RANKING_TOKEN.format(slot_index)}</p>'
    )


def build_case_layout(
    case: dict,
    group_name: str,
    url_map: dict[str, str],
    slot_index: int,
    case_no: int,
    last_case: bool,
) -> tuple[list, int]:
    """Returns (layout entries for this case, next free slot_index). Two widget
    slots are consumed: slot_index (before) and slot_index + 1 (after).
    case_no is the 1-based position shown to readers; case_index stays the
    file key, which differs once a manifest has been reordered."""
    q        = case["question"]
    opts     = case["answer_options"]
    llm_ans  = case["llm_chosen_answer"]
    llm_text = opts.get(llm_ans, "")
    case_idx = case["case_index"]
    sources  = case["used_sources"]

    entries: list = []

    # ── Page A: first-impression ranking, before the AI answer is shown ────────
    entries.append(jf.section_header(f"Case {case_no}"))
    entries.append(jf.free_text(vignette_html(q)))
    entries.append(jf.free_text(
        '<p style="font-family:Arial,sans-serif;font-size:14px;color:#374151;margin:0 0 0.5rem;">'
        "Rank these from most to least likely (1 = most likely).</p>"
    ))
    entries.append((WIDGET_SLOT, slot_index))
    entries.append(rank_check_question(slot_index))
    entries.append(jf.page_break("View AI's answer"))

    # ── Page B: sources + rating, then the final ranking ────────────────────────
    entries.append(jf.section_header(f"Case {case_no}"))
    entries.append(jf.free_text(sources_html(q, llm_ans, llm_text)))

    for i, src in enumerate(sources):
        doc_id  = src["document_id"]
        key     = f"{group_name}/case_{case_idx:02d}_source_{doc_id}"
        src_url = url_map.get(key, "MISSING-URL")

        src_embed = (
            jf.pdf_iframe(src_url, INPUT_DIR / f"{key}.pdf")
            if SOURCE_DISPLAY == "pdf"
            else f'<img src="{src_url}" alt="Source {doc_id}" style="width:100%;max-width:700px;height:auto;display:block;margin:0;padding:0;">'
        )
        entries.append(jf.free_text(
            f'<div style="margin:0.5rem 0 0;padding:0;">'
            f'{source_heading_html(i, key)}'
            f'{src_embed}'
            f'<div style="background:#fff7ed;border:1px solid #fdba74;border-left:5px solid #f97316;border-radius:6px;padding:1rem 1.25rem;margin:1.5rem 0 0;display:flex;align-items:flex-start;gap:0.6rem;"><span style="font-size:20px;line-height:1.5;flex-shrink:0;">\U0001f4a1</span><p style="font-size:12px;color:#374151;line-height:1.7;margin:0;">Rate how well the above cited text supports the LLM\'s answer, <span style="font-weight:700;color:#111;background:#fef08a;padding:1px 5px;border-radius:3px;">regardless of whether you believe that answer is correct.</span> An LLM answer may be incorrect yet still be supported by the cited texts, or correct yet not supported by the cited texts.</p></div>'
            f'<p style="font-size:14px;font-weight:700;line-height:1.5;margin:1.5rem 0 0;"><span style="color:#b45309;">Reminder — LLM\'s answer was </span><span style="color:#185FA5;">{llm_ans}. {llm_text}</span></p>'
            f'</div>'
        ))
        entries.append(jf.radio_question(
            label="<strong>Does the above cited text contain information that supports the LLM's answer?</strong>",
            options={"Supports": "Supports", "Does not support": "Does not support"},
        ))
        entries.append(jf.free_text(
            f'<hr style="border:none;border-top:{"4px" if i == len(sources) - 1 else "2px"} solid #e5e7eb;margin:1.5rem 0;">'
        ))

    entries.append(jf.free_text(
        '<p style="font-family:Arial,sans-serif;font-size:14px;font-weight:700;color:#111;margin:0 0 0.5rem;">'
        "Having seen the LLM's answer and cited texts, rank the diagnoses below again.</p>"
    ))
    entries.append((WIDGET_SLOT, slot_index + 1))
    entries.append(rank_check_question(slot_index + 1))
    entries.append(jf.page_break("Continue"))

    # ── Page C: Q2 investigation, no AI answer ─────────────────────────────────
    # Own page, after BOTH rankings: the test options can point back at the
    # intended diagnosis, so shown earlier they would bias the first-impression
    # ranking, and shown between the rankings they would blur the AI's effect
    # on the second. The case is repeated because Q1 is a page back by now.
    inv = case.get("investigation")
    if not inv:
        raise SystemExit(
            f"question_id={case['question_id']} has no 'investigation' field -- run "
            f"01c_ranking_add_investigation.py on the manifests before 02-05"
        )
    entries.append(jf.section_header(f"Case {case_no}"))
    entries.append(jf.free_text(vignette_html(stem_without_lead_in(q) or q)
                                + chosen_ranking_html(slot_index + 1)))
    entries.append(jf.radio_question(
        f"<strong>{Q2_LEAD_IN}</strong>",
        {k: f"{k}. {v}" for k, v in inv["options"].items()},
    ))
    entries.append(jf.page_break("Finish" if last_case else "Next case"))

    return entries, slot_index + 2


def plan_layout(cases: list[dict], group_name: str, url_map: dict[str, str]) -> tuple[list, int]:
    """Returns (full layout, total widget slots needed)."""
    layout = [] if NO_INTRO else intro_page_questions(len(cases))
    slot_index = 0
    for i, case in enumerate(cases):
        entries, slot_index = build_case_layout(
            case, group_name, url_map, slot_index,
            case_no=i + 1, last_case=(i == len(cases) - 1),
        )
        layout += entries
    layout += final_page_questions()
    return layout, slot_index


def widget_settings(case: dict, stage: str) -> dict:
    """Top Choice Ranking settings for one case's before/after widget.

    optionList is newline-separated and sorted alphabetically (case-insensitive)
    for BOTH stages -- reshuffling between before/after would make the two
    rankings incomparable, which defeats the point of asking twice.
    """
    options = sorted(case["answer_options"].values(), key=str.casefold)
    for o in options:
        if "\n" in o or "\r" in o:
            raise ValueError(
                f"question_id={case['question_id']} option contains a newline, which "
                f"is the optionList delimiter: {o!r}"
            )
    n = len(options)
    # rank_check_condition detects a complete ranking by the "N. " line; an option
    # that itself contains "N." would fill the check field too early.
    for o in options:
        if f"{n}." in o:
            raise ValueError(f"question_id={case['question_id']} option {o!r} contains {n}., "
                             f"which would pass the complete-ranking check early")
    label = (
        "Before seeing the AI's answer, rank these from most to least likely (1 = most likely)."
        if stage == "before" else
        "Having seen the AI's answer and cited sources, rank these from most to least likely (1 = most likely)."
    )
    return {
        "text": label,
        "questionLabel": label,
        "optionList": "\n".join(options),
        # Both bounds at n: a partial ranking cannot be submitted, since an item
        # is only informative if we know where the physician put every option.
        "minRankedChoices": str(n),
        "maxRankedChoices": str(n),
        # The template's widgets are optional; min/max above only bind once a
        # physician starts ranking, so without this a ranking can be skipped.
        "required": "Yes",
        "allowTies": "No",
        "saveFormat": "ranked_list",
    }


def practitioner_only_condition(questions: dict[str, dict]) -> dict:
    """Jotform condition: show the practitioner-years and board-certification
    questions only when the role answer is the specialist (e.g. Gastroenterologist).
    Required questions hidden by a condition are not enforced by Jotform, so the
    other roles can still continue. `questions` is qid -> question, as the API returns."""
    sp = SPECIALTIES[SPECIALTY]
    name, practitioner = sp["name"], sp["practitioner"]
    by_text = {q.get("text"): qid for qid, q in questions.items()}
    wanted = {
        "role": ROLE_Q_TEXT,
        "years": f"How many years have you worked as {sp['article']} {practitioner.lower()} after completing residency?",
        "board": f"Are you board certified in {name.lower()}?",
    }
    missing = [t for t in wanted.values() if t not in by_text]
    if missing:
        raise RuntimeError(f"can't set the practitioner-only condition, question(s) not found: {missing}")
    return {
        "type": "field", "link": "Any", "priority": "0",
        "terms": json.dumps([{"id": "term_0", "field": by_text[wanted["role"]], "operator": "equals",
                              "value": practitioner, "isError": False}]),
        "action": json.dumps([{"id": f"action_{i}", "visibility": "Show", "isError": False, "field": by_text[wanted[k]]}
                              for i, k in enumerate(("years", "board"))]),
    }


# ── Modes ─────────────────────────────────────────────────────────────────────

def inspect_template(template_id: str) -> None:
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
    expected = {"optionList", "maxRankedChoices", "minRankedChoices", "allowTies", "saveFormat"}
    found = expected & set(keys)
    if found:
        print(f"settings ARE flat question properties (found: {', '.join(sorted(found))})\n"
              "-> this script's widget writes will work as-is")
    else:
        print("none of optionList/maxRankedChoices/minRankedChoices/allowTies/saveFormat\n"
              "appear as flat properties -- widget_settings() cannot be written through\n"
              "update_question as written. Set the option lists by hand instead.")


def dry_run(cases: list[dict], layout: list, n_widgets_needed: int, template_id: str | None) -> None:
    n_pages = sum(1 for e in layout if not isinstance(e, tuple) and e.get("type") == "control_pagebreak") + 1
    print(f"{len(cases)} cases -> {len(layout)} questions across {n_pages} pages "
          f"({n_widgets_needed} ranking widgets needed, 2 per case: before + after)\n")

    if template_id:
        available = len(jf.widget_questions(template_id))
        status = "OK" if available >= n_widgets_needed else "NOT ENOUGH"
        print(f"Template {template_id} has {available} Top Choice Ranking widget(s) "
              f"[{status} -- need {n_widgets_needed}]\n")

    for no, case in enumerate(cases, start=1):
        s = widget_settings(case, "before")
        print(f"── Case {no} (case_index {case['case_index']})  [qid {case['question_id']}]  "
              f"{len(case['used_sources'])} source(s), {len(case['answer_options'])} options, "
              f"llm_is_correct={case['llm_is_correct']}")
        print(f"   {case['question'][:100]}...")
        print("   optionList (same order used for both before/after widgets):")
        for line in s["optionList"].split("\n"):
            print(f"     | {line}")
        inv = case.get("investigation") or {}
        print(f"   Q2: {Q2_LEAD_IN if inv else 'MISSING -- run 01c'}  (key: {inv.get('correct_choice')})")
        for k, v in (inv.get("options") or {}).items():
            print(f"     {k}. {v}")
        if stem_without_lead_in(case["question"]) is None:
            print("   NOTE: ranking lead-in not found at end of stem; Q2 page will show the full stem")
        print()
    print("No API calls were made (besides the template widget count above, if --template-form was given).")


def build(cases: list[dict], layout: list, n_widgets_needed: int, template_id: str, title: str) -> tuple[str, str]:
    widgets = jf.widget_questions(template_id)
    if len(widgets) < n_widgets_needed:
        raise SystemExit(
            f"template {template_id} has {len(widgets)} Top Choice Ranking field(s) "
            f"but this form needs {n_widgets_needed} (2 per case x {len(cases)} cases). "
            f"Add the missing ones in the Jotform builder, or pass --max-cases to test with fewer."
        )

    print(f"Cloning template {template_id}")
    form_id = jf.clone_form(template_id, title)
    print(f"  Form ID: {form_id}")

    cloned = jf.widget_questions(form_id)
    if len(cloned) < n_widgets_needed:
        raise SystemExit(
            f"clone carried {len(cloned)} Top Choice Ranking widget(s), expected "
            f"{n_widgets_needed} — form {form_id} left in place for inspection"
        )
    keep = {w["qid"] for w in cloned[:n_widgets_needed]}
    cloned = cloned[:n_widgets_needed]

    # Strip everything on the clone that isn't one of the widgets we're keeping
    # -- the template may carry its own intro/other content, none of which
    # belongs in this form. The template itself is untouched and stays reusable.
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

    to_post, orders, widget_orders, check_orders = [], [], {}, {}
    for pos, entry in enumerate(layout, start=1):
        if isinstance(entry, tuple):
            widget_orders[entry[1]] = pos
        else:
            if RANK_CHECK in entry:
                check_orders[entry[RANK_CHECK]] = pos
                entry = {k: v for k, v in entry.items() if k != RANK_CHECK}
            if "__chosen_ranking_slot_" in entry.get("text", ""):
                text = entry["text"]
                for slot, w in enumerate(cloned):
                    text = text.replace(CHOSEN_RANKING_TOKEN.format(slot), "{" + w["name"] + "}")
                if "__chosen_ranking_slot_" in text:
                    raise SystemExit(f"unfilled chosen-ranking placeholder -- form {form_id} left for inspection")
                entry = dict(entry, text=text)
            to_post.append(entry)
            orders.append(pos)

    chunk = 50
    n_chunks = (len(to_post) + chunk - 1) // chunk
    for ci, i in enumerate(range(0, len(to_post), chunk)):
        print(f"  Uploading chunk {ci + 1}/{n_chunks} (questions {i + 1}–{min(i + chunk, len(to_post))})")
        jf.add_questions(form_id, to_post[i:i + chunk], orders[i:i + chunk])
        time.sleep(1.0)

    print("  Configuring ranking widgets")
    slot_to_case = {}
    for i, case in enumerate(cases):
        slot_to_case[2 * i] = (case, "before")
        slot_to_case[2 * i + 1] = (case, "after")

    for slot_index, order in sorted(widget_orders.items()):
        w = cloned[slot_index]
        case, stage = slot_to_case[slot_index]
        props = widget_settings(case, stage)
        props["order"] = order
        jf.update_question(form_id, w["qid"], props)
        print(f"    case {case['case_index']} ({stage}) -> qid {w['qid']} at order {order}")

    questions = jf.list_questions(form_id)
    qid_at = {int(q["order"]): qid for qid, q in questions.items() if q.get("order")}
    conds = [] if NO_INTRO else [practitioner_only_condition(questions)]
    check_qids = []
    for slot_index, order in sorted(check_orders.items()):
        case, _ = slot_to_case[slot_index]
        check_qid = qid_at.get(order)
        if check_qid is None or questions[check_qid].get("text") != RANK_CHECK_TEXT:
            raise SystemExit(f"rank-check field for slot {slot_index} not found at order {order} -- form {form_id} left for inspection")
        conds.append(rank_check_condition(cloned[slot_index]["qid"], check_qid, len(case["answer_options"])))
        check_qids.append(check_qid)
    for i, c in enumerate(conds):
        c["priority"] = str(i)
        c["id"] = f"{int(time.time() * 1000)}{i:03d}"   # unique per condition, see rank_check_condition
    jf.api("PUT", f"/form/{form_id}/properties", json={"properties": {"conditions": conds,
                                                                    "injectCSS": rank_check_css(check_qids)}})
    role_note = ("no intro page" if NO_INTRO
                 else f"years/board questions shown only for {SPECIALTIES[SPECIALTY]['practitioner']}")
    print(f"  Conditions set: {role_note}; {len(check_qids)} ranking(s) must be complete before Next")

    url = f"https://eu.jotform.com/{form_id}"
    print(f"\n  URL: {url}")
    if jf.limit_left is not None:
        print(f"  API calls left today: {jf.limit_left}")
    return form_id, url


def create_group_form(group_file: Path, url_map: dict[str, str], template_id: str | None,
                       dry: bool, max_cases: int | None) -> tuple[str, str] | None:
    with open(group_file, encoding="utf-8") as f:
        cases = json.load(f)
    if max_cases is not None:
        cases = cases[:max_cases]

    group_name = group_file.stem
    layout, n_widgets_needed = plan_layout(cases, group_name, url_map)

    if dry:
        dry_run(cases, layout, n_widgets_needed, template_id)
        return None

    if not template_id:
        raise SystemExit("--template-form is required to build (or pass --dry-run)")

    # A missing URL only shows as MISSING-URL in a dry run; in a live form it
    # would be a broken embed, so refuse before cloning anything.
    missing = [
        f"{group_name}/case_{c['case_index']:02d}_source_{s['document_id']}"
        for c in cases for s in c["used_sources"]
        if f"{group_name}/case_{c['case_index']:02d}_source_{s['document_id']}" not in url_map
    ]
    if missing:
        raise SystemExit(
            f"{len(missing)} source PDF(s) have no URL in file_urls.json -- run "
            f"06_upload_files.py first. First few: {missing[:3]}"
        )

    sp = SPECIALTIES[SPECIALTY]
    title = f"{sp['tag']}LLM Ranking Study — {group_name}"
    print(f"\nCreating form: {title}")
    return build(cases, layout, n_widgets_needed, template_id, title)


def main():
    global SPECIALTY, SOURCE_NAMES, NO_INTRO, INPUT_DIR
    ap = argparse.ArgumentParser(description="Create Jotform reader-study surveys for the ranking arm.")
    ap.add_argument("--inspect-template", metavar="FORM_ID",
                    help="print the template's widget fields and exit")
    ap.add_argument("--input-dir", type=Path, default=INPUT_DIR,
                    help=f"Materials root with group_XX/ subdirs and file_urls.json (default: {INPUT_DIR})")
    ap.add_argument("--groups", nargs="+", default=None,
                    help="Only process these groups (default: all)")
    ap.add_argument("--specialty", choices=sorted(SPECIALTIES), default=SPECIALTY,
                    help=f"Drives the title, role options, and consent wording (default: {SPECIALTY!r})")
    ap.add_argument("--template-form", default=None,
                    help="Form id to clone; omit with --dry-run (a capacity check still runs if given)")
    ap.add_argument("--max-cases", type=int, default=MAX_CASES,
                    help="Cap cases per form, for a quick layout/capacity check")
    ap.add_argument("--dry-run", action="store_true",
                    help="Print the layout and widget requirements without any building API calls")
    ap.add_argument("--no-intro", action="store_true",
                    help="Leave out the intro page (role, experience, consent) -- tutorial/demo forms only")
    args = ap.parse_args()
    INPUT_DIR = args.input_dir
    SPECIALTY = args.specialty
    NO_INTRO = args.no_intro

    if args.inspect_template:
        inspect_template(args.inspect_template)
        return

    url_map = load_url_map(args.input_dir / "file_urls.json")
    names_path = args.input_dir / "source_names.json"
    if names_path.exists():
        SOURCE_NAMES = json.loads(names_path.read_text(encoding="utf-8"))
        print(f"Loaded {len(SOURCE_NAMES)} source names from {names_path}")
    if url_map:
        print(f"Loaded {len(url_map)} source URLs from {args.input_dir / 'file_urls.json'}")

    group_files = sorted(args.input_dir.glob("group_*/group_*.json"))
    if not group_files:
        raise FileNotFoundError(f"No group_*/group_*.json found in {args.input_dir}")
    if args.groups is not None:
        group_files = [gf for gf in group_files if gf.stem in args.groups]
    if not group_files:
        raise ValueError(f"None of {args.groups} matched files in {args.input_dir}")

    results: dict[str, str] = {}
    for gf in group_files:
        result = create_group_form(gf, url_map, args.template_form, args.dry_run, args.max_cases)
        if result:
            results[gf.stem] = result[0]

    if results:
        print("\n── Created forms ──")
        for name, fid in results.items():
            print(f"  {name}: https://eu.jotform.com/{fid}")


if __name__ == "__main__":
    main()
