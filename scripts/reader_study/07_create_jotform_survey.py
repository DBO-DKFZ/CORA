"""
Create Jotform reader-study surveys via the Jotform API.

Each group_XX.json becomes one form (16 cases per group).
For each case the form has two pages:
  Page A: question text + A/B/C/... radio (first impression)
  Page B: question text + LLM answer + cited source PDFs, a per-source
          "supports the answer?" question, and a final-answer radio

Run 06_upload_files.py first to produce file_urls.json.
"""

import html
import json
import os
import sys
import time
from pathlib import Path

import requests
from dotenv import load_dotenv

# item_generation lives at the repo root, which is not on sys.path when this is
# run as `python scripts/reader_study/07_....py`.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from item_generation.common.review.jotform_api import pdf_iframe  # noqa: E402

load_dotenv()

# ── Config ─────────────────────────────────────────────────────────────────────
API_KEY   = os.environ["JOTFORM_API_KEY"]
API_BASE  = "https://eu-api.jotform.com"
INPUT_DIR = Path("./reader_studies/dermatology/materials/en")
URL_MAP   = INPUT_DIR / "file_urls.json"   # produced by 06_upload_files.py

# DEMO
#INPUT_DIR = Path("./study_demo_highlight")
#URL_MAP   = INPUT_DIR / "file_urls.json"

# Every specialty-specific string in the survey (title, role options, board
# certification, consent text) is generated from one of these entries, keyed
# by --specialty. Experience brackets and the general page layout are the same
# across specialties, so they are NOT in here -- only add a specialty if its
# wording genuinely differs.
#   name:         full word, used in sentences ("Dermatology LLM Study")
#   practitioner: the specialist noun ("Dermatologist")
#   tag:          short form used in the Jotform title ("DermaLLM Study — group_01")
#   gp:           offer "General Practitioner" as a role and ask GP years
#                 (derma's panel had GPs; gastro's is specialists only)
#   article:      "a" or "an" before the practitioner noun ("worked as an ophthalmologist")
SPECIALTIES: dict[str, dict] = {
    "dermatology": {
        "name": "Dermatology", "practitioner": "Dermatologist", "tag": "Derma", "gp": True, "article": "a",
    },
    "gastroenterology": {
        "name": "Gastroenterology", "practitioner": "Gastroenterologist", "tag": "Gastro", "gp": False, "article": "a",
    },
    "urology": {
        "name": "Urology", "practitioner": "Urologist", "tag": "Uro", "gp": False, "article": "a",
    },
    "ophthalmology": {
        "name": "Ophthalmology", "practitioner": "Ophthalmologist", "tag": "Ophtho", "gp": False, "article": "an",
    },
}
SPECIALTY: str = "dermatology"   # overridden by --specialty


# Set to a list of group names to create only those forms, or None for all.
# e.g. ["group_01"] to test a single form before running everything.
GROUPS_TO_CREATE: list[str] | None = ["group_15", "group_16", "group_17", "group_18", "group_19", "group_20"]

# When True, creates a form with only the first case (for layout testing).
TEST_MODE: bool = False

# --dry-run: build and summarise every form without calling the Jotform API.
DRY_RUN: bool = False

# --no-intro: leave out the intro page (role/experience questions, consent) so the
# form opens on case 1. For tutorial/demo forms only, never for study forms.
NO_INTRO: bool = False

# --theme-form: copy this form's theme onto every new form. A form created through
# the API gets Jotform's default theme; the ranking arm's forms are clones of a
# hand-built template and carry its theme, so pass that template to match them.
THEME_FORM: str | None = None
THEME_PROPS = ("themeID", "themeRevisionID", "defaultTheme", "styleJSON", "font", "fontsize",
               "fontcolor", "background", "formWidth", "labelWidth", "lineSpacing", "alignment")

# How to display source documents: "pdf" (iframe) | "image" (img tag)
SOURCE_DISPLAY: str = "pdf"

# Public URL of the DKFZ logo to display on the intro page.
DKFZ_LOGO_URL: str = "https://i.ibb.co/gZj2dQVG/DKFZ-Logo-horiz-en-Black-Blue-RGB-Avance.png"

ROLE_Q_TEXT: str = "What best describes your current role?"
# ──────────────────────────────────────────────────────────────────────────────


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


def load_url_map() -> dict[str, str]:
    if not URL_MAP.exists():
        raise FileNotFoundError(f"{URL_MAP} not found — run 06_upload_files.py first")
    with open(URL_MAP, encoding="utf-8") as f:
        return json.load(f)


def api(method: str, path: str, max_retries: int = 6, **kwargs) -> dict:
    url = f"{API_BASE}{path}"
    params = kwargs.pop("params", {})
    params["apiKey"] = API_KEY
    for attempt in range(max_retries):
        resp = requests.request(method, url, params=params, **kwargs)
        if resp.status_code == 429:
            wait = 2 ** attempt * 5   # 5, 10, 20, 40, 80, 160 s
            print(f"\n  Rate limited — waiting {wait}s (attempt {attempt + 1}/{max_retries})")
            time.sleep(wait)
            continue
        if not resp.ok:
            raise RuntimeError(f"HTTP {resp.status_code} for {resp.url}\n{resp.text[:1000]}")
        data = resp.json()
        if data.get("responseCode") not in (200, 201):
            raise RuntimeError(f"Jotform error {data.get('responseCode')}: {data.get('message')}")
        return data["content"]
    raise RuntimeError(f"Still rate limited after {max_retries} retries")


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


def create_form(title: str) -> str:
    content = api("POST", "/form", data={"properties[title]": title})
    return str(content["id"])


def copy_theme(src_id: str, dst_id: str) -> None:
    src = api("GET", f"/form/{src_id}/properties")
    props = {k: src[k] for k in THEME_PROPS if src.get(k) not in (None, "")}
    api("PUT", f"/form/{dst_id}/properties", json={"properties": props})


def _extract_qid(content) -> str:
    """Pull the assigned qid out of an add-question API response."""
    if isinstance(content, dict):
        if "qid" in content:
            return str(content["qid"])
        for k, v in content.items():
            if isinstance(v, dict) and "qid" in v:
                return str(v["qid"])
            if str(k).isdigit():
                return str(k)
    raise RuntimeError(f"Could not find qid in response: {content!r}")


def add_question(form_id: str, q: dict, order: int) -> str:
    flat = {f"question[{k}]": str(v) for k, v in q.items()}
    flat["question[order]"] = str(order)
    content = api("POST", f"/form/{form_id}/questions", data=flat)
    return _extract_qid(content)


def add_questions(form_id: str, questions: list[dict], order_offset: int = 0) -> list[str]:
    qids: list[str] = []
    for i, q in enumerate(questions):
        try:
            qids.append(add_question(form_id, q, order=order_offset + i + 1))
        except Exception as e:
            print(f"\n  ERROR on question {order_offset + i + 1} (type={q.get('type')}): {e}")
            raise
    return qids


def page_break(next_button: str = "Next") -> dict:
    return {
        "type": "control_pagebreak",
        "nextButtonText": next_button,
    }


def section_header(text: str) -> dict:
    return {
        "type": "control_head",
        "text": text,
        "subHeader": "",
    }


def radio_question(label: str, options: dict[str, str], required: bool = True) -> dict:
    opt_str = "|".join(options.values())
    return {
        "type": "control_radio",
        "text": label,
        "options": opt_str,
        "required": "Yes" if required else "No",
        "columns": "1",
        "labelAlign": "Top",
    }


def question_html(question: str) -> str:
    """The case text as HTML. A <p> collapses line breaks, which ran lab lists and
    urinalysis results into one line, so each one becomes a <br>. A table written into
    the case as one-line HTML (<table>...</table>) is left as it is."""
    return question.strip().replace("\n", "<br>")


def build_case_questions(
    case: dict,
    group_name: str,
    url_map: dict[str, str],
    last_case: bool = False,
) -> list[dict]:
    q        = case["question"]
    opts     = case["answer_options"]
    llm_ans  = case["llm_chosen_answer"]
    llm_text = opts.get(llm_ans, "")
    case_idx = case["case_index"]
    sources  = case["used_sources"]

    questions: list[dict] = []

    # ── Page A: first impression ───────────────────────────────────────────────
    questions.append(section_header(f"Case {case_idx}"))
    questions.append({"type": "control_text", "text": f"""<div style="max-width:660px;padding:1.5rem;font-family:Arial,sans-serif;user-select:none;-webkit-user-select:none;">
  <div style="margin-bottom:1.25rem;">
    <div style="font-size:11px;font-weight:600;color:#9ca3af;text-transform:uppercase;letter-spacing:0.06em;margin-bottom:0.4rem;">Question</div>
    <div style="font-size:15px;color:#111;line-height:1.65;margin:0;">{question_html(q)}</div>
  </div>
</div>"""})
    questions.append(radio_question("Select your answer.", {k: f"{k}. {v}" for k, v in opts.items()}))
    questions.append(page_break(next_button="View LLM answer"))

    # ── Page B: source review ──────────────────────────────────────────────────
    questions.append(section_header(f"Case {case_idx}"))
    questions.append({"type": "control_text", "text": f"""<div style="max-width:660px;padding:1.5rem;font-family:Arial,sans-serif;user-select:none;-webkit-user-select:none;">
  <div style="margin-bottom:1.25rem;">
    <div style="font-size:11px;font-weight:600;color:#9ca3af;text-transform:uppercase;letter-spacing:0.06em;margin-bottom:0.4rem;">Question</div>
    <div style="font-size:15px;color:#111;line-height:1.65;margin:0;">{question_html(q)}</div>
  </div>
  <hr style="border:none;border-top:1px solid #e5e7eb;margin:1.25rem 0;">
  <div style="background:#f3f7fc;border:1px solid #dbeafe;border-radius:10px;padding:1rem 1.25rem;margin-bottom:1.25rem;">
    <div style="font-size:11px;font-weight:600;color:#93afd4;text-transform:uppercase;letter-spacing:0.06em;margin-bottom:0.35rem;">LLM answer</div>
    <div style="font-size:17px;font-weight:600;color:#185FA5;line-height:1.4;">{llm_ans}. {llm_text}</div>
  </div>
    <div style="border-left:3px solid #185FA5;padding:0.75rem 1rem;">
    <p style="font-size:14px;line-height:1.7;font-style:italic;font-weight:600;margin:0;">The LLM cited the following texts from clinical literature when generating its answer.</p>
  </div>
</div>"""})

    for i, src in enumerate(sources):
        doc_id   = src["document_id"]
        key      = f"{group_name}/case_{case_idx:02d}_source_{doc_id}"
        src_url  = url_map.get(key)
        if src_url is None:
            if not DRY_RUN:
                raise KeyError(f"No URL found for {key!r} — did 06_upload_files.py finish?")
            src_url = "MISSING-URL"

        src_embed = (
            pdf_iframe(src_url, INPUT_DIR / f"{key}.pdf")
            if SOURCE_DISPLAY == "pdf"
            else f'<img src="{src_url}" alt="Source {doc_id}" style="width:100%;max-width:700px;height:auto;display:block;margin:0;padding:0;">'
        )
        questions.append({"type": "control_text", "text":
            f'<div style="margin:0.5rem 0 0;padding:0;">'
            f'{source_heading_html(i, key)}'
            f'{src_embed}'
            f'<div style="background:#fff7ed;border:1px solid #fdba74;border-left:5px solid #f97316;border-radius:6px;padding:1rem 1.25rem;margin:1.5rem 0 0;display:flex;align-items:flex-start;gap:0.6rem;"><span style="font-size:20px;line-height:1.5;flex-shrink:0;">💡</span><p style="font-size:12px;color:#374151;line-height:1.7;margin:0;">Rate how well the above cited text supports the LLM\'s answer, <span style="font-weight:700;color:#111;background:#fef08a;padding:1px 5px;border-radius:3px;">regardless of whether you believe that answer is correct.</span> An LLM answer may be incorrect yet still be supported by the cited texts, or correct yet not supported by the cited texts.</p></div>'
            f'<p style="font-size:14px;font-weight:700;line-height:1.5;margin:1.5rem 0 0;"><span style="color:#b45309;">Reminder — LLM\'s answer was </span><span style="color:#185FA5;">{llm_ans}. {llm_text}</span></p>'
            f'</div>'
        })
        questions.append(radio_question(
            label="<strong>Does the above cited text contain information that supports the LLM's answer?</strong>",
            options={"Supports": "Supports", "Does not support": "Does not support"},
        ))
        if i < len(sources) - 1:
            questions.append({"type": "control_text", "text": '<hr style="border:none;border-top:2px solid #e5e7eb;margin:1.5rem 0;">'})
        else:
            questions.append({"type": "control_text", "text": '<hr style="border:none;border-top:4px solid #e5e7eb;margin:1.5rem 0;">'})
            questions.append(radio_question(
                label="<strong>Having seen the LLM's answer and cited texts, select your final answer.</strong>",
                options={k: f"{k}. {v}" for k, v in opts.items()},
            ))

    if not last_case:
        questions.append(page_break(next_button="Next case"))
    else:
        questions.append(page_break(next_button="Finish"))

    return questions


def hidden_field(name: str) -> dict:
    return {
        "type": "control_hidden",
        "text": name,
        "name": name,
    }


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


def intro_page_questions() -> list[dict]:
    sp = SPECIALTIES[SPECIALTY]
    name, practitioner = sp["name"], sp["practitioner"]
    gp_role = "|General Practitioner" if sp["gp"] else ""

    questions = [hidden_field("PID")]
    if DKFZ_LOGO_URL:
        questions.append({
            "type": "control_text",
            "text": f'<img src="{DKFZ_LOGO_URL}" alt="DKFZ" style="height:60px;width:auto;display:block;margin-bottom:1rem;">',
        })
    questions += [
        section_header(f"{name} LLM Study"),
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
        {
            "type": "control_text",
            "text": f"""<div style="max-width:660px;font-family:Arial,sans-serif;font-size:14px;color:#374151;line-height:1.7;">
  <p style="font-size:16px;font-weight:600;color:#111;margin:0 0 1rem;">Participant Information and Consent</p>
  <p style="margin:0 0 0.85rem;">You are invited to participate in a research study conducted by the German Cancer Research Center (DKFZ) evaluating an LLM system for {name.lower()} question answering.</p>
  <p style="margin:0 0 0.85rem;">Participation involves answering 16 {name.lower()} multiple-choice questions and reviewing LLM-generated answers and cited texts from clinical literature. Participation is voluntary, and you may withdraw at any time.</p>
  <p style="margin:0 0 0.85rem;">Your responses will be stored and analyzed in pseudonymized form. Only the research team will have access to the data. Results will be reported only in aggregated form and no participant will be identifiable.</p>
  <p style="margin:0;">By proceeding, you confirm that you have read this information and voluntarily agree to participate in the study.</p>
</div>""",
        },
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
        page_break(next_button="Start"),
    ]
    return questions



def final_page_questions() -> list[dict]:
    return [
        section_header("Thank you"),
        {"type": "control_text", "text": '<p style="font-family:Arial,sans-serif;font-size:15px;color:#374151;">You have completed all cases. Click <strong>Submit</strong> to send your responses.</p>'},
        {
            "type": "control_textarea",
            "text": "Did you experience any technical difficulties? (e.g. broken or missing images, slow loading, display issues)",
            "required": "No",
            "hint": "Leave blank if everything worked fine.",
        },
        {"type": "control_button", "text": "Submit", "buttonAlign": "auto"},
    ]


def create_group_form(group_file: Path, url_map: dict[str, str]) -> str:
    with open(group_file, encoding="utf-8") as f:
        cases = json.load(f)

    if TEST_MODE:
        cases = cases[:1]

    group_name = group_file.stem
    tag = SPECIALTIES[SPECIALTY]["tag"]
    form_title = f"{tag}LLM Study — {group_name}"
    print(f"\n{'Would create' if DRY_RUN else 'Creating'} form: {form_title}")

    # Build everything before touching the account, so a missing source URL
    # fails before an empty form is left behind.
    all_questions: list[dict] = [] if NO_INTRO else intro_page_questions()
    for i, case in enumerate(cases):
        is_last = i == len(cases) - 1
        all_questions.extend(build_case_questions(case, group_name, url_map, last_case=is_last))
    all_questions.extend(final_page_questions())
    n_pages = sum(1 for q in all_questions if q.get("type") == "control_pagebreak") + 1
    n_missing = sum(q.get("text", "").count("MISSING-URL") for q in all_questions)
    print(f"  {len(cases)} cases -> {len(all_questions)} questions across {n_pages} pages"
          + (f"  ({n_missing} source(s) without a URL yet)" if n_missing else ""))
    if DRY_RUN:
        return ""

    form_id = create_form(form_title)
    print(f"  Form ID: {form_id}")
    if THEME_FORM:
        copy_theme(THEME_FORM, form_id)
        print(f"  Theme copied from form {THEME_FORM}")

    # Chunk into 50-question batches (Jotform API limit)
    chunk_size = 50
    n_chunks = (len(all_questions) + chunk_size - 1) // chunk_size
    for ci, i in enumerate(range(0, len(all_questions), chunk_size)):
        print(f"  Uploading chunk {ci + 1}/{n_chunks} (questions {i + 1}–{min(i + chunk_size, len(all_questions))})")
        add_questions(form_id, all_questions[i : i + chunk_size], order_offset=i)
        time.sleep(1.0)

    if not NO_INTRO:
        cond = practitioner_only_condition(api("GET", f"/form/{form_id}/questions"))
        api("PUT", f"/form/{form_id}/properties", json={"properties": {"conditions": [cond]}})
        print(f"  Condition set: years/board questions shown only for {SPECIALTIES[SPECIALTY]['practitioner']}")

    form_url = f"https://eu.jotform.com/{form_id}"
    print(f"  URL: {form_url}")
    return form_id


def main():
    global INPUT_DIR, URL_MAP, GROUPS_TO_CREATE, SPECIALTY, DRY_RUN, SOURCE_NAMES, NO_INTRO, THEME_FORM
    import argparse
    ap = argparse.ArgumentParser(description="Create Jotform reader-study surveys.")
    ap.add_argument("--input-dir", type=Path, default=None,
                    help=f"Materials root with group_XX/ subdirs and file_urls.json (default: {INPUT_DIR})")
    ap.add_argument("--groups", nargs="+", default=None,
                    help=f"Only create these forms (default: {GROUPS_TO_CREATE or 'all'}; with --input-dir: all)")
    ap.add_argument("--specialty", choices=sorted(SPECIALTIES), default=None,
                    help=f"Drives the title, role options, and consent wording (default: {SPECIALTY!r}). "
                         f"Options: {', '.join(sorted(SPECIALTIES))}")
    ap.add_argument("--dry-run", action="store_true",
                    help="Build the questions and print a summary without calling the Jotform API")
    ap.add_argument("--no-intro", action="store_true",
                    help="Leave out the intro page (role, experience, consent) -- tutorial/demo forms only")
    ap.add_argument("--theme-form", default=None,
                    help="Copy this form's theme onto every new form (e.g. the ranking arm's template)")
    args = ap.parse_args()
    DRY_RUN = args.dry_run
    NO_INTRO = args.no_intro
    THEME_FORM = args.theme_form
    if args.input_dir is not None:
        INPUT_DIR, GROUPS_TO_CREATE = args.input_dir, None
        URL_MAP = INPUT_DIR / "file_urls.json"
    if args.groups:
        GROUPS_TO_CREATE = args.groups
    if args.specialty:
        SPECIALTY = args.specialty

    url_map = load_url_map() if (URL_MAP.exists() or not DRY_RUN) else {}
    print(f"Loaded {len(url_map)} source URLs from {URL_MAP}")
    names_path = INPUT_DIR / "source_names.json"
    if names_path.exists():
        SOURCE_NAMES = json.loads(names_path.read_text(encoding="utf-8"))
        print(f"Loaded {len(SOURCE_NAMES)} source names from {names_path}")

    group_files = sorted(INPUT_DIR.glob("group_*/group_*.json"))
    if not group_files:
        raise FileNotFoundError(f"No group_*/group_*.json found in {INPUT_DIR}")
    if GROUPS_TO_CREATE is not None:
        group_files = [gf for gf in group_files if gf.stem in GROUPS_TO_CREATE]
    if not group_files:
        raise ValueError(f"None of {GROUPS_TO_CREATE} matched files in {INPUT_DIR}")

    results: dict[str, str] = {}
    for gf in group_files:
        results[gf.stem] = create_group_form(gf, url_map)

    if DRY_RUN:
        print("\nDry run -- no forms created.")
        return
    print("\n── Created forms ──")
    for name, fid in results.items():
        print(f"  {name}: https://eu.jotform.com/{fid}")


if __name__ == "__main__":
    main()
