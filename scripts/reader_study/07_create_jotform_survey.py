"""
Create Jotform reader-study surveys via the Jotform API.

Each group_XX.json becomes one form (16 cases per group).
For each case the form has two pages:
  Page A: question text + A/B/C/... radio (first impression)
  Page B: question text + LLM answer + cited source PDFs, a per-source
          "supports the answer?" question, and a final-answer radio

Run 06_upload_files.py first to produce file_urls.json.
"""

import json
import os
import time
from pathlib import Path

import requests
from dotenv import load_dotenv

load_dotenv()

# ── Config ─────────────────────────────────────────────────────────────────────
API_KEY   = os.environ["JOTFORM_API_KEY"]
API_BASE  = "https://eu-api.jotform.com"
INPUT_DIR = Path("./reader_studies/dermatology/materials/en")
URL_MAP   = INPUT_DIR / "file_urls.json"   # produced by 06_upload_files.py

# DEMO
#INPUT_DIR = Path("./study_demo_highlight")
#URL_MAP   = INPUT_DIR / "file_urls.json" 


# Set to a list of group names to create only those forms, or None for all.
# e.g. ["group_01"] to test a single form before running everything.
GROUPS_TO_CREATE: list[str] | None = ["group_15", "group_16", "group_17", "group_18", "group_19", "group_20"]

# When True, creates a form with only the first case (for layout testing).
TEST_MODE: bool = False

# How to display source documents: "pdf" (iframe) | "image" (img tag)
SOURCE_DISPLAY: str = "pdf"

# Public URL of the DKFZ logo to display on the intro page.
DKFZ_LOGO_URL: str = "https://i.ibb.co/gZj2dQVG/DKFZ-Logo-horiz-en-Black-Blue-RGB-Avance.png"

ROLE_Q_TEXT: str = "What best describes your current role?"
# ──────────────────────────────────────────────────────────────────────────────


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


def create_form(title: str) -> str:
    content = api("POST", "/form", data={"properties[title]": title})
    return str(content["id"])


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
    <p style="font-size:15px;color:#111;line-height:1.65;margin:0;">{q}</p>
  </div>
</div>"""})
    questions.append(radio_question("Select your answer.", {k: f"{k}. {v}" for k, v in opts.items()}))
    questions.append(page_break(next_button="View LLM answer"))

    # ── Page B: source review ──────────────────────────────────────────────────
    questions.append(section_header(f"Case {case_idx}"))
    questions.append({"type": "control_text", "text": f"""<div style="max-width:660px;padding:1.5rem;font-family:Arial,sans-serif;user-select:none;-webkit-user-select:none;">
  <div style="margin-bottom:1.25rem;">
    <div style="font-size:11px;font-weight:600;color:#9ca3af;text-transform:uppercase;letter-spacing:0.06em;margin-bottom:0.4rem;">Question</div>
    <p style="font-size:15px;color:#111;line-height:1.65;margin:0;">{q}</p>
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
            raise KeyError(f"No URL found for {key!r} — did 06_upload_files.py finish?")

        src_embed = (
            f'<iframe src="{src_url}#navpanes=0&scrollbar=0&view=FitH" style="width:100%;height:80vh;min-height:500px;border:none;display:block;"></iframe>'
            if SOURCE_DISPLAY == "pdf"
            else f'<img src="{src_url}" alt="Source {doc_id}" style="width:100%;max-width:700px;height:auto;display:block;margin:0;padding:0;">'
        )
        questions.append({"type": "control_text", "text":
            f'<div style="margin:0.5rem 0 0;padding:0;">'
            f'<div style="font-size:16px;font-weight:700;color:#1f2937;text-transform:uppercase;letter-spacing:0.08em;text-align:center;margin:0 0 8px;">Cited Source {i + 1}</div>'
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


def intro_page_questions() -> list[dict]:
    questions = [hidden_field("PID")]
    if DKFZ_LOGO_URL:
        questions.append({
            "type": "control_text",
            "text": f'<img src="{DKFZ_LOGO_URL}" alt="DKFZ" style="height:60px;width:auto;display:block;margin-bottom:1rem;">',
        })
    questions += [
        section_header("Dermatology LLM Study"),
        {
            "type": "control_radio",
            "text": ROLE_Q_TEXT,
            "options": "Medical student|Resident (non-dermatology)|Dermatology resident|General Practitioner|Dermatologist",
            "required": "Yes",
            "allowOther": "Yes",
            "otherText": "Other",
            "columns": "1",
            "labelAlign": "Top",
        },
        {
            "type": "control_dropdown",
            "text": "How many years have you worked as a dermatologist after completing residency?",
            "options": "< 1 year|1-3 years|4-9 years|10+ years",
            "required": "Yes",
        },
        {
            "type": "control_dropdown",
            "text": "How many years have you worked as a General Practitioner after completing residency?",
            "options": "< 1 year|1-3 years|4-9 years|10+ years",
            "required": "Yes",
        },
        {
            "type": "control_radio",
            "text": "Are you board certified in dermatology?",
            "options": "Yes|No",
            "required": "Yes",
        },
        {
            "type": "control_text",
            "text": """<div style="max-width:660px;font-family:Arial,sans-serif;font-size:14px;color:#374151;line-height:1.7;">
  <p style="font-size:16px;font-weight:600;color:#111;margin:0 0 1rem;">Participant Information and Consent</p>
  <p style="margin:0 0 0.85rem;">You are invited to participate in a research study conducted by the German Cancer Research Center (DKFZ) evaluating an LLM system for dermatology question answering.</p>
  <p style="margin:0 0 0.85rem;">Participation involves answering 16 dermatology multiple-choice questions and reviewing LLM-generated answers and cited texts from clinical literature. Participation is voluntary, and you may withdraw at any time.</p>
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
    form_title = f"DermaLLM Study — {group_name}"
    print(f"\nCreating form: {form_title}")

    form_id = create_form(form_title)
    print(f"  Form ID: {form_id}")

    all_questions: list[dict] = intro_page_questions()
    for i, case in enumerate(cases):
        is_last = i == len(cases) - 1
        all_questions.extend(build_case_questions(case, group_name, url_map, last_case=is_last))
        print(f"  Built questions for case {case['case_index']} ({i + 1}/{len(cases)})")

    all_questions.extend(final_page_questions())
    print(f"  Total questions: {len(all_questions)}")

    # Chunk into 50-question batches (Jotform API limit)
    chunk_size = 50
    n_chunks = (len(all_questions) + chunk_size - 1) // chunk_size
    for ci, i in enumerate(range(0, len(all_questions), chunk_size)):
        print(f"  Uploading chunk {ci + 1}/{n_chunks} (questions {i + 1}–{min(i + chunk_size, len(all_questions))})")
        add_questions(form_id, all_questions[i : i + chunk_size], order_offset=i)
        time.sleep(1.0)

    form_url = f"https://eu.jotform.com/{form_id}"
    print(f"  URL: {form_url}")
    return form_id


def main():
    global INPUT_DIR, URL_MAP, GROUPS_TO_CREATE
    import argparse
    ap = argparse.ArgumentParser(description="Create Jotform reader-study surveys.")
    ap.add_argument("--input-dir", type=Path, default=None,
                    help=f"Materials root with group_XX/ subdirs and file_urls.json (default: {INPUT_DIR})")
    ap.add_argument("--groups", nargs="+", default=None,
                    help=f"Only create these forms (default: {GROUPS_TO_CREATE or 'all'}; with --input-dir: all)")
    args = ap.parse_args()
    if args.input_dir is not None:
        INPUT_DIR, GROUPS_TO_CREATE = args.input_dir, None
        URL_MAP = INPUT_DIR / "file_urls.json"
    if args.groups:
        GROUPS_TO_CREATE = args.groups

    url_map = load_url_map()
    print(f"Loaded {len(url_map)} source URLs from {URL_MAP}")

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

    print("\n── Created forms ──")
    for name, fid in results.items():
        print(f"  {name}: https://eu.jotform.com/{fid}")


if __name__ == "__main__":
    main()
