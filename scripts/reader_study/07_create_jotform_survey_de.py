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
API_KEY = os.environ["JOTFORM_API_KEY"]
API_BASE = "https://eu-api.jotform.com"

INPUT_DIR = Path("./reader_studies/dermatology/materials/de")
URL_MAP = INPUT_DIR / "file_urls.json"  # produced by 06_upload_files.py

# Set to a list of group names to create only those forms, or None for all.
# e.g. ["group_01"] to test a single form before running everything.
GROUPS_TO_CREATE: list[str] | None = [
    "group_18",
]

# When True, creates a form with only the first case for layout testing.
TEST_MODE: bool = False

# How to display source documents: "pdf" iframe | "image" img tag
SOURCE_DISPLAY: str = "pdf"

# Public URL of the DKFZ logo to display on the intro page.
DKFZ_LOGO_URL: str = (
    "https://i.ibb.co/gZj2dQVG/DKFZ-Logo-horiz-en-Black-Blue-RGB-Avance.png"
)

# Language of displayed/static form UI text: "en" or "de"
LANGUAGE: str = "de"

# ── Translations ────────────────────────────────────────────────────────────────

TEXTS = {
    "en": {
        "next": "Next",
        "view_llm_answer": "View LLM answer",
        "next_case": "Next case",
        "finish": "Finish",
        "start": "Start",
        "submit": "Submit",

        "question": "Question",
        "llm_answer": "LLM answer",
        "select_your_answer": "Select your answer.",
        "case": "Case",
        "cited_source": "Cited Source",

        "role_question": "What best describes your current role?",
        "role_options": [
            "Medical student",
            "Resident (non-dermatology)",
            "Dermatology resident",
            "General Practitioner",
            "Dermatologist",
        ],
        "other": "Other",

        "derm_years": (
            "How many years have you worked as a dermatologist after completing "
            "residency?"
        ),
        "gp_years": (
            "How many years have you worked as a General Practitioner after "
            "completing residency?"
        ),
        "years_options": [
            "< 1 year",
            "1-3 years",
            "4-9 years",
            "10+ years",
        ],

        "board_certified": "Are you board certified in dermatology?",
        "yes": "Yes",
        "no": "No",

        "study_title": "Dermatology LLM Study",
        "consent_title": "Participant Information and Consent",
        "consent_p1": (
            "You are invited to participate in a research study conducted by the "
            "German Cancer Research Center (DKFZ) evaluating an LLM system for "
            "dermatology question answering."
        ),
        "consent_p2": (
            "Participation involves answering 16 dermatology multiple-choice "
            "questions and reviewing LLM-generated answers and cited texts from "
            "clinical literature. Participation is voluntary, and you may withdraw "
            "at any time."
        ),
        "consent_p3": (
            "Your responses will be stored and analyzed in pseudonymized form. "
            "Only the research team will have access to the data. Results will be "
            "reported only in aggregated form and no participant will be identifiable."
        ),
        "consent_p4": (
            "By proceeding, you confirm that you have read this information and "
            "voluntarily agree to participate in the study."
        ),

        "informed_consent": "Informed consent",
        "informed_consent_option": (
            "I have read the study information and agree to participate"
        ),
        "ai_tools": "Use of AI Tools",
        "ai_tools_option": (
            "I agree not to use ChatGPT or other AI tools to answer the questions"
        ),

        "llm_cited_texts": (
            "The LLM cited the following texts from clinical literature when "
            "generating its answer."
        ),
        "support_instruction": (
            "Rate how well the above cited text supports the LLM's answer, "
            "regardless of whether you believe that answer is correct. An LLM "
            "answer may be incorrect yet still be supported by the cited texts, "
            "or correct yet not supported by the cited texts."
        ),
        "reminder_llm_answer": "Reminder — LLM's answer was",
        "support_question": (
            "<strong>Does the above cited text contain information that supports "
            "the LLM's answer?</strong>"
        ),
        "supports": "Supports",
        "does_not_support": "Does not support",
        "final_answer_question": (
            "<strong>Having seen the LLM's answer and cited texts, select your "
            "final answer.</strong>"
        ),

        "thank_you": "Thank you",
        "completed": (
            "You have completed all cases. Click <strong>Submit</strong> to send "
            "your responses."
        ),
        "technical_difficulties": (
            "Did you experience any technical difficulties? "
            "(e.g. broken or missing images, slow loading, display issues)"
        ),
        "technical_hint": "Leave blank if everything worked fine.",
    },

    "de": {
        "next": "Weiter",
        "view_llm_answer": "LLM-Antwort anzeigen",
        "next_case": "Nächster Fall",
        "finish": "Fertigstellen",
        "start": "Starten",
        "submit": "Absenden",

        "question": "Frage",
        "llm_answer": "LLM-Antwort",
        "select_your_answer": "Wählen Sie Ihre Antwort aus.",
        "case": "Fall",
        "cited_source": "Zitierte Quelle",

        "role_question": "Was beschreibt Ihre aktuelle Rolle am besten?",
        "role_options": [
            "Medizinstudent/in",
            "Assistenzarzt/-ärztin (nicht Dermatologie)",
            "Assistenzarzt/-ärztin Dermatologie",
            "Hausarzt/Hausärztin",
            "Dermatologe/Dermatologin",
        ],
        "other": "Sonstiges",

        "derm_years": (
            "Wie viele Jahre haben Sie nach Abschluss der Facharztausbildung "
            "als Dermatologe/Dermatologin gearbeitet?"
        ),
        "gp_years": (
            "Wie viele Jahre Berufserfahrung haben Sie in der hausärztlichen Versorgung?"
        ),
        "years_options": [
            "< 1 Jahr",
            "1-3 Jahre",
            "4-9 Jahre",
            "10+ Jahre",
        ],

        "board_certified": "Sind Sie Facharzt/Fachärztin für Dermatologie?",
        "yes": "Ja",
        "no": "Nein",

        "study_title": "Dermatologie-LLM-Studie",
        "consent_title": "Teilnehmerinformation und Einwilligung",
        "consent_p1": (
            "Sie sind eingeladen, an einer Forschungsstudie des Deutschen "
            "Krebsforschungszentrums (DKFZ) teilzunehmen, in der ein LLM-System "
            "zur Beantwortung dermatologischer Fragen evaluiert wird."
        ),
        "consent_p2": (
            "Die Teilnahme umfasst die Beantwortung von 16 dermatologischen "
            "Multiple-Choice-Fragen sowie die Bewertung von LLM-generierten "
            "Antworten und zitierten Texten aus der klinischen Literatur. "
            "Die Teilnahme ist freiwillig und Sie können sie jederzeit abbrechen."
        ),
        "consent_p3": (
            "Ihre Antworten werden pseudonymisiert gespeichert und analysiert. "
            "Nur das Forschungsteam hat Zugriff auf die Daten. Ergebnisse werden "
            "ausschließlich aggregiert berichtet, sodass keine Teilnehmerinnen "
            "oder Teilnehmer identifizierbar sind."
        ),
        "consent_p4": (
            "Durch Fortfahren bestätigen Sie, dass Sie diese Informationen gelesen "
            "haben und freiwillig an der Studie teilnehmen."
        ),

        "informed_consent": "Einwilligungserklärung",
        "informed_consent_option": (
            "Ich habe die Studieninformation gelesen und stimme der Teilnahme zu"
        ),
        "ai_tools": "Nutzung von KI-Tools",
        "ai_tools_option": (
            "Ich stimme zu, ChatGPT oder andere KI-Tools nicht zur Beantwortung "
            "der Fragen zu verwenden"
        ),

        "llm_cited_texts": (
            "Das LLM hat bei der Generierung seiner Antwort die folgenden Texte "
            "aus der klinischen Literatur zitiert."
        ),
        "support_instruction": (
            "Bewerten Sie, wie gut der oben zitierte Text die Antwort des LLM "
            "unterstützt, unabhängig davon, ob Sie die Antwort für korrekt halten. "
            "Eine LLM-Antwort kann falsch sein und dennoch durch die zitierten "
            "Texte gestützt werden, oder korrekt sein und dennoch nicht durch die "
            "zitierten Texte gestützt werden."
        ),
        "reminder_llm_answer": "Zur Erinnerung — die LLM-Antwort lautete",
        "support_question": (
            "<strong>Enthält der oben zitierte Text Informationen, die die "
            "Antwort des LLM unterstützen?</strong>"
        ),
        "supports": "Unterstützt",
        "does_not_support": "Unterstützt nicht",
        "final_answer_question": (
            "<strong>Nachdem Sie die LLM-Antwort und die zitierten Texte gesehen "
            "haben, wählen Sie Ihre endgültige Antwort aus.</strong>"
        ),

        "thank_you": "Vielen Dank",
        "completed": (
            "Sie haben alle Fälle abgeschlossen. Klicken Sie auf "
            "<strong>Absenden</strong>, um Ihre Antworten zu übermitteln."
        ),
        "technical_difficulties": (
            "Gab es technische Schwierigkeiten? "
            "(z. B. defekte oder fehlende Bilder, langsames Laden, Darstellungsprobleme)"
        ),
        "technical_hint": "Leer lassen, wenn alles funktioniert hat.",
    },
}


def t(key: str) -> str:
    """Return translated UI text for the configured language."""
    if LANGUAGE not in TEXTS:
        raise ValueError(f"Unsupported LANGUAGE={LANGUAGE!r}. Use 'en' or 'de'.")
    return TEXTS[LANGUAGE][key]


def join_options(values: list[str]) -> str:
    """Convert a list of Jotform options to the pipe-separated format."""
    return "|".join(values)


# ── API helpers ────────────────────────────────────────────────────────────────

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
            wait = 2 ** attempt * 5  # 5, 10, 20, 40, 80, 160 s
            print(
                f"\n  Rate limited — waiting {wait}s "
                f"(attempt {attempt + 1}/{max_retries})"
            )
            time.sleep(wait)
            continue

        if not resp.ok:
            raise RuntimeError(
                f"HTTP {resp.status_code} for {resp.url}\n{resp.text[:1000]}"
            )

        data = resp.json()
        if data.get("responseCode") not in (200, 201):
            raise RuntimeError(
                f"Jotform error {data.get('responseCode')}: {data.get('message')}"
            )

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


def add_questions(
    form_id: str,
    questions: list[dict],
    order_offset: int = 0,
) -> list[str]:
    qids: list[str] = []

    for i, q in enumerate(questions):
        try:
            qids.append(add_question(form_id, q, order=order_offset + i + 1))
        except Exception as e:
            print(
                f"\n  ERROR on question {order_offset + i + 1} "
                f"(type={q.get('type')}): {e}"
            )
            raise

    return qids


# ── Jotform question builders ──────────────────────────────────────────────────

def page_break(next_button: str | None = None) -> dict:
    return {
        "type": "control_pagebreak",
        "nextButtonText": next_button or t("next"),
    }


def section_header(text: str) -> dict:
    return {
        "type": "control_head",
        "text": text,
        "subHeader": "",
    }


def radio_question(
    label: str,
    options: dict[str, str],
    required: bool = True,
) -> dict:
    opt_str = "|".join(options.values())
    return {
        "type": "control_radio",
        "text": label,
        "options": opt_str,
        "required": "Yes" if required else "No",
        "columns": "1",
        "labelAlign": "Top",
    }


def hidden_field(name: str) -> dict:
    return {
        "type": "control_hidden",
        "text": name,
        "name": name,
    }


# ── Page builders ──────────────────────────────────────────────────────────────

def build_case_questions(
    case: dict,
    group_name: str,
    url_map: dict[str, str],
    last_case: bool = False,
) -> list[dict]:
    q = case["question"]
    answer_options = case["answer_options"]
    llm_ans = case["llm_chosen_answer"]
    llm_text = answer_options.get(llm_ans, "")
    case_idx = case["case_index"]
    sources = case["used_sources"]

    questions: list[dict] = []

    # ── Page A: first impression ───────────────────────────────────────────────
    questions.append(section_header(f"{t('case')} {case_idx}"))
    questions.append({
        "type": "control_text",
        "text": f"""<div style="max-width:660px;padding:1.5rem;font-family:Arial,sans-serif;user-select:none;-webkit-user-select:none;">
  <div style="margin-bottom:1.25rem;">
    <div style="font-size:11px;font-weight:600;color:#9ca3af;text-transform:uppercase;letter-spacing:0.06em;margin-bottom:0.4rem;">{t("question")}</div>
    <p style="font-size:15px;color:#111;line-height:1.65;margin:0;">{q}</p>
  </div>
</div>""",
    })
    questions.append(
        radio_question(
            t("select_your_answer"),
            {k: f"{k}. {v}" for k, v in answer_options.items()},
        )
    )
    questions.append(page_break(next_button=t("view_llm_answer")))

    # ── Page B: source review ──────────────────────────────────────────────────
    questions.append(section_header(f"{t('case')} {case_idx}"))
    questions.append({
        "type": "control_text",
        "text": f"""<div style="max-width:660px;padding:1.5rem;font-family:Arial,sans-serif;user-select:none;-webkit-user-select:none;">
  <div style="margin-bottom:1.25rem;">
    <div style="font-size:11px;font-weight:600;color:#9ca3af;text-transform:uppercase;letter-spacing:0.06em;margin-bottom:0.4rem;">{t("question")}</div>
    <p style="font-size:15px;color:#111;line-height:1.65;margin:0;">{q}</p>
  </div>
  <hr style="border:none;border-top:1px solid #e5e7eb;margin:1.25rem 0;">
  <div style="background:#f3f7fc;border:1px solid #dbeafe;border-radius:10px;padding:1rem 1.25rem;margin-bottom:1.25rem;">
    <div style="font-size:11px;font-weight:600;color:#93afd4;text-transform:uppercase;letter-spacing:0.06em;margin-bottom:0.35rem;">{t("llm_answer")}</div>
    <div style="font-size:17px;font-weight:600;color:#185FA5;line-height:1.4;">{llm_ans}. {llm_text}</div>
  </div>
  <div style="border-left:3px solid #185FA5;padding:0.75rem 1rem;">
    <p style="font-size:14px;line-height:1.7;font-style:italic;font-weight:600;margin:0;">{t("llm_cited_texts")}</p>
  </div>
</div>""",
    })

    for i, src in enumerate(sources):
        doc_id = src["document_id"]
        key = f"{group_name}/case_{case_idx:02d}_source_{doc_id}"
        src_url = url_map.get(key)

        if src_url is None:
            raise KeyError(
                f"No URL found for {key!r} — did 06_upload_files.py finish?"
            )

        if SOURCE_DISPLAY == "pdf":
            src_embed = (
                f'<iframe src="{src_url}#navpanes=0&scrollbar=0&view=FitH" '
                f'style="width:100%;height:80vh;min-height:500px;border:none;display:block;"></iframe>'
            )
        else:
            src_embed = (
                f'<img src="{src_url}" alt="Source {doc_id}" '
                f'style="width:100%;max-width:700px;height:auto;display:block;margin:0;padding:0;">'
            )

        questions.append({
            "type": "control_text",
            "text": (
                f'<div style="margin:0.5rem 0 0;padding:0;">'
                f'<div style="font-size:16px;font-weight:700;color:#1f2937;text-transform:uppercase;letter-spacing:0.08em;text-align:center;margin:0 0 8px;">'
                f'{t("cited_source")} {i + 1}'
                f'</div>'
                f'{src_embed}'
                f'<div style="background:#fff7ed;border:1px solid #fdba74;border-left:5px solid #f97316;border-radius:6px;padding:1rem 1.25rem;margin:1.5rem 0 0;display:flex;align-items:flex-start;gap:0.6rem;">'
                f'<span style="font-size:20px;line-height:1.5;flex-shrink:0;">💡</span>'
                f'<p style="font-size:12px;color:#374151;line-height:1.7;margin:0;">'
                f'{t("support_instruction")}'
                f'</p>'
                f'</div>'
                f'<p style="font-size:14px;font-weight:700;line-height:1.5;margin:1.5rem 0 0;">'
                f'<span style="color:#b45309;">{t("reminder_llm_answer")} </span>'
                f'<span style="color:#185FA5;">{llm_ans}. {llm_text}</span>'
                f'</p>'
                f'</div>'
            ),
        })

        questions.append(
            radio_question(
                label=t("support_question"),
                options={
                    "Supports": t("supports"),
                    "Does not support": t("does_not_support"),
                },
            )
        )

        if i < len(sources) - 1:
            questions.append({
                "type": "control_text",
                "text": (
                    '<hr style="border:none;border-top:2px solid #e5e7eb;'
                    'margin:1.5rem 0;">'
                ),
            })
        else:
            questions.append({
                "type": "control_text",
                "text": (
                    '<hr style="border:none;border-top:4px solid #e5e7eb;'
                    'margin:1.5rem 0;">'
                ),
            })
            questions.append(
                radio_question(
                    label=t("final_answer_question"),
                    options={k: f"{k}. {v}" for k, v in answer_options.items()},
                )
            )

    if not last_case:
        questions.append(page_break(next_button=t("next_case")))
    else:
        questions.append(page_break(next_button=t("finish")))

    return questions


def intro_page_questions() -> list[dict]:
    questions = [hidden_field("PID")]

    if DKFZ_LOGO_URL:
        questions.append({
            "type": "control_text",
            "text": (
                f'<img src="{DKFZ_LOGO_URL}" alt="DKFZ" '
                f'style="height:60px;width:auto;display:block;margin-bottom:1rem;">'
            ),
        })

    questions += [
        section_header(t("study_title")),
        {
            "type": "control_radio",
            "text": t("role_question"),
            "options": join_options(t("role_options")),
            "required": "Yes",
            "allowOther": "Yes",
            "otherText": t("other"),
            "columns": "1",
            "labelAlign": "Top",
        },
        {
            "type": "control_dropdown",
            "text": t("derm_years"),
            "options": join_options(t("years_options")),
            "required": "Yes",
        },
        {
            "type": "control_dropdown",
            "text": t("gp_years"),
            "options": join_options(t("years_options")),
            "required": "Yes",
        },
        {
            "type": "control_radio",
            "text": t("board_certified"),
            "options": join_options([t("yes"), t("no")]),
            "required": "Yes",
        },
        {
            "type": "control_text",
            "text": f"""<div style="max-width:660px;font-family:Arial,sans-serif;font-size:14px;color:#374151;line-height:1.7;">
  <p style="font-size:16px;font-weight:600;color:#111;margin:0 0 1rem;">{t("consent_title")}</p>
  <p style="margin:0 0 0.85rem;">{t("consent_p1")}</p>
  <p style="margin:0 0 0.85rem;">{t("consent_p2")}</p>
  <p style="margin:0 0 0.85rem;">{t("consent_p3")}</p>
  <p style="margin:0;">{t("consent_p4")}</p>
</div>""",
        },
        {
            "type": "control_checkbox",
            "text": t("informed_consent"),
            "options": t("informed_consent_option"),
            "required": "Yes",
        },
        {
            "type": "control_checkbox",
            "text": t("ai_tools"),
            "options": t("ai_tools_option"),
            "required": "Yes",
        },
        page_break(next_button=t("start")),
    ]

    return questions


def final_page_questions() -> list[dict]:
    return [
        section_header(t("thank_you")),
        {
            "type": "control_text",
            "text": (
                f'<p style="font-family:Arial,sans-serif;font-size:15px;'
                f'color:#374151;">{t("completed")}</p>'
            ),
        },
        {
            "type": "control_textarea",
            "text": t("technical_difficulties"),
            "required": "No",
            "hint": t("technical_hint"),
        },
        {
            "type": "control_button",
            "text": t("submit"),
            "buttonAlign": "auto",
        },
    ]


# ── Form creation ──────────────────────────────────────────────────────────────

def create_group_form(group_file: Path, url_map: dict[str, str]) -> str:
    with open(group_file, encoding="utf-8") as f:
        cases = json.load(f)

    if TEST_MODE:
        cases = cases[:1]

    group_name = group_file.stem
    form_title = f"DermaLLM Study — {group_name} — {LANGUAGE.upper()}"

    print(f"\nCreating form: {form_title}")

    form_id = create_form(form_title)
    print(f"  Form ID: {form_id}")

    all_questions: list[dict] = intro_page_questions()

    for i, case in enumerate(cases):
        is_last = i == len(cases) - 1
        all_questions.extend(
            build_case_questions(
                case,
                group_name,
                url_map,
                last_case=is_last,
            )
        )
        print(
            f"  Built questions for case {case['case_index']} "
            f"({i + 1}/{len(cases)})"
        )

    all_questions.extend(final_page_questions())
    print(f"  Total questions: {len(all_questions)}")

    # Chunk into 50-question batches, because of the Jotform API limit.
    chunk_size = 50
    n_chunks = (len(all_questions) + chunk_size - 1) // chunk_size

    for ci, i in enumerate(range(0, len(all_questions), chunk_size)):
        print(
            f"  Uploading chunk {ci + 1}/{n_chunks} "
            f"(questions {i + 1}–{min(i + chunk_size, len(all_questions))})"
        )
        add_questions(form_id, all_questions[i : i + chunk_size], order_offset=i)
        time.sleep(1.0)

    form_url = f"https://eu.jotform.com/{form_id}"
    print(f"  URL: {form_url}")

    return form_id


def main() -> None:
    url_map = load_url_map()
    print(f"Loaded {len(url_map)} source URLs from {URL_MAP}")
    print(f"Using LANGUAGE={LANGUAGE!r}")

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