"""
jotform_api.py

Thin Jotform REST client, plus the question-dict helpers shared by the forms we
build here.

Lifted from scripts/reader_study/07_create_jotform_survey.py, which is left
untouched: it and its German sibling have already produced live forms with real
submissions and are untracked by git, so a refactor there has no safety net and
buys this arm nothing.

Beyond that script's helpers this adds clone_form / list_questions /
update_question, which the gastro item-review form needs because its ranking
field is a widget. A `control_widget` cannot be created through
POST /form/{id}/questions -- the type has no entry in Jotform's properties
reference, and replaying a working widget's own JSON is reported to produce a
field that looks identical and does not function. So the widget is configured
once by hand in a template form, and that form is cloned.
"""

import os
import time
from pathlib import Path

import requests
from dotenv import load_dotenv
from pypdf import PdfReader

load_dotenv()

API_KEY = os.environ["JOTFORM_API_KEY"]
API_BASE = "https://eu-api.jotform.com"

# Daily API call budget, as reported by the last response. Jotform returns this
# on every call; a long run that dies at "limit reached" is otherwise a mystery.
limit_left = None


def api(method: str, path: str, max_retries: int = 6, **kwargs) -> dict:
    global limit_left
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
        if data.get("limit-left") is not None:
            limit_left = data["limit-left"]
        return data["content"]
    raise RuntimeError(f"Still rate limited after {max_retries} retries")


def create_form(title: str) -> str:
    content = api("POST", "/form", data={"properties[title]": title})
    return str(content["id"])


def clone_form(template_id: str, title: str) -> str:
    """Copy a template form, widgets and their settings intact, then retitle it."""
    content = api("POST", f"/form/{template_id}/clone")
    form_id = str(content["id"])
    api("POST", f"/form/{form_id}/properties", data={"properties[title]": title})
    return form_id


def list_questions(form_id: str) -> dict:
    """Every question on a form, keyed by qid."""
    return api("GET", f"/form/{form_id}/questions")


# Top Choice Ranking's canonical widget id (confirmed from a live form: its
# `selectedField`). A template can carry other control_widget fields too --
# a Progress Bar, a different "Ranking Widget" -- and `cfname` is just the
# field's editable display label, not a safe way to tell them apart, so this
# is the one identifier to filter on.
TOP_CHOICE_RANKING_WIDGET_ID = "bb917e50e9786bd2e7d7ae7e"


def widget_questions(form_id: str) -> list[dict]:
    """The form's Top Choice Ranking fields, in form order, qid attached.

    Filtered on selectedField, not on type == "control_widget" alone --
    that alone would also match any other widget kind on the same form.
    """
    qs = list_questions(form_id)
    out = [dict(q, qid=str(qid)) for qid, q in qs.items()
           if q.get("selectedField") == TOP_CHOICE_RANKING_WIDGET_ID]
    return sorted(out, key=lambda q: int(q.get("order") or 0))


def update_question(form_id: str, qid: str, props: dict) -> dict:
    """Edit one existing question's properties in place.

    POST, not PUT: Jotform documents no single-question PUT.
    """
    flat = {f"question[{k}]": str(v) for k, v in props.items()}
    return api("POST", f"/form/{form_id}/question/{qid}", data=flat)


def delete_question(form_id: str, qid: str) -> dict:
    return api("DELETE", f"/form/{form_id}/question/{qid}")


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


def add_questions(form_id: str, questions: list[dict], orders: list[int]) -> list[str]:
    """Add questions at explicit orders.

    Orders are passed in rather than derived from position, because this form
    interleaves new questions with cloned widgets already sitting at their own
    orders.
    """
    qids: list[str] = []
    for q, order in zip(questions, orders):
        try:
            qids.append(add_question(form_id, q, order=order))
        except Exception as e:
            print(f"\n  ERROR on question at order {order} (type={q.get('type')}): {e}")
            raise
    return qids


# ── Question builders ─────────────────────────────────────────────────────────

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


def hidden_field(name: str) -> dict:
    return {
        "type": "control_hidden",
        "text": name,
        "name": name,
    }


def free_text(html: str) -> dict:
    return {"type": "control_text", "text": html}


# Height the browser's PDF viewer adds on top of the page itself: Chrome's toolbar
# is 56px plus a few px of page shadow; Firefox's is smaller and leaves ~50px of
# grey. Erring tall keeps the last line visible, as scrollbar=0 hides the scrollbar.
PDF_VIEWER_CHROME_PX = 80


def pdf_iframe(src_url: str, pdf_path: Path | None = None) -> str:
    """Embed a source PDF. A single-page PDF gets a box that ends where its page
    does, but never taller than the fixed box (80vh, at least 500px) that every
    PDF used to get; a longer page scrolls inside it as before. Anything else (or
    no local copy) keeps the fixed box."""
    src = f"{src_url}#navpanes=0&scrollbar=0&view=FitH"
    fixed = "max(80vh,500px)"
    if pdf_path is not None and pdf_path.exists():
        pages = PdfReader(pdf_path).pages
        if len(pages) == 1:
            box = pages[0].cropbox   # what the viewer shows; the renderer crops an A4 mediabox
            ratio = 100 * float(box.height) / float(box.width)
            # cqw = 1% of the wrapper's width. A browser without container units
            # drops the second height and keeps the fixed one.
            return (f'<div style="container-type:inline-size;width:100%;">'
                    f'<iframe src="{src}" style="width:100%;height:{fixed};'
                    f'height:min(calc({ratio:.3f}cqw + {PDF_VIEWER_CHROME_PX}px),{fixed});'
                    f'border:none;display:block;"></iframe></div>')
    return (f'<iframe src="{src}" style="width:100%;height:80vh;min-height:500px;'
            f'border:none;display:block;"></iframe>')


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


def textbox(label: str, required: bool = False, hint: str = "") -> dict:
    return {
        "type": "control_textbox",
        "text": label,
        "required": "Yes" if required else "No",
        "hint": hint,
        "labelAlign": "Top",
    }


def textarea(label: str, required: bool = False, hint: str = "") -> dict:
    return {
        "type": "control_textarea",
        "text": label,
        "required": "Yes" if required else "No",
        "hint": hint,
        "labelAlign": "Top",
    }


def submit_button(text: str = "Submit") -> dict:
    return {"type": "control_button", "text": text, "buttonAlign": "auto"}
