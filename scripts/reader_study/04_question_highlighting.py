"""
Highlight key clinical phrases within question stems in reader study JSON files.

Reads group_*.json from INPUT_DIR, asks an LLM to return the question text
with annotation tags already inserted, and writes the updated files to OUTPUT_DIR.
"""

import difflib
import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI
from tqdm import tqdm

load_dotenv()

# ── Parameters ────────────────────────────────────────────────────────────────
INPUT_DIR  = Path("./reader_studies/dermatology/materials/en")
OUTPUT_DIR = Path("./reader_studies/dermatology/materials/en")

MAX_WORKERS      = 8
ANNOTATION_STYLE = "bold"   # "highlight", "underline", "color", or "bold"

PROVIDER       = "openai"
MODEL          = "gpt-5.4"
LOCAL_BASE_URL = "http://localhost:8080/v1"

# ── Annotation tags ───────────────────────────────────────────────────────────
_ANNOTATION_TAGS: dict[str, tuple[str, str]] = {
    "highlight": ("<mark>",                       "</mark>"),
    "underline": ("<u>",                          "</u>"),
    "color":     ('<span style="color:#2563eb">', "</span>"),
    "bold":      ("<strong>",                     "</strong>"),
}


# ── Client ────────────────────────────────────────────────────────────────────
def make_client(provider: str, local_base_url: str) -> OpenAI:
    if provider == "openai":
        return OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
    elif provider == "together":
        return OpenAI(api_key=os.getenv("TOGETHER_API_KEY"), base_url="https://api.together.xyz/v1")
    elif provider == "local":
        return OpenAI(base_url=local_base_url, api_key="none")
    else:
        raise ValueError(f"Unknown provider {provider!r}. Use 'openai', 'together', or 'local'.")


_SYSTEM_PROMPT = (
    "You are a text annotator. Your only job is to add HTML tags to the text the user gives you. "
    "Never answer, rewrite, summarise, or interpret the text. "
    "Return the exact input with only HTML tags inserted."
)

def _strip_tags(text: str) -> str:
    return re.sub(r"<[^>]+>", "", text)


# ── LLM call ──────────────────────────────────────────────────────────────────
def _highlight_question(
    client: OpenAI,
    question: str,
    model: str,
    provider: str,
    style: str,
) -> str | None:
    open_tag, close_tag = _ANNOTATION_TAGS[style]
    extra = (
        {"reasoning_effort": "low"}
        if (provider == "openai" and model in ("gpt-5", "gpt-5-mini", "gpt-5.5"))
        else {"temperature": 0}
    )
    user_content = (
        f"{question}\n\n"
        f"Bold the important clinical keywords using HTML tags. "
        f"Wrap each keyword with {open_tag} and {close_tag}. "
        f"Do not use markdown (**). Return only the full annotated text, nothing else."
    )

    for attempt in range(3):
        try:
            response = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": _SYSTEM_PROMPT},
                    {"role": "user",   "content": user_content},
                ],
                **extra,
            )
            result = response.choices[0].message.content.strip()
            stripped = _strip_tags(result)
            similarity = difflib.SequenceMatcher(None, stripped, question, autojunk=False).ratio()
            if similarity < 0.90:
                print(f"\n  Validation failed (similarity={similarity:.2f}) — retrying")
                continue
            return result
        except Exception as e:
            wait = 2 ** attempt
            print(f"\n  API error (attempt {attempt + 1}): {e} — retrying in {wait}s")
            time.sleep(wait)
    return None


# ── Per-question worker ───────────────────────────────────────────────────────
def process_question(
    client: OpenAI,
    question_id: str,
    question: str,
    model: str,
    provider: str,
    style: str,
) -> tuple[str, str | None]:
    return question_id, _highlight_question(client, question, model, provider, style)


# ── Main ──────────────────────────────────────────────────────────────────────
def main() -> None:
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--group", default=None, help="Only process this group (e.g. group_01)")
    parser.add_argument("--force", action="store_true", help="Overwrite existing output files")
    args = parser.parse_args()

    group_files = sorted(INPUT_DIR.glob("group_*/group_*.json"))
    if args.group:
        group_files = [p for p in group_files if p.parent.name == args.group]
    if not group_files:
        print(f"No group_*/group_*.json files found in {INPUT_DIR}")
        return

    print(f"Found {len(group_files)} group file(s) in {INPUT_DIR}")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    client      = make_client(PROVIDER, LOCAL_BASE_URL)
    open_tag, _ = _ANNOTATION_TAGS[ANNOTATION_STYLE]
    total_written = 0

    for path in group_files:
        out_dir  = OUTPUT_DIR / path.parent.name
        out_path = out_dir / path.name

        if out_path.exists() and not args.force:
            print(f"  Skipping {path.name} (output already exists — use --force to overwrite)")
            continue

        with open(path, encoding="utf-8") as f:
            cases = json.load(f)

        results: dict[str, str | None] = {}
        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
            futures = {
                pool.submit(
                    process_question,
                    client, case["question_id"], case["question"],
                    MODEL, PROVIDER, ANNOTATION_STYLE,
                ): case["question_id"]
                for case in cases
            }
            for future in tqdm(as_completed(futures), total=len(futures), desc=path.name):
                qid, marked = future.result()
                results[qid] = marked

        failed = [qid for qid, v in results.items() if v is None]
        if failed:
            print(f"  {len(failed)} failed LLM call(s) in {path.name} — skipping file (re-run to retry)")
            continue

        for case in cases:
            if results[case["question_id"]] is not None:
                case["question"] = results[case["question_id"]]

        out_dir.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(cases, f, indent=2, ensure_ascii=False)

        marks = sum(case["question"].count(open_tag) for case in cases)
        print(f"  Wrote {out_path}  [{marks} phrases marked across {len(cases)} questions]")
        total_written += 1

    print(f"\nDone. Wrote {total_written} file(s) → {OUTPUT_DIR}/  [style={ANNOTATION_STYLE}]")


if __name__ == "__main__":
    main()
