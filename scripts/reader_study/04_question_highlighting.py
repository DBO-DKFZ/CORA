"""
Highlight key clinical phrases within question stems in reader study JSON files.

Reads group_*.json from INPUT_DIR, asks an LLM which phrases in each question stem
to mark, inserts the annotation tags itself (so the stem text can't change), and
writes the updated files back in place (or to --output-dir).
"""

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


_SYSTEM_PROMPT = """\
You pick the important clinical keywords in an exam question so they can be shown in bold.

Return ONLY JSON: {"phrases": ["<phrase>", ...]}
- Copy each phrase exactly as it appears in the text (same spelling, case, and punctuation).
- Pick the key clinical findings, history, exam signs, test results, and the actual question being asked.
- Keep phrases short (usually 1-5 words); list them in the order they appear.
- Never answer, rewrite, summarise, or interpret the question."""


def wrap_phrases(question: str, phrases: list, open_tag: str, close_tag: str) -> tuple[str, list[str]]:
    """Wrap the first free occurrence of each phrase. Returns (annotated, phrases not found).
    Only tags are ever inserted, so the question text itself cannot change."""
    spans: list[tuple[int, int]] = []
    missing: list[str] = []
    for ph in phrases:
        if not isinstance(ph, str) or not ph.strip():
            continue
        ph = ph.strip()
        start = question.find(ph)
        while start >= 0 and any(start < e and start + len(ph) > s for s, e in spans):
            start = question.find(ph, start + 1)  # overlaps an earlier phrase: try the next occurrence
        if start < 0:
            missing.append(ph)
        else:
            spans.append((start, start + len(ph)))
    out = question
    for s, e in sorted(spans, reverse=True):  # right to left keeps earlier offsets valid
        out = f"{out[:s]}{open_tag}{out[s:e]}{close_tag}{out[e:]}"
    return out, missing


# ── LLM call ──────────────────────────────────────────────────────────────────
def _highlight_question(
    client: OpenAI,
    question: str,
    model: str,
    provider: str,
    style: str,
) -> str | None:
    """Ask for the phrases only and insert the tags here: an earlier version had the
    model return the whole annotated question, and gpt-5.4 kept rewording stems."""
    open_tag, close_tag = _ANNOTATION_TAGS[style]
    extra = (
        {"reasoning_effort": "low"}
        if (provider == "openai" and model in ("gpt-5", "gpt-5-mini", "gpt-5.5"))
        else {"temperature": 0}
    )

    for attempt in range(3):
        try:
            response = client.chat.completions.create(
                model=model,
                response_format={"type": "json_object"},
                messages=[
                    {"role": "system", "content": _SYSTEM_PROMPT},
                    {"role": "user",   "content": question},
                ],
                **extra,
            )
            phrases = json.loads(response.choices[0].message.content).get("phrases", [])
            if not isinstance(phrases, list) or not phrases:
                print(f"\n  No phrases returned — retrying")
                continue
            annotated, missing = wrap_phrases(question, phrases, open_tag, close_tag)
            if missing:
                print(f"\n  {len(missing)}/{len(phrases)} phrase(s) not found verbatim, skipped: {missing[:3]}")
            if annotated == question:
                continue
            return annotated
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


def _already_annotated(path: Path, open_tag: str) -> bool:
    with open(path, encoding="utf-8") as f:
        return any(open_tag in case["question"] for case in json.load(f))


# ── Main ──────────────────────────────────────────────────────────────────────
def main() -> None:
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, default=INPUT_DIR, help=f"default: {INPUT_DIR}")
    parser.add_argument("--output-dir", type=Path, default=None, help="default: same as --input-dir (in place)")
    parser.add_argument("--group", default=None, help="Only process this group (e.g. group_01)")
    parser.add_argument("--force", action="store_true", help="Re-annotate even if already annotated")
    args = parser.parse_args()
    input_dir  = args.input_dir
    output_dir = args.output_dir or args.input_dir

    group_files = sorted(input_dir.glob("group_*/group_*.json"))
    if args.group:
        group_files = [p for p in group_files if p.parent.name == args.group]
    if not group_files:
        print(f"No group_*/group_*.json files found in {input_dir}")
        return

    print(f"Found {len(group_files)} group file(s) in {input_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)

    client      = make_client(PROVIDER, LOCAL_BASE_URL)
    open_tag, _ = _ANNOTATION_TAGS[ANNOTATION_STYLE]
    total_written = 0

    for path in group_files:
        out_dir  = output_dir / path.parent.name
        out_path = out_dir / path.name

        # Output usually IS the input (in place), so existence alone can't mean
        # "done" -- check for the annotation tag instead, which also stops a
        # re-run from double-annotating.
        if out_path.exists() and not args.force and _already_annotated(out_path, open_tag):
            print(f"  Skipping {path.name} (already annotated — use --force to redo)")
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

    print(f"\nDone. Wrote {total_written} file(s) → {output_dir}/  [style={ANNOTATION_STYLE}]")


if __name__ == "__main__":
    main()
