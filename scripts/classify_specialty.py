"""Filter a MedQA-style question pool for a given medical specialty using an
LLM binary classifier, replicating the colleague's dermatology-filtering
method (same prompt shape, same local llama-4 backend) for a new specialty.

Colleague's original prompt (dermatology):
    system: "... classify whether a medical question is from the field
             of {specialty}. Respond with:
             {Specialty}: true/false"
    user:   "QUESTION:\n{question}"

This script reuses that exact shape, substituting the specialty name, against
configs/answerer/llama4/*.yaml's local backend (http://localhost:9500/v1).

Resumable: labels are appended to a JSONL sidecar as soon as they're produced,
so an interrupted run (e.g. server restart) picks up where it left off instead
of re-classifying already-labeled questions.

Usage:
    python scripts/classify_specialty.py --specialty Urology
    python scripts/classify_specialty.py --specialty Gastroenterology
    python scripts/classify_specialty.py --specialty Ophthalmology

    # after your local llama.cpp server is up on localhost:9500
"""
import argparse
import json
import os
import re
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import tqdm
from openai import OpenAI

DATA = os.path.expanduser("~/data")

SYSTEM_TEMPLATE = """You are provided questions by the user. Your task is it, to classify whether a medical question is from the field
of {specialty}. You respond with the following response format without
using any further text:

{specialty}: "true/false"
"""

USER_TEMPLATE = 'QUESTION:\n"{question}"\n\nCORRECT ANSWER:\n"{answer}"'

TRUE_FALSE_RE = re.compile(r"\btrue\b|\bfalse\b", re.IGNORECASE)

_write_lock = threading.Lock()


def load_questions(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data["questions"]


def load_done_ids(labels_path: Path) -> dict:
    """Rows whose label is None (unparsed reply or exhausted-retry ERROR) are
    NOT considered done — they're retried on the next run instead of being
    silently and permanently excluded."""
    done = {}
    if not labels_path.exists():
        return done
    with open(labels_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if row["label"] is not None:
                done[row["qid"]] = row["label"]
    return done


def append_label(labels_path: Path, qid: str, label, raw: str) -> None:
    with _write_lock:
        with open(labels_path, "a", encoding="utf-8") as f:
            f.write(json.dumps({"qid": qid, "label": label, "raw": raw}) + "\n")


def make_client(local_base_url: str) -> OpenAI:
    return OpenAI(
        base_url=local_base_url,
        api_key=os.getenv("LOCAL_API_KEY", "local-dev-key"),
    )


def classify(client: OpenAI, model: str, specialty: str, question: str, answer: str) -> tuple[bool | None, str]:
    resp = client.chat.completions.create(
        model=model,
        temperature=0.0,
        max_tokens=16,
        messages=[
            {"role": "system", "content": SYSTEM_TEMPLATE.format(specialty=specialty)},
            {"role": "user", "content": USER_TEMPLATE.format(question=question, answer=answer or "unknown")},
        ],
    )
    raw = (resp.choices[0].message.content or "").strip()
    m = TRUE_FALSE_RE.search(raw)
    if not m:
        return None, raw
    return m.group(0).lower() == "true", raw


def process_one(qid, question_text, answer_text, client, model, specialty, verbose):
    last_err = None
    for attempt in range(3):
        try:
            return qid, *classify(client, model, specialty, question_text, answer_text)
        except Exception as e:
            last_err = e
            if verbose:
                tqdm.tqdm.write(f"  [{qid}] attempt {attempt + 1} failed: {e}")
            if attempt < 2:
                time.sleep(3 * (attempt + 1))
    tqdm.tqdm.write(f"  [{qid}] giving up after 3 attempts: {last_err}")
    return qid, None, "ERROR"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--specialty", required=True, help='e.g. "Urology", "Gastroenterology", "Ophthalmology"')
    p.add_argument("--input", default=f"{DATA}/shared/medqa_full.json")
    p.add_argument("--output", default=None, help="Defaults to <derma>/medqa_<specialty_lower>.json")
    p.add_argument("--labels", default=None, help="JSONL checkpoint file, defaults next to --output")
    p.add_argument("--model", default="bartowski/Meta-Llama-4")
    p.add_argument("--local-base-url", default="http://localhost:9500/v1")
    p.add_argument("--max-workers", type=int, default=2)
    p.add_argument("--verbose", action="store_true")
    p.add_argument(
        "--medmcqa-subject", default=None,
        help='Restrict MedMCQA rows to metadata.subject_name == this value (e.g. "Ophthalmology") '
             "instead of classifying all of MedMCQA. Sources with no subject_name (MedQA, MMLU) "
             "are always classified in full, since there's no ground-truth tag to pre-filter on.",
    )
    args = p.parse_args()

    specialty_slug = args.specialty.strip().lower().replace(" ", "_")
    output_path = Path(args.output or f"{DATA}/{specialty_slug}/medqa_{specialty_slug}.json")
    labels_path = Path(args.labels or f"{DATA}/{specialty_slug}/medqa_{specialty_slug}.labels.jsonl")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    labels_path.parent.mkdir(parents=True, exist_ok=True)

    questions = load_questions(args.input)
    if args.medmcqa_subject:
        candidate_ids = {
            qid for qid, q in questions.items()
            if q["source"] != "MedMCQA" or q["metadata"].get("subject_name") == args.medmcqa_subject
        }
        skipped = len(questions) - len(candidate_ids)
        print(f"--medmcqa-subject={args.medmcqa_subject!r}: skipping {skipped} MedMCQA rows not tagged that subject")
    else:
        candidate_ids = set(questions)

    done = load_done_ids(labels_path)
    todo = [
        (qid, q["question"], q.get("correct_answer"))
        for qid, q in questions.items() if qid in candidate_ids and qid not in done
    ]

    print(f"Specialty: {args.specialty}")
    print(f"Input: {args.input}  total={len(questions)}  candidates={len(candidate_ids)}  "
          f"already_labeled={len(done.keys() & candidate_ids)}  remaining={len(todo)}")

    if todo:
        client = make_client(args.local_base_url)
        bar = tqdm.tqdm(total=len(todo), desc=args.specialty, unit="q")
        errors = 0
        with ThreadPoolExecutor(max_workers=args.max_workers) as pool:
            futures = [
                pool.submit(process_one, qid, qtext, atext, client, args.model, args.specialty, args.verbose)
                for qid, qtext, atext in todo
            ]
            for fut in as_completed(futures):
                qid, label, raw = fut.result()
                if label is None:
                    errors += 1
                append_label(labels_path, qid, label, raw)
                bar.update(1)
                bar.set_postfix(errors=errors)
        bar.close()
        done = load_done_ids(labels_path)

    matched_ids = [qid for qid, label in done.items() if label is True and qid in candidate_ids]
    print(f"Matched: {len(matched_ids)} / {len(done.keys() & candidate_ids)} labeled ({len(candidate_ids)} candidates)")

    out_questions = {}
    for qid in matched_ids:
        entry = dict(questions[qid])
        entry["metadata"] = dict(entry.get("metadata") or {})
        entry["metadata"][specialty_slug] = True
        out_questions[qid] = entry

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump({"questions": out_questions}, f, indent=2, ensure_ascii=False)
    print(f"Wrote {len(out_questions)} questions -> {output_path}")


if __name__ == "__main__":
    main()
