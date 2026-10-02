"""
Fix spelling mistakes in reader study question stems and answer options using GPT-5.
Writes corrected files in-place; originals are backed up to --backup-dir.

The model never rewrites the text. It returns only the edits it wants, as exact
find/replace pairs per field, and this script applies them after checking each
one (see check_edit). Most questions need nothing, so the typical reply is
{"edits": []} -- a few tokens instead of the whole question and every option.

Replies are cached in <input-dir>/spelling_cache.json keyed on the exact text, so
a --dry-run followed by a live run (or a re-run after an interruption) makes no
repeat API calls. Live runs also write every accepted/rejected edit to
<input-dir>/spelling_edits_log.json as a record of what was changed.

With --output-dir the input is left untouched and every group file is written to
the output folder instead (edits applied, no backups needed); the edits log goes
there too. --cache-dir moves the reply cache (00_pipeline.py keeps it outside the
stage folders, so redoing the stage doesn't pay for the calls again).
"""

import argparse
import difflib
import glob
import hashlib
import json
import os
import re
import shutil
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed

from dotenv import load_dotenv
from openai import OpenAI
from tqdm import tqdm

load_dotenv()

SYSTEM_PROMPT = """\
You are a medical copy editor checking exam questions for typos.

Return ONLY the edits needed, as JSON:
{"edits": [{"field": "<question or option letter>", "find": "<exact text>", "replace": "<corrected text>"}]}
Return {"edits": []} when nothing needs fixing -- this is the expected answer for most questions.

Rules:
- Fix only clear spelling mistakes, typos, and grammatical errors (e.g. "heart bum" -> "heartburn", "choleochal" -> "choledochal").
- "field" is "question" or the letter of an answer option.
- "find" must be copied exactly from that field and occur only once in it. Keep it short (a few words at most); add a neighbouring word only if needed to make it unique.
- Do NOT change medical terms, drug names, abbreviations, numbers, units, or clinical facts.
- Do NOT change British/American spelling, capitalisation, or punctuation style. Do NOT rephrase.
- Do NOT change what any answer option means."""

MODEL            = "gpt-5"
MAX_WORKERS      = 8
MAX_FIND_WORDS   = 5     # a spelling/grammar fix is local; longer spans are rewrites
MIN_EDIT_RATIO   = 0.5   # find vs replace similarity -- "heart bum"->"heartburn" is ~0.9
MIN_FIELD_RATIO  = 0.9   # whole field before vs after all accepted edits

_NUMBER_RE = re.compile(r'\d+(?:[.,]\d+)?')


# ── LLM ───────────────────────────────────────────────────────────────────────

def _user_message(entry: dict) -> str:
    lines = [f"[question]\n{entry['question']}", ""]
    lines += [f"[{k}] {v}" for k, v in entry["answer_options"].items()]
    return "\n".join(lines)


def _cache_key(entry: dict, model: str) -> str:
    payload = json.dumps([model, SYSTEM_PROMPT, entry["question"], entry["answer_options"]],
                         sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def request_edits(client: OpenAI, entry: dict, model: str) -> list[dict]:
    """One call; raises on API or JSON failure (the caller retries next run)."""
    response = client.chat.completions.create(
        model=model,
        reasoning_effort="low",
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": _user_message(entry)},
        ],
    )
    edits = json.loads(response.choices[0].message.content).get("edits", [])
    if not isinstance(edits, list):
        raise ValueError(f"'edits' is not a list: {edits!r}")
    return edits


# ── Guards ────────────────────────────────────────────────────────────────────

def _field_text(entry: dict, field: str) -> str | None:
    if field == "question":
        return entry["question"]
    return entry["answer_options"].get(field)


def check_edit(entry: dict, edit: dict) -> str | None:
    """Return None if the edit is acceptable, else the reason it is rejected."""
    if not isinstance(edit, dict):
        return "malformed edit"
    field, find, replace = edit.get("field"), edit.get("find"), edit.get("replace")
    if not isinstance(find, str) or not isinstance(replace, str) or not find:
        return "missing find/replace"
    text = _field_text(entry, str(field))
    if text is None:
        return f"unknown field {field!r}"
    if find == replace:
        return "no-op"
    n = text.count(find)
    if n != 1:
        return f"find occurs {n}x in field"
    if len(find.split()) > MAX_FIND_WORDS:
        return f"find spans >{MAX_FIND_WORDS} words"
    if difflib.SequenceMatcher(None, find, replace).ratio() < MIN_EDIT_RATIO:
        return "replacement too different"
    if _NUMBER_RE.findall(find) != _NUMBER_RE.findall(replace):
        return "changes a number"
    return None


def apply_edits(entry: dict, edits: list[dict]) -> tuple[dict, list[dict]]:
    """Return (corrected {question, answer_options}, log of every edit with its outcome).
    Option keys can't change: edits only patch text inside existing fields."""
    fields = {"question": entry["question"], **entry["answer_options"]}
    log = []
    for edit in edits:
        reason = check_edit(entry, edit)
        if reason is None:
            f = edit["field"]
            # re-check against the already-patched text (two edits may overlap)
            if fields[f].count(edit["find"]) != 1:
                reason = "overlaps an earlier edit"
            else:
                fields[f] = fields[f].replace(edit["find"], edit["replace"])
        log.append({**edit, "accepted": reason is None, "reason": reason})

    for f, new in fields.items():
        old = _field_text(entry, f)
        if new != old and difflib.SequenceMatcher(None, old, new).ratio() < MIN_FIELD_RATIO:
            fields[f] = old  # too much changed overall: keep the original field
            for item in log:
                if item.get("field") == f and item["accepted"]:
                    item["accepted"], item["reason"] = False, "field changed too much overall"

    corrected = {
        "question": fields["question"],
        "answer_options": {k: fields[k] for k in entry["answer_options"]},
    }
    return corrected, log


# ── Files ─────────────────────────────────────────────────────────────────────

def _load_json(path: str, default):
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    return default


def _save_json(path: str, obj) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)
        f.write("\n")


def _print_log(path: str, entry: dict, log: list[dict]) -> None:
    print(f"\n[{os.path.basename(path)}] case {entry.get('case_index')} question_id={entry['question_id']}")
    for item in log:
        mark = "✓" if item["accepted"] else f"✗ ({item['reason']})"
        print(f"  {mark} [{item.get('field')}] {item.get('find')!r} -> {item.get('replace')!r}")


INPUT_DIR = "./reader_studies/dermatology/manifests"
BACKUP_DIR = "./reader_studies/dermatology/backups/manifests"
GROUP = None  # e.g. "group_01", or None to process all groups


def main():
    parser = argparse.ArgumentParser(description="Fix spelling in reader study JSON files")
    parser.add_argument(
        "--input-dir", default=INPUT_DIR,
        help=f"Root directory containing group_XX/ subdirs (default: {INPUT_DIR})",
    )
    parser.add_argument(
        "--backup-dir", default=BACKUP_DIR,
        help=f"Directory to write backups before editing (default: {BACKUP_DIR})",
    )
    parser.add_argument(
        "--no-backup", action="store_true",
        help="Skip backup (not recommended)",
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Print proposed changes without writing any files (replies are still cached)",
    )
    parser.add_argument(
        "--group", type=str, default=GROUP,
        help="Process a single group only, e.g. --group group_01",
    )
    parser.add_argument("--model", default=MODEL, help=f"OpenAI model (default: {MODEL})")
    parser.add_argument("--max-workers", type=int, default=MAX_WORKERS)
    parser.add_argument("--output-dir", default=None,
                        help="Write corrected copies here instead of editing --input-dir in place")
    parser.add_argument("--cache-dir", default=None,
                        help="Where spelling_cache.json lives (default: --input-dir)")
    args = parser.parse_args()
    log_dir = args.output_dir or args.input_dir

    pattern = (
        os.path.join(args.input_dir, args.group, f"{args.group}.json")
        if args.group
        else os.path.join(args.input_dir, "group_*", "group_*.json")
    )
    files = sorted(glob.glob(pattern))
    if not files:
        print(f"No files found matching: {pattern}")
        return

    backup_dir = None if args.no_backup or args.dry_run or args.output_dir else args.backup_dir
    mode = "DRY RUN" if args.dry_run else "LIVE"
    groups = {path: _load_json(path, []) for path in files}
    n_cases = sum(len(cases) for cases in groups.values())

    # ── Ask the model (cached) ───────────────────────────────────────────────
    os.makedirs(args.cache_dir or args.input_dir, exist_ok=True)
    cache_path = os.path.join(args.cache_dir or args.input_dir, "spelling_cache.json")
    cache: dict[str, list[dict]] = _load_json(cache_path, {})
    cache_lock = threading.Lock()
    todo = {
        _cache_key(e, args.model): e
        for cases in groups.values() for e in cases
        if _cache_key(e, args.model) not in cache
    }
    print(f"[{mode}] {len(files)} file(s), {n_cases} cases; {n_cases - len(todo)} cached, "
          f"{len(todo)} to request from {args.model}")

    failed = 0
    if todo:
        client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        with ThreadPoolExecutor(max_workers=args.max_workers) as pool:
            futures = {pool.submit(request_edits, client, e, args.model): k for k, e in todo.items()}
            for fut in tqdm(as_completed(futures), total=len(futures), desc="Checking spelling"):
                key = futures[fut]
                try:
                    edits = fut.result()
                except Exception as exc:
                    failed += 1
                    print(f"\n  FAILED question_id={todo[key]['question_id']}: {exc}")
                    continue
                with cache_lock:
                    cache[key] = edits
                    _save_json(cache_path, cache)  # save as we go: an interrupted run loses nothing

    # ── Apply ────────────────────────────────────────────────────────────────
    total_changed = total_rejected = 0
    full_log = _load_json(os.path.join(log_dir, "spelling_edits_log.json"), {})
    # In --output-dir mode a partial folder would look finished, so write nothing
    # until every case has a reply (they're cached; a re-run only retries the rest).
    if args.output_dir and failed and not args.dry_run:
        raise SystemExit(f"{failed} request(s) failed -- nothing written to {args.output_dir}; re-run to retry them")
    for path, cases in groups.items():
        changed = 0
        for entry in cases:
            edits = cache.get(_cache_key(entry, args.model))
            if not edits:
                continue
            corrected, log = apply_edits(entry, edits)
            _print_log(path, entry, log)
            total_rejected += sum(not item["accepted"] for item in log)
            if corrected["question"] != entry["question"] or corrected["answer_options"] != entry["answer_options"]:
                changed += 1
                if not args.dry_run:
                    full_log[entry["question_id"]] = {
                        "file": os.path.relpath(path), "case_index": entry.get("case_index"),
                        "question_before": entry["question"], "answer_options_before": entry["answer_options"],
                        "edits": log,
                    }
                    entry["question"] = corrected["question"]
                    entry["answer_options"] = corrected["answer_options"]

        if args.output_dir and not args.dry_run:
            out = os.path.join(args.output_dir, os.path.relpath(path, args.input_dir))
            os.makedirs(os.path.dirname(out), exist_ok=True)
            _save_json(out, cases)  # every file, changed or not: the stage folder must be complete
        elif not args.dry_run and changed > 0:
            if backup_dir:
                backup_path = os.path.join(backup_dir, os.path.relpath(path))
                os.makedirs(os.path.dirname(backup_path), exist_ok=True)
                if not os.path.exists(backup_path):  # never overwrite the true original
                    shutil.copy2(path, backup_path)
            _save_json(path, cases)
        total_changed += changed

    if not args.dry_run and total_changed:
        _save_json(os.path.join(log_dir, "spelling_edits_log.json"), full_log)

    verb = "would be modified" if args.dry_run else "modified"
    print(f"\nDone. {total_changed} question(s) {verb} across {len(files)} file(s); "
          f"{total_rejected} edit(s) rejected by the guards.")
    if failed:
        print(f"  {failed} request(s) failed — re-run to retry them (successful replies are cached).")
    if not args.dry_run and backup_dir and total_changed > 0:
        print(f"Backups written to: {backup_dir}")


if __name__ == "__main__":
    main()
