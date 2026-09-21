"""
Fix spelling mistakes in reader study question stems and answer options using GPT-5.
Writes corrected files in-place; originals are backed up to reader_studies/dermatology/backups/manifests/.
"""

import json
import os
import shutil
import argparse
import glob
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

SYSTEM_PROMPT = (
    "You are a medical editor. Fix spelling and grammatical mistakes in the given "
    "question stem and answer options. Rules:\n"
    "- Correct spelling and grammar errors only\n"
    "- Do NOT change medical terminology, drug names, or clinical facts\n"
    "- Do NOT rephrase or restructure sentences beyond fixing errors\n"
    "- Do NOT change the meaning or correct/incorrect status of any answer option\n"
    "- Return ONLY a JSON object with keys 'question' and 'answer_options'"
)

USER_TEMPLATE = """\
Question: {question}
Answer options: {answer_options}

Return ONLY valid JSON in this exact format:
{{
  "question": "<corrected question stem>",
  "answer_options": {{"A": "<corrected>", "B": "<corrected>", "C": "<corrected>", "D": "<corrected>"}}
}}"""


def fix_question(client: OpenAI, entry: dict) -> dict:
    prompt = USER_TEMPLATE.format(
        question=entry["question"],
        answer_options=json.dumps(entry["answer_options"]),
    )
    response = client.chat.completions.create(
        model="gpt-5",
        reasoning_effort="low",
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
    )
    raw = response.choices[0].message.content.strip()
    # Strip markdown code fences if present
    if raw.startswith("```"):
        raw = raw.split("```")[1]
        if raw.startswith("json"):
            raw = raw[4:]
    corrected = json.loads(raw)
    return corrected


def process_file(client: OpenAI, path: str, dry_run: bool, backup_dir: str | None) -> int:
    with open(path) as f:
        data = json.load(f)

    changed = 0
    for entry in data:
        original_q = entry["question"]
        original_opts = dict(entry["answer_options"])

        corrected = fix_question(client, entry)

        q_changed = corrected["question"] != original_q
        opts_changed = corrected["answer_options"] != original_opts

        if q_changed or opts_changed:
            changed += 1
            if dry_run:
                print(f"\n[{path}] question_id={entry['question_id']}")
                if q_changed:
                    print(f"  Q before: {original_q}")
                    print(f"  Q after:  {corrected['question']}")
                if opts_changed:
                    for k in original_opts:
                        before = original_opts[k]
                        after = corrected["answer_options"].get(k, before)
                        if before != after:
                            print(f"  {k} before: {before}")
                            print(f"  {k} after:  {after}")
            else:
                entry["question"] = corrected["question"]
                entry["answer_options"] = corrected["answer_options"]
                print(f"\n[{path}] question_id={entry['question_id']}")
                if q_changed:
                    print(f"  Q before: {original_q}")
                    print(f"  Q after:  {corrected['question']}")
                if opts_changed:
                    for k in original_opts:
                        before = original_opts[k]
                        after = corrected["answer_options"].get(k, before)
                        if before != after:
                            print(f"  {k} before: {before}")
                            print(f"  {k} after:  {after}")

    if not dry_run and changed > 0:
        if backup_dir:
            rel = os.path.relpath(path)
            backup_path = os.path.join(backup_dir, rel)
            os.makedirs(os.path.dirname(backup_path), exist_ok=True)
            shutil.copy2(path, backup_path)
        with open(path, "w") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        f.write("\n")

    return changed


INPUT_DIR = "./reader_studies/dermatology/manifests"
BACKUP_DIR = "./reader_studies/dermatology/backups/manifests"
GROUP = "group_01"  # e.g. "group_01", or None to process all groups


def main():
    parser = argparse.ArgumentParser(description="Fix spelling in reader study JSON files")
    parser.add_argument(
        "--input-dir", default=INPUT_DIR,
        help=f"Root directory containing group_XX/ subdirs (default: {INPUT_DIR})",
    )
    parser.add_argument(
        "--backup-dir", default=BACKUP_DIR,
        help="Directory to write backups before editing (default: ./reader_studies/dermatology/backups/manifests)",
    )
    parser.add_argument(
        "--no-backup", action="store_true",
        help="Skip backup (not recommended)",
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Print proposed changes without writing any files",
    )
    parser.add_argument(
        "--group", type=str, default=GROUP,
        help="Process a single group only, e.g. --group group_01",
    )
    args = parser.parse_args()

    client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

    pattern = (
        os.path.join(args.input_dir, args.group, f"{args.group}.json")
        if args.group
        else os.path.join(args.input_dir, "group_*", "group_*.json")
    )
    files = sorted(glob.glob(pattern))
    if not files:
        print(f"No files found matching: {pattern}")
        return

    backup_dir = None if args.no_backup or args.dry_run else args.backup_dir
    mode = "DRY RUN" if args.dry_run else "LIVE"
    print(f"[{mode}] Processing {len(files)} file(s)...")

    total_changed = 0
    for path in files:
        print(f"  {path} ...", end=" ", flush=True)
        changed = process_file(client, path, args.dry_run, backup_dir)
        print(f"{changed} change(s)")
        total_changed += changed

    print(f"\nDone. {total_changed} question(s) modified across {len(files)} file(s).")
    if not args.dry_run and backup_dir and total_changed > 0:
        print(f"Backups written to: {backup_dir}")


if __name__ == "__main__":
    main()
