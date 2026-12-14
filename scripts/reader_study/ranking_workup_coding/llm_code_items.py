"""LLM coding of ranking-arm items for the Q2 work-up analysis (reproducible replacement for the
hand / keyword coding in cr_map.py, sev.py and the MedQA investigations_by_option mapping).

For each of the 99 ranking items a reader answered, the model sees the vignette, the Q1 diagnosis
options and the Q2 test options exactly as shown to readers (reader_studies/<sp>/ranking/3_highlighted).
It does NOT see the answer key, CORA's answer, or any reader response. It returns:
  - severity tier per diagnosis (1 benign/self-limited, 2 significant, 3 can't-miss)
  - for each test: the diagnosis letters the test would detect or confirm if present

Counts are computed from this coding by compute_workup_numbers.py.

Output: results/reader_study_pooled/ranking_workup_llm/<model>_run<N>.jsonl (one line per item,
        raw model JSON + usage). Items already in the file are skipped, so the script resumes.

Run from the repo root:
  python scripts/reader_study/ranking_workup_coding/llm_code_items.py --run 1 [--limit 5]
"""
import argparse
import ast
import glob
import json
import os
import re
from concurrent.futures import ThreadPoolExecutor

import anthropic
import pandas as pd
from dotenv import load_dotenv

load_dotenv()

MODEL = "claude-sonnet-4-6"
DECISIONS = "results/reader_study_pooled/ranking_workup_decisions.csv"
OUT_DIR = "results/reader_study_pooled/ranking_workup_llm"
SPECIALTIES = ["urology", "gastroenterology", "ophthalmology"]

SYSTEM = """You are a senior physician coding items from a medical reader study. Each item has a patient vignette, a list of candidate diagnoses, and a list of diagnostic tests. You do not know which diagnosis is correct, and you must not try to decide it. Judge each diagnosis and each test on its own, for this patient.

1. Severity of each candidate diagnosis, if it were the true diagnosis in this patient:
   3 = can't-miss: malignancy, or a condition that threatens life, sight or an organ, or that causes serious harm if diagnosis or treatment is delayed (e.g. infection that must be treated before any immunosuppression, myocardial infarction, torsion, angle closure).
   2 = significant: needs specific diagnosis and treatment, but delay is unlikely to cause serious harm.
   1 = benign or self-limited: harmless, functional, physiological, or resolves on its own.

2. For each test, list the candidate diagnoses (by letter) that this test would detect or confirm in this patient if that diagnosis were present, meaning a typical result of the test would establish the diagnosis or strongly support it. Do not list a diagnosis only because the test would make it less likely, or only because the test is part of a general work-up. A test may check several diagnoses, or none of the listed ones (use an empty list).

Give a short reason for each judgement."""

SCHEMA = {
    "type": "object",
    "properties": {
        "diagnoses": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "letter": {"type": "string"},
                    "severity": {"type": "integer", "enum": [1, 2, 3]},
                    "reason": {"type": "string"},
                },
                "required": ["letter", "severity", "reason"],
                "additionalProperties": False,
            },
        },
        "tests": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "letter": {"type": "string"},
                    "checks": {"type": "array", "items": {"type": "string"}},
                    "reason": {"type": "string"},
                },
                "required": ["letter", "checks", "reason"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["diagnoses", "tests"],
    "additionalProperties": False,
}

LEAD_IN = re.compile(r"\n*\s*Rank the diagnoses from most to least likely\.?\s*$")


def _parse(x):
    return ast.literal_eval(x) if isinstance(x, str) else x


def load_items():
    """Items as shown to readers, restricted to those in the decision file."""
    items = {}
    for sp in SPECIALTIES:
        for f in sorted(glob.glob(f"reader_studies/{sp}/ranking/3_highlighted/group_*/*.json")):
            for it in json.load(open(f)):
                inv = _parse(it["investigation"])
                items[f"{sp}:{it['question_id']}"] = {
                    "key": f"{sp}:{it['question_id']}",
                    "vignette": LEAD_IN.sub("", it["question"]).strip(),
                    "q1": _parse(it["answer_options"]),
                    "q2": inv["options"],
                }
    used = set(pd.read_csv(DECISIONS).question_id)
    missing = used - set(items)
    assert not missing, f"decision items not found in 3_highlighted: {missing}"
    return [items[k] for k in sorted(used)]


def prompt(it):
    dx = "\n".join(f"{k}. {v}" for k, v in sorted(it["q1"].items()))
    tests = "\n".join(f"{k}. {v}" for k, v in sorted(it["q2"].items()))
    return (f"<vignette>\n{it['vignette']}\n</vignette>\n\n"
            f"<candidate_diagnoses>\n{dx}\n</candidate_diagnoses>\n\n"
            f"<tests>\n{tests}\n</tests>\n\n"
            "Code every candidate diagnosis and every test.")


def code_item(client, it):
    with client.messages.stream(
        model=MODEL,
        max_tokens=64000,
        thinking={"type": "adaptive"},
        system=SYSTEM,
        messages=[{"role": "user", "content": prompt(it)}],
        output_config={"format": {"type": "json_schema", "schema": SCHEMA}},
    ) as stream:
        r = stream.get_final_message()
    if r.stop_reason != "end_turn":
        raise RuntimeError(f"{it['key']}: stop_reason {r.stop_reason}")
    out = json.loads(next(b.text for b in r.content if b.type == "text"))
    dx = {d["letter"] for d in out["diagnoses"]}
    ts = {t["letter"] for t in out["tests"]}
    if dx != set(it["q1"]) or ts != set(it["q2"]):
        raise RuntimeError(f"{it['key']}: letters do not match the item")
    for t in out["tests"]:
        if not set(t["checks"]) <= set(it["q1"]):
            raise RuntimeError(f"{it['key']}: test {t['letter']} checks unknown letters {t['checks']}")
    return {"key": it["key"], "model": MODEL, "message_id": r.id, "coding": out,
            "usage": {"input": r.usage.input_tokens, "output": r.usage.output_tokens}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=int, default=1)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)
    path = f"{OUT_DIR}/{MODEL}_run{a.run}.jsonl"
    done = set()
    if os.path.exists(path):
        done = {json.loads(l)["key"] for l in open(path)}
    todo = [it for it in load_items() if it["key"] not in done][: a.limit]
    print(f"{len(done)} done, {len(todo)} to code -> {path}")

    client = anthropic.Anthropic(max_retries=4)
    n_in = n_out = 0
    with ThreadPoolExecutor(a.workers) as ex, open(path, "a") as fh:
        futs = {ex.submit(code_item, client, it): it["key"] for it in todo}
        for f in futs:
            try:
                rec = f.result()
            except Exception as e:  # keep going; rerun to retry failures
                print("FAILED", futs[f], e)
                continue
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fh.flush()
            n_in += rec["usage"]["input"]
            n_out += rec["usage"]["output"]
    print(f"tokens in {n_in}, out {n_out}, cost ~${n_in * 3e-6 + n_out * 15e-6:.2f}")


if __name__ == "__main__":
    main()
