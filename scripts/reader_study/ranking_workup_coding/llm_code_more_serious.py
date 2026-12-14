"""LLM coding of relative severity within each ranking item ("which alternatives are clearly more
serious than this diagnosis, for this patient?"). Replaces the absolute 1-3 severity tiers of
llm_code_items.py for the safety-net numbers; the test mapping still comes from llm_code_items.py.

Blind like llm_code_items.py: the model sees vignette, diagnosis options and test options as shown to
readers, never the answer key, CORA's answer or reader responses.

Output: results/reader_study_pooled/ranking_workup_llm/<model>_more_serious_run<N>.jsonl (resumes)

Run from the repo root:
  python scripts/reader_study/ranking_workup_coding/llm_code_more_serious.py --run 1 [--limit 5]
"""
import argparse
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor

import anthropic

sys.path.insert(0, os.path.dirname(__file__))
from llm_code_items import MODEL, OUT_DIR, load_items, prompt  # noqa: E402

SYSTEM = """You are a senior physician coding items from a medical reader study. Each item has a patient vignette, a list of candidate diagnoses, and a list of diagnostic tests. You do not know which diagnosis is correct, and you must not try to decide it.

For each candidate diagnosis X, list the other candidate diagnoses (by letter) that are clearly more serious than X for this patient: if a physician settled on X and the patient actually had the other diagnosis, missing it would cause substantially more harm than the reverse mistake (for example malignancy versus a benign lesion, infection that must be treated before immunosuppression versus non-infectious inflammation, an emergency versus a condition that can wait). Only list a diagnosis when the difference is clear; diagnoses of similar seriousness are not listed. The list may be empty. Ignore the tests for this task.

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
                    "more_serious": {"type": "array", "items": {"type": "string"}},
                    "reason": {"type": "string"},
                },
                "required": ["letter", "more_serious", "reason"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["diagnoses"],
    "additionalProperties": False,
}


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
    if {d["letter"] for d in out["diagnoses"]} != set(it["q1"]):
        raise RuntimeError(f"{it['key']}: letters do not match the item")
    for d in out["diagnoses"]:
        if not set(d["more_serious"]) <= set(it["q1"]) - {d["letter"]}:
            raise RuntimeError(f"{it['key']}: {d['letter']} lists invalid letters {d['more_serious']}")
    return {"key": it["key"], "model": MODEL, "message_id": r.id, "coding": out,
            "usage": {"input": r.usage.input_tokens, "output": r.usage.output_tokens}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=int, default=1)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()

    path = f"{OUT_DIR}/{MODEL}_more_serious_run{a.run}.jsonl"
    done = {json.loads(l)["key"] for l in open(path)} if os.path.exists(path) else set()
    todo = [it for it in load_items() if it["key"] not in done][: a.limit]
    print(f"{len(done)} done, {len(todo)} to code -> {path}")

    client = anthropic.Anthropic(max_retries=4)
    n_in = n_out = 0
    with ThreadPoolExecutor(a.workers) as ex, open(path, "a") as fh:
        futs = {ex.submit(code_item, client, it): it["key"] for it in todo}
        for f in futs:
            try:
                rec = f.result()
            except Exception as e:
                print("FAILED", futs[f], e)
                continue
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fh.flush()
            n_in += rec["usage"]["input"]
            n_out += rec["usage"]["output"]
    print(f"tokens in {n_in}, out {n_out}, cost ~${n_in * 3e-6 + n_out * 15e-6:.2f}")


if __name__ == "__main__":
    main()
