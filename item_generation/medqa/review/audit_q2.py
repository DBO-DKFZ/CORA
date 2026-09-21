"""Audit v2 -- graded against the question the reader is actually asked.

v1 asked "does the keyed answer ESTABLISH the diagnosis, and does any distractor
also establish it". But the item asks "which is the most appropriate NEXT
investigation". Several tests can establish HCC; far fewer are the right next
step. So v1's 27% and 37% were graded against the wrong standard.

v2 separates two things v1 conflated:
  - clinical multiplicity (several tests could work) -- normal, not a defect
  - real defects (wrong next step, duplicate options, a treatment)

Same 30 items as v1 (same seed) so the numbers are comparable.
"""
import argparse
import json
import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from item_generation.pubmed_cases.generate_diagnosis_items import make_client, call_llm, _parse_json

DEFAULT_INPUT = "Data/medqa/gastroenterology/generated/paired_items_full.jsonl"
DEFAULT_OUTPUT = "Data/medqa/gastroenterology/review/q2_audit.jsonl"
JUDGE_MODEL, JUDGE_PROVIDER = "claude-sonnet-4-6", "anthropic"

JUDGE_SYSTEM = """You are a consultant gastroenterologist auditing one multiple-choice item from a physician reader study.

You are given a clinical vignette, the ESTABLISHED diagnosis, and a question asking for the most appropriate NEXT INVESTIGATION, with its intended answer marked. Treat the diagnosis as given fact. Judge the QUESTION.

Grade against the question as asked -- "what is the most appropriate next investigation for this patient" -- and NOT against "which test could ultimately confirm the diagnosis". Those differ. Several tests can usually confirm a diagnosis; far fewer are the right next step. A test being CAPABLE of establishing the diagnosis is normal and is NOT a defect.

Report:

- key_is_reasonable_next: true if the marked answer is a defensible next investigation for this patient at this point in the workup.
- key_is_best_next: true if the marked answer is the single most appropriate next step. False only if another listed option is CLEARLY better first-line practice.
- distractor_equally_appropriate: true only if some unmarked option is EQUALLY defensible as the next step, such that a competent gastroenterologist could reasonably choose it over the marked answer. Do NOT set this true merely because a distractor could also eventually establish the diagnosis.
- duplicate_options: true if two options are effectively the SAME test worded differently (for example "hepatic Doppler ultrasound" and "right upper quadrant ultrasound with Doppler").
- key_is_investigation: true if the marked answer is a test or procedure. FALSE if it is a treatment or management step.
- distractors_plausible: true if the unmarked options are investigations a gastroenterologist might genuinely consider here. False only if they are so irrelevant the answer needs no clinical reasoning.
- note: one short sentence naming anything wrong, or "ok".

Return a JSON object in the following format with no markdown or surrounding text:
{
  "key_is_reasonable_next": true,
  "key_is_best_next": true,
  "distractor_equally_appropriate": false,
  "duplicate_options": false,
  "key_is_investigation": true,
  "distractors_plausible": true,
  "note": "ok"
}"""

BOOLS = ("key_is_reasonable_next", "key_is_best_next", "distractor_equally_appropriate",
         "duplicate_options", "key_is_investigation", "distractors_plausible")

ap = argparse.ArgumentParser()
ap.add_argument("--input", default=DEFAULT_INPUT)
ap.add_argument("--output", default=DEFAULT_OUTPUT)
ap.add_argument("--n", type=int, default=30, help="0 audits every kept item")
ap.add_argument("--seed", type=int, default=20260919)
args = ap.parse_args()

rows = [json.loads(l) for l in open(args.input)]
kept = [r for r in rows if r["pair_kept"]]
N = len(kept) if args.n == 0 else min(args.n, len(kept))
sample = kept if args.n == 0 else random.Random(args.seed).sample(kept, N)
client = make_client(JUDGE_PROVIDER)


def judge(r):
    ix = r["investigation_item"]
    key = ix["correct_choice"]
    opts = "\n".join(f"{k}. {v}" + ("   <-- MARKED CORRECT" if k == key else "")
                     for k, v in ix["options"].items())
    user = (f"ESTABLISHED DIAGNOSIS: {r['diagnosis_item']['correct_answer_text']}\n\n"
            f"CLINICAL VIGNETTE:\n{r['vignette']}\n\n"
            f"QUESTION: {ix['lead_in']}\nOPTIONS:\n{opts}")
    for _ in range(3):
        try:
            raw = call_llm(client, JUDGE_MODEL, JUDGE_PROVIDER, JUDGE_SYSTEM, user,
                           max_tokens=700, temperature=0)
            v = _parse_json(raw)
        except Exception:
            continue
        if isinstance(v, dict) and all(isinstance(v.get(b), bool) for b in BOOLS):
            return r, v
    return r, None


with ThreadPoolExecutor(max_workers=6) as pool:
    results = list(pool.map(judge, sample))
ok = [(r, v) for r, v in results if v]
out = Path(args.output)
out.parent.mkdir(parents=True, exist_ok=True)
with out.open("w", encoding="utf-8") as fh:
    for r, v in results:
        fh.write(json.dumps({
            "source_question_id": r["source_question_id"],
            "diagnosis": r["diagnosis_item"]["correct_answer_text"],
            "q2_keyed_answer": r["investigation_item"]["correct_answer_text"],
            "q2_options": r["investigation_item"]["options"],
            "judge_model": JUDGE_MODEL,
            "verdict": v,
        }, ensure_ascii=False) + "\n")
print(f"audited {len(ok)}/{N}  (judge {JUDGE_MODEL})")
print(f"per-item verdicts -> {out}\n")

REAL = {
    "keyed answer not even a reasonable next step": lambda v: not v["key_is_reasonable_next"],
    "keyed answer is a TREATMENT":                  lambda v: not v["key_is_investigation"],
    "two options are the SAME test":                lambda v: v["duplicate_options"],
    "distractors implausible (ceiling risk)":       lambda v: not v["distractors_plausible"],
}
SOFT = {
    "another option is clearly better first-line":  lambda v: not v["key_is_best_next"],
    "a distractor is EQUALLY appropriate":          lambda v: v["distractor_equally_appropriate"],
}
print("REAL DEFECTS (item is broken regardless of scoring)")
for k, f in REAL.items():
    n = sum(1 for _, v in ok if f(v)); print(f"  {k:<46} {n:>3}  {100*n/len(ok):>4.0f}%")
print("\nSCORING-SENSITIVE (fine if Q2 is ranked; matters if exact-match)")
for k, f in SOFT.items():
    n = sum(1 for _, v in ok if f(v)); print(f"  {k:<46} {n:>3}  {100*n/len(ok):>4.0f}%")

clean_real = [(r, v) for r, v in ok if not any(f(v) for f in REAL.values())]
clean_all = [(r, v) for r, v in ok if not any(f(v) for f in list(REAL.values()) + list(SOFT.values()))]
print(f"\nfree of REAL defects : {len(clean_real)}/{len(ok)} ({100*len(clean_real)/len(ok):.0f}%)")
print(f"clean on everything  : {len(clean_all)}/{len(ok)} ({100*len(clean_all)/len(ok):.0f}%)")

print("\n--- items with REAL defects ---")
for r, v in ok:
    hits = [k for k, f in REAL.items() if f(v)]
    if hits:
        print(f"\n{r['source_question_id']} | dx: {r['diagnosis_item']['correct_answer_text'][:50]}")
        print(f"   keyed: {r['investigation_item']['correct_answer_text'][:70]!r}")
        print(f"   {hits}\n   note: {v.get('note')}")
