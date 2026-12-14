"""
LLM rating of the citations physicians rated in the MCQ reader study (Reviewer 3, comment 10).

One call per cited source. The LLM gets what the physician saw at the rating step:
the case question, the answer options, CORA's chosen answer and ONE cited text,
with the same instruction physicians got on the form (07_create_jotform_survey.py):
"Does the above cited text contain information that supports the LLM's answer?",
rated regardless of whether the answer is correct. The answer key is not shown.

Steps:
    python scripts/reader_study/llm_citation_judge.py build
    python scripts/reader_study/llm_citation_judge.py pilot --n 20      # synchronous, a few cents
    python scripts/reader_study/llm_citation_judge.py submit            # Message Batches (50% price)
    python scripts/reader_study/llm_citation_judge.py collect           # poll + write ratings CSV
    add --examples to pilot/submit/collect to give the judge the worked example from the
    tutorial video of the citation's own specialty (llm_citation_judge_examples.json).

Outputs in results/reader_study_pooled/llm_citation_judge/:
    inputs.jsonl          one record per rated citation (specialty, question_id, document_id, ...)
    batch_id.txt          id of the submitted batch
    ratings_<model>[_examples].csv   LLM rating per citation (resumable: rated ids are skipped)
    (ratings_<model>_noexamples.csv = first run, prompt without the tutorial examples)
"""

import argparse
import ast
import glob
import json
import os
import re
import time

import anthropic
import pandas as pd
from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
from anthropic.types.messages.batch_create_params import Request
from dotenv import load_dotenv

OUT_DIR = "results/reader_study_pooled/llm_citation_judge"
INPUTS = f"{OUT_DIR}/inputs.jsonl"
EXAMPLES = "scripts/reader_study/llm_citation_judge_examples.json"
USE_EXAMPLES = False   # set by --examples

MATERIALS = {
    "dermatology": "reader_studies/dermatology/materials/en/group_*/group_*.json",
    "urology": "reader_studies/urology/mcq/3_highlighted/group_*/group_*.json",
    "gastroenterology": "reader_studies/gastroenterology/mcq/3_highlighted/group_*/group_*.json",
    "ophthalmology": "reader_studies/ophthalmology/mcq/3_highlighted/group_*/group_*.json",
}
RATINGS = {
    "dermatology": "results/dermatology/reader_study/source_ratings.csv",
    "urology": "results/urology/reader_study/mcq/urology_mcq_source_ratings.csv",
    "gastroenterology": "results/gastroenterology/reader_study/mcq/gastroenterology_mcq_source_ratings.csv",
    "ophthalmology": "results/ophthalmology/reader_study/mcq/ophthalmology_mcq_source_ratings.csv",
}

MODEL = "claude-opus-5-5"
EFFORT = "low"
MAX_TOKENS = 4000
LABELS = ["Supports", "Does not support"]

SYSTEM_PROMPT = """\
You are a medical specialist rating the evidence cited by an AI system.

You will see a multiple-choice clinical question, the answer chosen by the AI \
system, and one text that the AI system cited for its answer.

Question to answer: Does the cited text contain information that supports the AI's answer?

Rate how well the cited text supports the AI's answer, regardless of whether you \
believe that answer is correct. An AI answer may be incorrect yet still be \
supported by the cited text, or correct yet not supported by the cited text.

Respond with ONLY a JSON object, no other text:
{"rating": "Supports" | "Does not support", "explanation": "<one sentence>"}"""


EXAMPLE_INTRO = """

Before rating, the physicians in this study watched a training video that worked \
through the example below. Rate the same way. (The training calls the AI system \
"the LLM".)

=== WORKED EXAMPLE FROM THE TRAINING ===
"""


def tag() -> str:
    return f"{MODEL}_examples" if USE_EXAMPLES else MODEL


def batch_id_path() -> str:
    return f"{OUT_DIR}/batch_id_{tag()}.txt"


def clean(text: str) -> str:
    """Drop the reading-aid markup (highlights, bold); keep tables as HTML."""
    return re.sub(r"</?(mark|strong)\b[^>]*>", "", str(text))


def custom_id(r: dict) -> str:
    return f"{r['specialty'][:5]}-{r['question_id']}-{r['document_id']}"


def build():
    os.makedirs(OUT_DIR, exist_ok=True)
    mats = {}
    for sp, pattern in MATERIALS.items():
        for path in sorted(glob.glob(pattern)):
            for x in json.load(open(path)):
                us = x["used_sources"]
                us = ast.literal_eval(us) if isinstance(us, str) else us
                opts = x["answer_options"]
                opts = ast.literal_eval(opts) if isinstance(opts, str) else opts
                for u in us:
                    mats[(sp, str(x["question_id"]), int(u["document_id"]))] = dict(
                        question=clean(x["question"]), options=opts,
                        llm_answer=str(x["llm_chosen_answer"]).strip().upper()[:1],
                        source_text=clean(u["text"]))
    recs = []
    for sp, path in RATINGS.items():
        s = pd.read_csv(path)
        for (qid, doc, pos), d in s.groupby(["question_id", "document_id", "source_position"]):
            m = mats[(sp, str(qid), int(doc))]
            assert m["llm_answer"] == str(d["llm_answer"].iloc[0]).strip().upper()[:1]
            r = dict(specialty=sp, question_id=str(qid), document_id=int(doc),
                     source_position=int(pos), llm_is_correct=bool(d["llm_is_correct"].iloc[0]),
                     n_raters=len(d), n_support=int(d["supports_llm"].sum()), **m)
            r["custom_id"] = custom_id(r)
            recs.append(r)
    ids = [r["custom_id"] for r in recs]
    assert len(ids) == len(set(ids)), "custom_id not unique"
    with open(INPUTS, "w") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")
    print(f"wrote {INPUTS}: {len(recs)} citations",
          pd.Series([r["specialty"] for r in recs]).value_counts().to_dict())


def user_prompt(r: dict) -> str:
    opts = "\n".join(f"{k}. {v}" for k, v in r["options"].items())
    ans = f"{r['llm_answer']}. {r['options'].get(r['llm_answer'], '')}"
    return (f"QUESTION:\n{r['question']}\n\nANSWER OPTIONS:\n{opts}\n\n"
            f"AI SYSTEM'S ANSWER: {ans}\n\nCITED TEXT:\n{r['source_text']}")


_SYSTEM_CACHE: dict = {}


def system_prompt(specialty: str) -> str:
    """Base instruction; with --examples, plus the specialty's tutorial example."""
    if not USE_EXAMPLES:
        return SYSTEM_PROMPT
    if specialty not in _SYSTEM_CACHE:
        ex = json.load(open(EXAMPLES))[specialty]
        x = next(x for x in json.load(open(ex["materials"]))
                 if str(x["question_id"]) == ex["question_id"])
        us = x["used_sources"]
        us = {int(u["document_id"]): clean(u["text"])
              for u in (ast.literal_eval(us) if isinstance(us, str) else us)}
        opts = x["answer_options"]
        opts = ast.literal_eval(opts) if isinstance(opts, str) else opts
        case = dict(question=clean(x["question"]), options=opts,
                    llm_answer=str(x["llm_chosen_answer"]).strip().upper()[:1], source_text="")
        parts = [user_prompt(case).rsplit("\n\nCITED TEXT:", 1)[0]]
        for i, src in enumerate(ex["sources"], 1):
            parts.append(f"--- Cited text {i} ---\n{us[src['document_id']]}\n\n"
                         f"Rating: {src['rating']}\nWhy: {src['rationale']}")
        text = SYSTEM_PROMPT + EXAMPLE_INTRO + "\n\n".join(parts) + "\n=== END OF WORKED EXAMPLE ==="
        if ex.get("extra_guidance"):
            text += "\n\nGuidance from the training: " + ex["extra_guidance"]
        _SYSTEM_CACHE[specialty] = text
    return _SYSTEM_CACHE[specialty]


def params(r: dict) -> dict:
    return dict(model=MODEL, max_tokens=MAX_TOKENS, output_config={"effort": EFFORT},
                system=[{"type": "text", "text": system_prompt(r["specialty"]),
                         "cache_control": {"type": "ephemeral"}}],
                messages=[{"role": "user", "content": user_prompt(r)}])


def parse(text: str) -> tuple[str, str]:
    m = re.search(r"\{.*\}", text, flags=re.S)
    try:
        d = json.loads(m.group(0))
        raw = str(d.get("rating", "")).strip().rstrip(".")
        label = next((l for l in LABELS if l.lower() == raw.lower()), raw)
        return label, d.get("explanation", "")
    except Exception:
        return "", text


def load_inputs() -> list[dict]:
    return [json.loads(l) for l in open(INPUTS)]


def row(r: dict, msg) -> dict:
    text = "".join(b.text for b in msg.content if b.type == "text")
    label, expl = parse(text)
    keep = ["custom_id", "specialty", "question_id", "document_id", "source_position",
            "llm_is_correct", "n_raters", "n_support"]
    return {**{k: r[k] for k in keep}, "llm_rating": label, "llm_explanation": expl,
            "stop_reason": msg.stop_reason, "input_tokens": msg.usage.input_tokens,
            "output_tokens": msg.usage.output_tokens,
            "cache_read": getattr(msg.usage, "cache_read_input_tokens", 0) or 0,
            "cache_write": getattr(msg.usage, "cache_creation_input_tokens", 0) or 0,
            "model": MODEL, "effort": EFFORT, "examples": USE_EXAMPLES,
            "raw": text}


def pilot(n: int, seed: int):
    client = anthropic.Anthropic()
    out = f"{OUT_DIR}/ratings_pilot_{tag()}.csv"
    sample = pd.concat([d.sample(min(len(d), max(1, n // 4)), random_state=seed)
                        for _, d in pd.DataFrame(load_inputs()).groupby("specialty")])
    rows = []
    for r in sample.to_dict("records"):
        msg = client.messages.create(**params(r))
        rows.append(row(r, msg))
        print(r["custom_id"], rows[-1]["llm_rating"], f"phys {r['n_support']}/{r['n_raters']}",
              rows[-1]["input_tokens"], rows[-1]["output_tokens"])
    df = pd.DataFrame(rows)
    df.to_csv(out, index=False)
    cost = (df.input_tokens.sum() * 4e-6 + df.cache_write.sum() * 5e-6
            + df.cache_read.sum() * 0.2e-6 + df.output_tokens.sum() * 20e-6)
    print(f"wrote {out}; {len(df)} calls, ${cost:.3f} at list price;"
          f" mean in {df.input_tokens.mean():.0f} (+cache read {df.cache_read.mean():.0f},"
          f" write {df.cache_write.mean():.0f}) / out {df.output_tokens.mean():.0f} tokens;"
          f" unparsed {(~df.llm_rating.isin(LABELS)).sum()}")


def submit():
    if os.path.exists(batch_id_path()):
        raise SystemExit(f"{batch_id_path()} exists; run collect, or delete it to resubmit")
    out = f"{OUT_DIR}/ratings_{tag()}.csv"
    done = set(pd.read_csv(out)["custom_id"]) if os.path.exists(out) else set()
    todo = [r for r in load_inputs() if r["custom_id"] not in done]
    client = anthropic.Anthropic()
    batch = client.messages.batches.create(requests=[
        Request(custom_id=r["custom_id"], params=MessageCreateParamsNonStreaming(**params(r)))
        for r in todo])
    open(batch_id_path(), "w").write(batch.id)
    print(f"submitted {len(todo)} requests as batch {batch.id}")


def collect(poll: int):
    client = anthropic.Anthropic()
    bid = open(batch_id_path()).read().strip()
    while True:
        b = client.messages.batches.retrieve(bid)
        print(time.strftime("%H:%M:%S"), b.processing_status, b.request_counts, flush=True)
        if b.processing_status == "ended":
            break
        time.sleep(poll)
    by_id = {r["custom_id"]: r for r in load_inputs()}
    out = f"{OUT_DIR}/ratings_{tag()}.csv"
    rows, failed = [], []
    for res in client.messages.batches.results(bid):
        if res.result.type == "succeeded":
            rows.append(row(by_id[res.custom_id], res.result.message))
        else:
            failed.append((res.custom_id, res.result.type))
    df = pd.DataFrame(rows)
    if os.path.exists(out):
        df = pd.concat([pd.read_csv(out), df]).drop_duplicates("custom_id", keep="last")
    df.to_csv(out, index=False)
    print(f"wrote {out}: {len(df)} rated; failed this batch: {len(failed)} {failed[:5]};"
          f" unparsed {(~df.llm_rating.isin(LABELS)).sum()}")
    os.rename(batch_id_path(), batch_id_path().replace(".txt", ".done.txt"))
    if failed:
        print("re-run submit to retry failed ids")


if __name__ == "__main__":
    load_dotenv()
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["build", "pilot", "submit", "collect"])
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--poll", type=int, default=120)
    ap.add_argument("--examples", action="store_true")
    a = ap.parse_args()
    USE_EXAMPLES = a.examples
    {"build": build, "pilot": lambda: pilot(a.n, a.seed), "submit": submit,
     "collect": lambda: collect(a.poll)}[a.step]()
