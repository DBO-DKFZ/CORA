"""Biomni head-to-head pilot on DermCaseQA (reviewer 3): sample questions, run each in its own
process, then audit the logs for leakage of the source case report.

Sample = N questions (seed 42) from the 437 retrieval-sufficient DermCaseQA items, i.e. the same
set CORA and the Llama 4 baseline were scored on. Backbone = local Llama 4 Scout (port 9500).

    $BIOMNI_DIR/.venv/bin/python scripts/biomni/run_biomni_pilot.py --n 50

BIOMNI_DIR = folder with the Biomni install, its .venv and data/ (default ~/biomni_pilot).
"""
import argparse
import json
import os
import random
import re
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/dermatology/biomni_pilot"  # overridden by --out-dir
BIOMNI_DIR = Path(os.environ.get("BIOMNI_DIR", "~/biomni_pilot")).expanduser()  # Biomni checkout + venv
PY = str(BIOMNI_DIR / ".venv/bin/python")


def build_sample(n: int, seed: int) -> dict:
    rag = pd.read_csv(ROOT / "results/dermatology/llama4/results_llama4_pubmed_rag.csv")
    meta = pd.read_csv(ROOT / "pubmed_derma/pubmed_metadata.csv", dtype=str)
    ids = sorted(rag.question_id.astype(str).tolist(), key=int)
    random.Random(seed).shuffle(ids)
    ids = sorted(ids[:n] if n else ids, key=int)  # n=0 -> all 437
    rag = rag.set_index(rag.question_id.astype(str))
    meta = meta.set_index("question_id")
    out = {}
    for q in ids:
        r, m = rag.loc[q], meta.loc[q]
        out[q] = {
            "question": r["question"],
            "answer_options": r["answer_options"],
            "correct_choice": r["correct_choice"],
            "source_pmid": m["source_pmid"],
            "source_pmcid": m["source_pmcid"],
            "source_doi": m["source_doi"],
            "source_title": m["source_title"],
        }
    return out


def audit(qid: str, q: dict) -> dict:
    """Look for signs that the agent reached the source article or the open web."""
    log = (OUT / "logs" / f"{qid}.txt").read_text(encoding="utf-8", errors="replace")
    ans = json.loads((OUT / "answers" / f"{qid}.json").read_text())
    title_words = [w for w in re.findall(r"[A-Za-z]{5,}", q["source_title"])][:8]
    flags = {
        "source_pmid": bool(q["source_pmid"]) and q["source_pmid"] in log,
        "source_pmcid": bool(q["source_pmcid"]) and q["source_pmcid"] in log,
        "source_doi": bool(q["source_doi"]) and str(q["source_doi"]).lower() in log.lower(),
        "source_title": len(q["source_title"]) > 20 and q["source_title"][:60].lower() in log.lower(),
        "shell_net": bool(re.search(r"#!BASH[\s\S]{0,400}?\b(curl|wget|lynx)\b|#!R[\s\S]{0,400}?(download\.file|url\()", log)),
    }
    # A leak = the source article (or a shell download) shows up in the log. Blocked attempts are
    # reported separately: they were stopped, so they are not leaks.
    flags["any"] = any(flags.values())
    flags["blocked_hosts"] = ans.get("blocked_hosts", [])
    flags["title_words"] = title_words
    return flags


def web_summary(qid: str, a: dict) -> dict:
    """Per-question counts from logs/<qid>_web.jsonl (web mode only)."""
    f = OUT / "logs" / f"{qid}_web.jsonl"
    if not f.exists():
        return {}
    ev = [json.loads(x) for x in f.read_text().splitlines() if x.strip()]
    s = [e for e in ev if e["type"] == "search"]
    hit_ranks = [r["rank"] for e in s for r in e["results"] if r["hits"]]
    return {"n_searches": len(s), "n_fetches": sum(e["type"] == "fetch" for e in ev),
            "n_web_tools": sum(e["type"] == "tool" for e in ev),
            "web_searched": bool(s), "src_in_results": bool(hit_ranks), "src_top1": 1 in hit_ranks,
            "src_fetched": any(e["type"] != "search" and e["hits"] for e in ev),
            "src_hit_queries": json.dumps([e["query"] for e in s if e["hits"]], ensure_ascii=False)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=50, help="sample size; 0 = all retrieval-sufficient questions")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--timeout", type=int, default=900, help="seconds per question")
    ap.add_argument("--only", nargs="*", help="run only these question ids")
    ap.add_argument("--out-dir", help="output folder (default results/dermatology/biomni_pilot)")
    ap.add_argument("--web", action="store_true",
                    help="leak-count test: free web tools on, every search result logged (see run_biomni_one.py)")
    args = ap.parse_args()
    global OUT
    if args.out_dir:
        OUT = Path(args.out_dir).resolve()

    OUT.mkdir(parents=True, exist_ok=True)
    qfile = OUT / "questions.json"
    if qfile.exists():
        qs = json.loads(qfile.read_text())
    else:
        qs = build_sample(args.n, args.seed)
        qfile.write_text(json.dumps(qs, indent=1, ensure_ascii=False))
    todo = args.only or list(qs)

    for i, qid in enumerate(todo, 1):
        done = OUT / "answers" / f"{qid}.json"
        if done.exists():
            continue
        print(f"[{i}/{len(todo)}] question {qid}", flush=True)
        try:
            p = subprocess.run([PY, str(Path(__file__).with_name("run_biomni_one.py")), "--qid", qid,
                                "--question-file", str(qfile), "--out-dir", str(OUT)],
                               capture_output=True, text=True, timeout=args.timeout, cwd=str(BIOMNI_DIR),
                               env={**os.environ, "BIOMNI_WEB": "1" if args.web else "0"})
            last = (p.stdout.strip().splitlines() or [""])[-1]
            print("   ", last[:300], flush=True)
            if p.returncode != 0 or not done.exists():
                (OUT / "errors").mkdir(exist_ok=True)
                (OUT / "errors" / f"{qid}.txt").write_text(p.stdout[-5000:] + "\n---\n" + p.stderr[-5000:])
                print("    FAILED (see errors/)", flush=True)
        except subprocess.TimeoutExpired:
            (OUT / "answers").mkdir(exist_ok=True)
            done.write_text(json.dumps({"question_id": qid, "answer": "", "error": "timeout",
                                        "seconds": args.timeout, "blocked_hosts": []}))
            (OUT / "logs").mkdir(exist_ok=True)
            (OUT / "logs" / f"{qid}.txt").touch()
            print("    TIMEOUT", flush=True)

    rows = []
    for qid, q in qs.items():
        f = OUT / "answers" / f"{qid}.json"
        if not f.exists():
            continue
        a = json.loads(f.read_text())
        flags = audit(qid, q)
        rows.append({"question_id": qid, "llm_response": a.get("answer", ""), "error": a.get("error"),
                     "seconds": a.get("seconds"), "n_steps": a.get("n_steps"),
                     "answer_options": q["answer_options"], "correct_choice": q["correct_choice"],
                     "question": q["question"], "leak_flag": flags["any"],
                     "blocked_attempts": ";".join(flags["blocked_hosts"]),
                     "leak_detail": json.dumps({k: v for k, v in flags.items() if k not in ("any", "title_words")}),
                     **web_summary(qid, a)})
    df = pd.DataFrame(rows)
    if df.empty:
        print("\nno answers yet")
        return
    df.to_csv(OUT / "results_biomni_llama4_pubmed.csv", index=False)
    print(f"\n{len(df)} answered; errors {df.error.notna().sum()}; leak flags {df.leak_flag.sum()}; "
          f"questions with blocked attempts {(df.blocked_attempts != '').sum()}")
    if args.web:
        n = len(df)
        lines = [f"Web-on leak count, Biomni A1 + Llama 4, n = {n} questions",
                 f"used web search at all:                    {df.web_searched.sum()} ({df.web_searched.mean():.0%})",
                 f"source paper among search results:         {df.src_in_results.sum()} ({df.src_in_results.mean():.0%})",
                 f"  ...as the top search result:             {df.src_top1.sum()} ({df.src_top1.mean():.0%})",
                 f"source paper opened / in web-tool output:  {df.src_fetched.sum()} ({df.src_fetched.mean():.0%})",
                 f"any source match (web or agent log):       {(df.src_in_results | df.src_fetched | df.leak_flag).sum()} "
                 f"({(df.src_in_results | df.src_fetched | df.leak_flag).mean():.0%})",
                 f"among questions that searched: source in results "
                 f"{df[df.web_searched].src_in_results.sum()}/{df.web_searched.sum()}",
                 f"searches {df.n_searches.sum()}, pages fetched {df.n_fetches.sum()}, other web-tool calls {df.n_web_tools.sum()}"]
        (OUT / "web_leak_summary.txt").write_text("\n".join(lines) + "\n")
        print("\n".join(lines))


if __name__ == "__main__":
    sys.exit(main())
