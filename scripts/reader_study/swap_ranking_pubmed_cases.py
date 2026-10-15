"""
Swap single PubMed cases in a ranking arm's 1_sampled manifests, in place.

01b samples PubMed cases at random and has no exclusion list, so re-running it
to drop one bad case would redraw every group. This replaces named cases
instead: the new case takes the old one's case_index, its sources are cleaned
with 01b's prompt and model, and 01c is run afterwards to attach Q2. The
.pubmed_only copy is updated too, so the two stay in step.

    python scripts/reader_study/swap_ranking_pubmed_cases.py \\
        --workdir reader_studies/urology/ranking \\
        --input-csv results/urology/results_llama4_urology_pubmed_ranked_choice.csv \\
        --swap group_02:PMC12055093:PMC13080190 --swap group_02:PMC11831056:PMC13262454

Then run 01c on <workdir>/1_sampled. Every swap is appended to
<workdir>/manual_swaps.json with the given --reason.
"""

import argparse
import datetime
import importlib.util
import json
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _load(name: str, file: str):
    spec = importlib.util.spec_from_file_location(name, HERE / file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_pb = _load("_pubmed_cases", "01b_ranking_add_pubmed_cases.py")
_sq = _pb._sq


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workdir", type=Path, required=True)
    ap.add_argument("--input-csv", type=Path, required=True)
    ap.add_argument("--swap", action="append", required=True, help="group_XX:OLD_ID:NEW_ID")
    ap.add_argument("--reason", default="")
    ap.add_argument("--provider", default="fireworks")
    ap.add_argument("--model", default="accounts/fireworks/models/minimax-m3")
    ap.add_argument("--local-base-url", default="http://localhost:8080/v1")
    args = ap.parse_args()

    swaps = [s.split(":") for s in args.swap]
    correct, incorrect = _pb.load_usable(args.input_csv)
    rows = {r["question_id"]: r for r in correct + incorrect}

    sampled = args.workdir / "1_sampled"
    used = {c["question_id"] for f in sampled.glob("group_*/group_*.json")
            for c in json.loads(f.read_text(encoding="utf-8"))}
    for group, old, new in swaps:
        if new not in rows:
            raise SystemExit(f"{new} is not a usable row in {args.input_csv}")
        if new in used:
            raise SystemExit(f"{new} is already in the sample")
        old_case = next((c for c in json.loads((sampled / group / f"{group}.json").read_text(encoding="utf-8"))
                         if c["question_id"] == old), None)
        if old_case is None:
            raise SystemExit(f"{old} not found in {group}")
        new_ok = rows[new]["llm_response"].strip() == rows[new]["correct_choice"].strip()
        if new_ok != old_case["llm_is_correct"]:
            raise SystemExit(f"{old} -> {new} would change the group's AI-correct/incorrect count")

    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    backup = args.workdir / f"_backup_{stamp}_swap"
    for group in sorted({g for g, _, _ in swaps}):
        for stage in ("1_sampled", ".pubmed_only"):
            src = args.workdir / stage / group
            if src.exists():
                shutil.copytree(src, backup / stage / group)
    print(f"Backed up to {backup}")

    unique_texts: dict[str, str] = {}
    for _, _, new in swaps:
        docs = json.loads(rows[new]["retrieved_documents"])
        for doc_id in _sq.parse_doc_ids(rows[new].get("used_sources", "")):
            if 0 <= doc_id - 1 < len(docs):
                raw = str(docs[doc_id - 1])
                unique_texts.setdefault(_sq.text_cache_key(raw), raw)
    print(f"{len(unique_texts)} unique source chunks to clean")
    cache = _sq.SourceCleaner(args.provider, args.model, args.local_base_url,
                              _pb._CLEANING_SYSTEM_PROMPT, 8).clean(unique_texts)

    for group, old, new in swaps:
        for stage in ("1_sampled", ".pubmed_only"):
            path = args.workdir / stage / group / f"{group}.json"
            if not path.exists():
                continue
            cases = json.loads(path.read_text(encoding="utf-8"))
            i = next(i for i, c in enumerate(cases) if c["question_id"] == old)
            cases[i] = _sq.build_case(cases[i]["case_index"], rows[new], {}, cache)
            path.write_text(json.dumps(cases, indent=2, ensure_ascii=False), encoding="utf-8")
            print(f"  {stage}/{group}: case {cases[i]['case_index']} {old} -> {new}")

    log = args.workdir / "manual_swaps.json"
    entries = json.loads(log.read_text(encoding="utf-8")) if log.exists() else []
    entries += [{"date": stamp, "group": g, "out": o, "in": n, "reason": args.reason} for g, o, n in swaps]
    log.write_text(json.dumps(entries, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Logged in {log}. Now run 01c on {sampled} to attach Q2.")


if __name__ == "__main__":
    main()
