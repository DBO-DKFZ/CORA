"""
Swap single MedQA cases in a ranking arm's 1_sampled manifests, in place.

Re-running 01 to drop one bad case would redraw every group (and wipe earlier
manual swaps). This replaces named cases instead: the new case takes the old
one's case_index. A new case is built from the sampler config's input_csv, with
its sources cleaned by that config's prompt, model and figure settings, the same
as 01. With --allow-reuse, NEW_ID may already be in another group; that case is
copied from there unchanged (no cleaning), so the two copies stay identical.

    python scripts/reader_study/swap_ranking_medqa_cases.py \\
        --workdir reader_studies/urology/ranking \\
        --sample-config configs/reader_study/urology_ranking_sample_questions.yaml \\
        --swap group_01:206401:32262 --swap group_05:82185:195329 --allow-reuse

Then run 01c on <workdir>/1_sampled (new cases need Q2; copied ones already
have it). Every swap is appended to <workdir>/manual_swaps.json with --reason.
"""

import argparse
import csv
import datetime
import importlib.util
import json
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent

csv.field_size_limit(10**9)


def _load(name: str, file: str):
    spec = importlib.util.spec_from_file_location(name, HERE / file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_sq = _load("_sample_questions", "01_sample_questions.py")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workdir", type=Path, required=True)
    ap.add_argument("--sample-config", type=Path, required=True, help="The arm's step-01 sampler config")
    ap.add_argument("--swap", action="append", required=True, help="group_XX:OLD_ID:NEW_ID")
    ap.add_argument("--allow-reuse", action="store_true",
                    help="NEW_ID may already be in another group; its case is copied from there")
    ap.add_argument("--reason", default="")
    args = ap.parse_args()

    cfg = _sq.Config.from_yaml(str(args.sample_config))
    swaps = [s.split(":") for s in args.swap]
    sampled = args.workdir / "1_sampled"
    groups = {f.parent.name: json.loads(f.read_text(encoding="utf-8")) for f in sampled.glob("group_*/group_*.json")}
    placed = {c["question_id"]: (g, c) for g, cases in groups.items() for c in cases}
    same_case = {qid: i for i, ids in enumerate(cfg.same_case_ids) for qid in ids}

    with open(cfg.input_csv, newline="", encoding="utf-8") as f:
        rows = {r["question_id"]: r for r in csv.DictReader(f)}
    with open(cfg.categories_csv, newline="", encoding="utf-8") as f:
        prevalence_map = {r["question_id"].strip(): r["disease_prevalence"].strip()
                          for r in csv.DictReader(f) if r.get("disease_prevalence", "").strip()}

    for group, old, new in swaps:
        cases = groups.get(group)
        if cases is None:
            raise SystemExit(f"{group} not found in {sampled}")
        old_case = next((c for c in cases if c["question_id"] == old), None)
        if old_case is None:
            raise SystemExit(f"{old} not found in {group}")
        others = [c["question_id"] for c in cases if c["question_id"] != old]
        ident = same_case.get(new, new)
        if any(same_case.get(q, q) == ident for q in others):
            raise SystemExit(f"{new} (or a same-case id) is already in {group}")
        if new in placed:
            if not args.allow_reuse:
                raise SystemExit(f"{new} is already in the sample ({placed[new][0]}); pass --allow-reuse to repeat it")
            new_ok = placed[new][1]["llm_is_correct"]
        else:
            if new not in rows:
                raise SystemExit(f"{new} is not in {cfg.input_csv}")
            new_ok = rows[new]["llm_response"].strip() == rows[new]["correct_choice"].strip()
        if new_ok != old_case["llm_is_correct"]:
            raise SystemExit(f"{old} -> {new} would change the group's AI-correct/incorrect count")

    fresh = [new for _, _, new in swaps if new not in placed]
    figure_handler = _sq.FigureHandler(cfg.corpus_root, cfg.min_figure_px) if cfg.keep_figures else None
    unique_texts: dict[str, str] = {}
    for new in fresh:
        docs = json.loads(rows[new]["retrieved_documents"])
        for doc_id in _sq.parse_doc_ids(rows[new].get("used_sources", "")):
            if 0 <= doc_id - 1 < len(docs):
                raw = str(docs[doc_id - 1])
                unique_texts.setdefault(_sq.text_cache_key(raw), raw)

    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    backup = args.workdir / f"_backup_{stamp}_swap"
    for group in sorted({g for g, _, _ in swaps}):
        shutil.copytree(sampled / group, backup / "1_sampled" / group)
    print(f"Backed up to {backup}")

    cache: dict[str, str] = {}
    if unique_texts:
        print(f"{len(unique_texts)} unique source chunks to clean")
        cache = _sq.SourceCleaner(cfg.provider, cfg.model, cfg.local_base_url, cfg.system_prompt,
                                  cfg.max_workers, figure_handler=figure_handler).clean(unique_texts)
        if figure_handler:
            _sq._check_figures(cache, figure_handler)

    for group, old, new in swaps:
        cases = groups[group]
        i = next(i for i, c in enumerate(cases) if c["question_id"] == old)
        if new in placed:
            case = json.loads(json.dumps(placed[new][1]))
            case["case_index"] = cases[i]["case_index"]
            how = f"copied from {placed[new][0]}"
        else:
            case = _sq.build_case(cases[i]["case_index"], rows[new], prevalence_map, cache)
            how = "new"
        cases[i] = case
        (sampled / group / f"{group}.json").write_text(json.dumps(cases, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"  {group}: case {case['case_index']} {old} -> {new} ({how})")

    log = args.workdir / "manual_swaps.json"
    entries = json.loads(log.read_text(encoding="utf-8")) if log.exists() else []
    entries += [{"date": stamp, "group": g, "out": o, "in": n, "reason": args.reason} for g, o, n in swaps]
    log.write_text(json.dumps(entries, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Logged in {log}. Now run 01c on {sampled} to attach Q2.")


if __name__ == "__main__":
    main()
