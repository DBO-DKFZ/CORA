"""Re-highlight sources that came out of step 03 with no highlights, using a second model.

The exclude strategy can leave a source with no <mark> at all (the model judged
every line irrelevant). For each such source this sends the unmarked text (from
2_spellchecked) to the fallback model with the same prompt, then writes the new
highlights into 3_highlighted, and into 4_final if step 04 has already run
(only source text is changed; the bolded question there is kept). In that
case re-render the affected cases afterwards (the script prints the
05_render_docs.py commands). 00_pipeline.py runs this right after step 03,
before 4_final exists, so nothing needs re-rendering.

Every source it tries is recorded in 3_highlighted/rehighlight_log.json and
not tried again, so a source the fallback model also leaves unmarked stays
unmarked instead of being retried on every run.

    python scripts/reader_study/03b_rehighlight_unmarked.py \
        --workdir reader_studies/gastroenterology/mcq \
        --provider local --model llama4 --local-base-url http://localhost:9500/v1 [--dry-run]
"""
import argparse
import importlib.util
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("hl", HERE / "03_doc_highlighting.py")
hl = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(hl)

OPEN_TAG, _ = hl._ANNOTATION_TAGS[hl.ANNOTATION_STYLE]
LOG_NAME = "rehighlight_log.json"


def load(path: Path) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workdir", type=Path, required=True)
    ap.add_argument("--provider", default="local")
    ap.add_argument("--model", default="llama4")
    ap.add_argument("--local-base-url", default="http://localhost:9500/v1")
    ap.add_argument("--max-tokens", type=int, default=None)
    ap.add_argument("--dry-run", action="store_true", help="list the unmarked sources and stop")
    args = ap.parse_args()

    spell, high, final = (args.workdir / d for d in ("2_spellchecked", "3_highlighted", "4_final"))
    client = None if args.dry_run else hl.make_client(args.provider, args.local_base_url)
    rerender: list[tuple[str, int]] = []
    log_path = high / LOG_NAME
    log: list[dict] = load(log_path) if log_path.exists() else []
    tried = {(e["question_id"], e["document_id"]) for e in log}

    for hpath in sorted(high.glob("group_*/group_*.json")):
        group = hpath.parent.name
        hcases = load(hpath)
        scases = {c["question_id"]: c for c in load(spell / group / hpath.name)}
        fpath = final / group / hpath.name
        fcases = load(fpath) if fpath.exists() else None
        new_text: dict[tuple, str] = {}

        for ci, case in enumerate(hcases, start=1):
            for src in case["used_sources"]:
                if OPEN_TAG in src["text"]:
                    continue
                key = (case["question_id"], src["document_id"])
                if key in tried:
                    continue
                orig = next(s["text"] for s in scases[case["question_id"]]["used_sources"]
                            if s["document_id"] == src["document_id"])
                print(f"{group} case {ci:02d}  q={key[0]}  doc={key[1]}  ({len(orig)} chars)")
                if args.dry_run:
                    continue
                _, quotes = hl.get_highlights(client, f"{key[0]}:{key[1]}", case["question"],
                                              case["answer_options"], orig, args.provider,
                                              args.model, "llm", "exclude", args.max_tokens)
                if quotes is None:
                    raise SystemExit(f"  LLM call failed for {key}; nothing written for {group}")
                marked = hl.inject_marks(orig, quotes)
                n = marked.count(OPEN_TAG)
                print(f"    -> {n} highlighted span(s)")
                log.append({"group": group, "question_id": key[0], "document_id": key[1],
                            "model": f"{args.provider}/{args.model}", "spans": n})
                if n:
                    new_text[key] = marked
                    if fcases is not None:
                        rerender.append((group, ci))

        if new_text:
            targets = [(hpath, hcases)] + ([(fpath, fcases)] if fcases is not None else [])
            for _, cases in targets:
                for case in cases:
                    for src in case["used_sources"]:
                        k = (case["question_id"], src["document_id"])
                        if k in new_text:
                            src["text"] = new_text[k]
            for path, cases in targets:
                path.write_text(json.dumps(cases, indent=2, ensure_ascii=False), encoding="utf-8")
            print(f"  wrote {len(new_text)} source(s) into {' and '.join(str(t[0]) for t in targets)}")
        if not args.dry_run:   # after the text is written, so a crash never logs an unwritten fix
            log_path.write_text(json.dumps(log, indent=2, ensure_ascii=False), encoding="utf-8")

    if rerender:
        print("\nRe-render:")
        for group, ci in sorted(set(rerender)):
            print(f"  python scripts/reader_study/05_render_docs.py --input-dir {final} --group {group} --case {ci}")


if __name__ == "__main__":
    main()
