#!/usr/bin/env bash
#
# run_pipeline.sh -- build paired reader-study items from a PMC case-report fetch.
#
# Four stages. Every path comes from the YAML config, so the same script serves
# the gastroenterology, urology and ophthalmology arms.
#
#   1 PRESCREEN    date-audited fetch -> genuine single-patient adult case reports
#   2 GENERATE     paired diagnosis + next-investigation items, with a verifier
#                  that sees the source case report            [COSTS MONEY]
#   3 POSTPROCESS  free, deterministic: structural validity, stray lead-in text,
#                  paediatric leakage
#   4 REVERIFY     blind pass -- shows a reviewer ONLY what the reader sees, to
#                  catch items that cannot be answered from the
#                  vignette at all                             [COSTS MONEY]
#
# Stage 3 runs before stage 4 on purpose: it is free, and it removes rows that
# would otherwise be paid for in stage 4. In the first gastro run it caught 15
# rows where the generator had echoed the JSON schema template verbatim, 12 of
# which the stage-2 verifier had passed as "keep".
#
# Every stage is re-runnable. Generation skips source PMCIDs already in the
# output, the blind pass skips rows already carrying blind_check, and
# postprocessing is idempotent. So an interrupted run is resumed by invoking the
# script again with the same arguments.
#
# Usage:
#   item_generation/pubmed_cases/run_pipeline.sh --config configs/item_generation/pubmed_paired_items_gastroenterology.yaml
#   item_generation/pubmed_cases/run_pipeline.sh --config <cfg> --dry-run
#   item_generation/pubmed_cases/run_pipeline.sh --config <cfg> --skip-prescreen --skip-generate
#   item_generation/pubmed_cases/run_pipeline.sh --config <cfg> --keep-paediatric

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="$REPO_ROOT/.venv/bin/python"

CONFIG=""
DRY_RUN=0
KEEP_PAEDIATRIC=0
SKIP_PRESCREEN=0
SKIP_GENERATE=0
SKIP_POSTPROCESS=0
SKIP_REVERIFY=0

usage() { sed -n '2,/^set -euo/p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//;$d'; exit "${1:-0}"; }

while [[ $# -gt 0 ]]; do
  case "$1" in
    --config)           CONFIG="${2:-}"; shift 2 ;;
    --dry-run)          DRY_RUN=1; shift ;;
    --keep-paediatric)  KEEP_PAEDIATRIC=1; shift ;;
    --skip-prescreen)   SKIP_PRESCREEN=1; shift ;;
    --skip-generate)    SKIP_GENERATE=1; shift ;;
    --skip-postprocess) SKIP_POSTPROCESS=1; shift ;;
    --skip-reverify)    SKIP_REVERIFY=1; shift ;;
    -h|--help)          usage 0 ;;
    *) echo "unknown argument: $1" >&2; usage 1 ;;
  esac
done

[[ -n "$CONFIG" ]] || { echo "error: --config is required" >&2; usage 1; }

cd "$REPO_ROOT"

# ---------------------------------------------------------------- preflight --
[[ -x "$PY" ]]        || { echo "error: no interpreter at $PY" >&2; exit 1; }
[[ -f "$CONFIG" ]]    || { echo "error: config not found: $CONFIG" >&2; exit 1; }
[[ -f "$REPO_ROOT/.env" ]] || { echo "error: no .env at repo root; API keys come from there" >&2; exit 1; }

cfg() { "$PY" -c "import yaml;print(yaml.safe_load(open('$CONFIG')).get('$1','') or '')"; }

SPECIALTY="$(cfg specialty)"
RAW_FETCH="$(cfg raw_jsonl)"
DATEAUDIT="$(cfg dateaudit_jsonl)"
CORPUS="$(cfg input_jsonl)"
ITEMS="$(cfg output_jsonl)"
MODEL="$(cfg model)"
SAMPLE="$(cfg sample_size)"

for key in specialty input_jsonl output_jsonl model; do
  [[ -n "$(cfg "$key")" ]] || { echo "error: config is missing '$key'" >&2; exit 1; }
done
if [[ $SKIP_PRESCREEN -eq 0 && ( -z "$RAW_FETCH" || -z "$DATEAUDIT" ) ]]; then
  echo "error: --skip-prescreen not given but config has no raw_jsonl/dateaudit_jsonl" >&2
  exit 1
fi

echo "=================================================================="
echo " specialty : $SPECIALTY"
echo " model     : $MODEL   (sample_size: $SAMPLE)"
echo " raw fetch : ${RAW_FETCH:-<skipped>}"
echo " dateaudit : ${DATEAUDIT:-<skipped>}"
echo " corpus    : $CORPUS"
echo " items     : $ITEMS"
[[ $DRY_RUN -eq 1 ]] && echo " MODE      : DRY RUN, nothing will be written or charged"
echo "=================================================================="

run() {
  echo
  echo ">> $*"
  if [[ $DRY_RUN -eq 1 ]]; then echo "   (dry run, not executed)"; return 0; fi
  "$@"
}

stage() { echo; echo "------------------------------------------------------------------"; echo "STAGE $1"; echo "------------------------------------------------------------------"; }

# --------------------------------------------------------------- 1 prescreen --
if [[ $SKIP_PRESCREEN -eq 0 ]]; then
  stage "1/4  PRESCREEN  (free)"
  [[ -f "$RAW_FETCH" ]] || { echo "error: raw fetch not found: $RAW_FETCH" >&2; exit 1; }
  [[ -f "$DATEAUDIT" ]] || { echo "error: dateaudit sidecar not found: $DATEAUDIT" >&2; exit 1; }
  PRESCREEN_ARGS=(--raw "$RAW_FETCH" --dateaudit "$DATEAUDIT" --output "$CORPUS"
                  --excluded "${CORPUS%.jsonl}_excluded.jsonl" --show 0)
  [[ $KEEP_PAEDIATRIC -eq 0 ]] && PRESCREEN_ARGS+=(--exclude-paediatric)
  [[ $DRY_RUN -eq 1 ]]        && PRESCREEN_ARGS+=(--dry-run)
  run "$PY" -m item_generation.pubmed_cases.prescreen "${PRESCREEN_ARGS[@]}"
else
  stage "1/4  PRESCREEN  (skipped)"
fi

# ---------------------------------------------------------------- 2 generate --
if [[ $SKIP_GENERATE -eq 0 ]]; then
  stage "2/4  GENERATE  (COSTS MONEY -- resumable)"
  if [[ $DRY_RUN -eq 0 ]]; then
    [[ -f "$CORPUS" ]] || { echo "error: corpus not found: $CORPUS (run the prescreen first)" >&2; exit 1; }
    if [[ -f "$ITEMS" ]]; then
      MODELS="$("$PY" - "$ITEMS" <<'PYX'
import json, sys, collections
try:
    ms = collections.Counter(json.loads(l).get("gen_model") for l in open(sys.argv[1], encoding="utf-8"))
    print(",".join(sorted(m for m in ms if m)))
except Exception:
    print("")
PYX
)"
      if [[ -n "$MODELS" && "$MODELS" != "$MODEL" ]]; then
        echo "error: $ITEMS already holds items from: $MODELS" >&2
        echo "       config asks for: $MODEL" >&2
        echo "       Never mix generators in one file. Move the old file aside first." >&2
        exit 1
      fi
    fi
  fi
  run "$PY" -m item_generation.pubmed_cases.generate_paired_items --config "$CONFIG"
else
  stage "2/4  GENERATE  (skipped)"
fi

# ------------------------------------------------------------- 3 postprocess --
if [[ $SKIP_POSTPROCESS -eq 0 ]]; then
  stage "3/4  POSTPROCESS  (free)"
  POST_ARGS=(--input "$ITEMS" --corpus "$CORPUS")
  [[ $KEEP_PAEDIATRIC -eq 1 ]] && POST_ARGS+=(--keep-paediatric)
  [[ $DRY_RUN -eq 1 ]]         && POST_ARGS+=(--dry-run)
  run "$PY" -m item_generation.pubmed_cases.postprocess "${POST_ARGS[@]}"
else
  stage "3/4  POSTPROCESS  (skipped)"
fi

# ---------------------------------------------------------------- 4 reverify --
if [[ $SKIP_REVERIFY -eq 0 ]]; then
  stage "4/4  BLIND REVERIFY  (COSTS MONEY -- resumable)"
  REV_ARGS=(--input "$ITEMS" --config "$CONFIG")
  [[ $DRY_RUN -eq 1 ]] && REV_ARGS+=(--dry-run)
  run "$PY" -m item_generation.pubmed_cases.reverify "${REV_ARGS[@]}"
else
  stage "4/4  BLIND REVERIFY  (skipped)"
fi

# ----------------------------------------------------------------- summary ---
if [[ $DRY_RUN -eq 0 && -f "$ITEMS" ]]; then
  echo
  echo "=================================================================="
  echo " SUMMARY"
  echo "=================================================================="
  "$PY" - "$ITEMS" <<'PYX'
import json, sys, collections
rows = [json.loads(l) for l in open(sys.argv[1], encoding="utf-8")]
kept = [r for r in rows if r.get("pair_kept")]
print(f"  rows: {len(rows)}   KEPT: {len(kept)}")
drops = collections.Counter(f for r in rows if not r.get("pair_kept") for f in r.get("flags", []))
if drops:
    print("  drop reasons:", ", ".join(f"{k}={v}" for k, v in drops.most_common()))
if kept:
    pos = collections.Counter()
    for r in kept:
        pos[r["diagnosis_item"]["correct_choice"]] += 1
        pos[r["investigation_item"]["correct_choice"]] += 1
    print("  answer positions:", dict(sorted(pos.items())))
    disc = collections.Counter(r["diagnosis_item"].get("owning_discipline") for r in kept)
    print("  disciplines:", dict(disc.most_common()))
    stale = sum(1 for r in kept if not r.get("blind_check"))
    if stale:
        print(f"  NOTE: {stale} kept rows have not had the blind pass -- rerun stage 4")
PYX
  echo
  echo "  items: $ITEMS"
fi
echo
echo "Done."
