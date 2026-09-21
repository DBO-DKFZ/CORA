#!/usr/bin/env bash
# Run MinerU (vlm-auto-engine) over the EAU 2025 urology guideline PDFs, one at a
# time, producing Data/Urology_2025/{document_title}/{document_title}/vlm/*.md
#
# After each document converts successfully, the redundant sidecars in its
# vlm/ output are deleted (*_layout.pdf, *_origin.pdf, *_content_list*.json,
# *_middle.json, *_model.json) — nothing reads them, and *_origin.pdf is just
# a copy of the source PDF we already keep alongside. Figure crops the markdown
# never references go too (MinerU extracts every image it detects but links
# only a few). Kept: the .md, which build_index.py's loader reads, and the
# images it actually links via ![](images/...), which the reader study renders.
# Set KEEP_EXTRAS=1 to keep MinerU's full output untouched.
#
# Usage:
#   scripts/mineru_urology_2025.sh                 # process every PDF
#   GPU=1 scripts/mineru_urology_2025.sh           # pick a different GPU
#   VERBOSE=1 scripts/mineru_urology_2025.sh       # stream MinerU output to the terminal too
#   FORCE=1 scripts/mineru_urology_2025.sh         # redo documents already converted
#   KEEP_EXTRAS=1 scripts/mineru_urology_2025.sh   # keep the PDF/JSON sidecars too
#   MAX_FAILS=99 scripts/mineru_urology_2025.sh    # don't stop after repeated failures
#   scripts/mineru_urology_2025.sh EAU_Guidelines_on_Urolithiasis_2025.pdf   # subset
#
# NOTE: the 2025 corpus was already converted once with images discarded, so a
# plain re-run skips every document (the resume check keys on vlm/*.md).
# Use FORCE=1 to reconvert and regain the figure images.
#
# MinerU spins up its own vLLM engine per invocation and asks for 50% of the
# card (~47 GiB on a 94 GiB H100), so the GPU must be nearly empty. The script
# checks that up front instead of failing 19 times in a row.
set -uo pipefail

DATA_DIR=${DATA_DIR:-/home/t252a/dermrag/Data/Urology_2025}
LOG_DIR=${LOG_DIR:-$DATA_DIR/_mineru_logs}
MINERU=${MINERU:-/home/t252a/.venv/bin/mineru}
GPU=${GPU:-2}
FORCE=${FORCE:-0}
VERBOSE=${VERBOSE:-0}
KEEP_EXTRAS=${KEEP_EXTRAS:-0}
NEED_MIB=${NEED_MIB:-48000}   # vLLM reserves ~0.5 * total VRAM
MAX_FAILS=${MAX_FAILS:-2}     # stop after this many consecutive failures

cd "$DATA_DIR" || exit 1
mkdir -p "$LOG_DIR"

command -v "$MINERU" > /dev/null 2>&1 || { echo "mineru not found at $MINERU (set MINERU=)"; exit 1; }

# ---- preflight: is there room on the requested GPU? -------------------------
gpu_free() {
  nvidia-smi --id="$GPU" --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null
}
free_mib=$(gpu_free)
if [ -n "$free_mib" ]; then
  echo "GPU $GPU: ${free_mib} MiB free (need ~${NEED_MIB} MiB)"
  if [ "$free_mib" -lt "$NEED_MIB" ]; then
    echo
    echo "  Not enough free VRAM on GPU $GPU. Occupied by:"
    nvidia-smi --query-compute-apps=gpu_bus_id,pid,process_name,used_memory \
               --format=csv,noheader 2>/dev/null | sed 's/^/    /'
    echo
    echo "  Free memory per GPU:"
    nvidia-smi --query-gpu=index,memory.free,memory.total --format=csv,noheader 2>/dev/null | sed 's/^/    /'
    echo
    echo "  Re-run with GPU=<index> pointing at a card with >= ${NEED_MIB} MiB free."
    exit 1
  fi
fi

# ---- work list --------------------------------------------------------------
if [ "$#" -gt 0 ]; then
  pdfs=("$@")
else
  mapfile -t pdfs < <(ls -1 *.pdf | sort)
fi

# MinerU's output nesting depth varies, so look for vlm/*.md anywhere under the title dir
converted() {
  [ -d "$1" ] && [ -n "$(find "$1" -path '*/vlm/*.md' -print -quit 2>/dev/null)" ]
}

# Drop the redundant sidecars in vlm/ (layout/origin PDFs, JSON) plus any figure
# crop the markdown never references, keeping the .md and the images it links to.
prune_extras() {
  find "$1" -path '*/vlm/*' -type f ! -name '*.md' ! -path '*/vlm/images/*' -delete

  # MinerU extracts every image it detects but links only some of them, and only
  # a linked figure can ever reach a reader (see scripts/reader_study/05_render_docs.py).
  # Matching from "](" catches both ![](images/x.jpg) and ![alt](images/x.jpg).
  local refs n_refs n_imgs
  refs=$(mktemp)
  find "$1" -path '*/vlm/*.md' -exec grep -ho '](images/[^)]*)' {} + 2>/dev/null \
    | sed 's|](images/||; s|)$||' | sort -u > "$refs"
  n_refs=$(wc -l < "$refs")
  n_imgs=$(find "$1" -path '*/vlm/images/*' -type f | wc -l)

  # Guard: finding zero references while images exist means the link syntax
  # changed (or grep failed), not that the figures are unused. Deleting is
  # irreversible, so keep everything and say so rather than silently wipe it.
  if [ "$n_refs" -eq 0 ] && [ "$n_imgs" -gt 0 ]; then
    printf '          ! no image references found in markdown; keeping all %s image(s)\n' "$n_imgs"
    rm -f "$refs"
    return
  fi

  find "$1" -path '*/vlm/images/*' -type f -print0 \
    | while IFS= read -r -d '' img; do
        grep -qxF -- "${img##*/}" "$refs" || rm -f -- "$img"
      done
  rm -f "$refs"
}

total=${#pdfs[@]}
i=0
ok=0
consecutive_fails=0
failed=()
run_start=$SECONDS

echo "$total document(s) to consider  |  logs: $LOG_DIR"
[ "$KEEP_EXTRAS" = "1" ] && echo "KEEP_EXTRAS=1: leaving the PDF/JSON sidecars in place too"
echo

for pdf in "${pdfs[@]}"; do
  i=$((i + 1))
  title=$(basename "$pdf" .pdf)
  log="$LOG_DIR/$title.log"

  if [ ! -f "$pdf" ]; then
    printf '[%2d/%2d] MISS  %s (no such file)\n' "$i" "$total" "$pdf"
    failed+=("$title (missing)")
    continue
  fi

  if [ "$FORCE" != "1" ] && converted "$title"; then
    printf '[%2d/%2d] SKIP  %s (already converted)\n' "$i" "$total" "$title"
    ok=$((ok + 1))
    continue
  fi

  pages=$(pdfinfo "$pdf" 2>/dev/null | awk '/^Pages:/{print $2}')
  size=$(( $(stat -c%s "$pdf") / 1024 / 1024 ))
  printf '[%2d/%2d] START %s  (%s pages, %s MB, GPU %s, %s)\n' \
         "$i" "$total" "$title" "${pages:-?}" "$size" "$GPU" "$(date +%H:%M:%S)"

  start=$SECONDS
  if [ "$VERBOSE" = "1" ]; then
    CUDA_VISIBLE_DEVICES=$GPU "$MINERU" -p "$pdf" -o "$title" -l en -b vlm-auto-engine 2>&1 | tee "$log"
    rc=${PIPESTATUS[0]}
  else
    CUDA_VISIBLE_DEVICES=$GPU "$MINERU" -p "$pdf" -o "$title" -l en -b vlm-auto-engine > "$log" 2>&1
    rc=$?
  fi
  elapsed=$((SECONDS - start))

  if [ $rc -eq 0 ] && converted "$title"; then
    md_count=$(find "$title" -path '*/vlm/*.md' | wc -l)
    if [ "$KEEP_EXTRAS" != "1" ]; then
      prune_extras "$title"
    fi
    out_kb=$(du -sk "$title" 2>/dev/null | cut -f1)
    printf '[%2d/%2d] DONE  %s  %dm%02ds, %s md file(s), %s MB out\n' \
           "$i" "$total" "$title" $((elapsed / 60)) $((elapsed % 60)) "$md_count" "$((out_kb / 1024))"
    ok=$((ok + 1))
    consecutive_fails=0
  else
    printf '[%2d/%2d] FAIL  %s  (rc=%d, %dm%02ds)\n' \
           "$i" "$total" "$title" "$rc" $((elapsed / 60)) $((elapsed % 60))
    # surface the actual cause rather than making you open the log
    grep -aoE '(ValueError|RuntimeError|OSError|ImportError|torch\.[A-Za-z.]*Error|CUDA error|out of memory)[^\r]*' "$log" \
      | sed 's/\x1b\[[0-9;]*m//g' | sort -u | head -3 | sed 's/^/          ! /'
    echo "          full log: $log"
    failed+=("$title")
    consecutive_fails=$((consecutive_fails + 1))
    if [ "$consecutive_fails" -ge "$MAX_FAILS" ]; then
      echo
      echo "Stopping: $consecutive_fails failures in a row — this looks environmental, not per-document."
      echo "Fix the cause, then re-run (finished documents are skipped automatically)."
      echo "Set MAX_FAILS=99 to push through anyway."
      break
    fi
  fi
done

wall=$((SECONDS - run_start))
echo
printf 'converted %d/%d in %dh%02dm\n' "$ok" "$total" $((wall / 3600)) $(((wall % 3600) / 60))
if [ ${#failed[@]} -gt 0 ]; then
  echo "failed:"
  printf '  %s\n' "${failed[@]}"
  exit 1
fi
