#!/usr/bin/env bash
# Run the ophthalmology markdown cleanup chain, in order, on MinerU output.
#
#   scripts/preprocess/ophthalmology/run_cleanup.sh guidelines   # Data/Ophthalmology/**/vlm/*.md
#   scripts/preprocess/ophthalmology/run_cleanup.sh book         # Data/OphthalmologyBooks/Kanskis_Clinical_Ophthalmology
#   RESTORE=1 scripts/preprocess/ophthalmology/run_cleanup.sh guidelines   # start again from the raw .md.orig
#
# Order matters (each script's docstring says why):
#   - strip_page_furniture before strip_references_sections: EGS's "# Part I"
#     running headers otherwise stop reference lists from being dropped whole;
#   - strip_tail_sections before strip_unheaded_reference_runs: the AAO
#     literature-search tail is cut by its heading first;
#   - book: strip_outlines_and_front_matter before strip_contents_block, which
#     would remove the contents page it reads chapter page ranges from.
# Every script writes a .md.orig backup of the raw MinerU output on its first
# change, so RESTORE=1 can always start over from the raw file.
set -euo pipefail
cd "$(dirname "$0")/../../.."
S=scripts/preprocess

case "${1:-}" in
  guidelines)
    GLOB="Data/Ophthalmology/**/vlm/*.md"
    CHAIN="ophthalmology/strip_journal_front_matter.py ophthalmology/strip_page_furniture.py
           ophthalmology/strip_aao_frontmatter.py strip_contents_block.py
           ophthalmology/strip_aao_boilerplate_sections.py strip_boilerplate_sections.py
           strip_references_sections.py ophthalmology/strip_tail_sections.py
           strip_unheaded_reference_runs.py strip_photo_descriptions.py" ;;
  book)
    GLOB="Data/OphthalmologyBooks/Kanskis_Clinical_Ophthalmology/**/vlm/*.md"
    CHAIN="books/strip_page_artifacts.py books/strip_outlines_and_front_matter.py
           strip_contents_block.py books/strip_publisher_sections.py
           strip_references_sections.py books/strip_back_index.py
           strip_photo_descriptions.py" ;;
  *) echo "usage: $0 guidelines|book" >&2; exit 2 ;;
esac

if [ "${RESTORE:-0}" = "1" ]; then
  shopt -s globstar nullglob
  for orig in ${GLOB}.orig; do cp "$orig" "${orig%.orig}"; done
fi

for s in $CHAIN; do
  echo "== $s"
  out=$(python3 "$S/$s" "$GLOB")   # a failing script stops the run (set -e)
  printf '%s\n' "$out" | grep -v " 0 [a-z /()]*dropped, 0/" || true
done
