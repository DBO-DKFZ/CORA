"""Drop named publisher sections from MinerU-converted textbook markdown.

The small non-clinical blocks a textbook carries around its edges: the
editors' own affiliation list under "Edited by", the publisher's copyright and
"Notice" disclaimer, the McGraw-Hill "TERMS OF USE" licence, the preface, a
dedication, the editors' acknowledgements. Individually short, but they are
prose about the book rather than about medicine, and the licence text in
particular is several hundred words that share no vocabulary with any
clinical question.

Each is dropped along with everything nested under it, up to the next heading
at the same or a shallower level. MinerU flattens headings to level 1, so in
practice each block runs to the next heading — which is what is wanted here,
since these sections are single prose blocks rather than containers.

The book's TITLE headings are deliberately left alone: they are what
identifies the document once it is chunked, and build_index embeds
document_title with every chunk.

Two names are deliberately NOT in the target list:

  - "Contents" — the table of contents needs a page-number test to
    distinguish it from a chapter list, which lives in
    strip_contents_block.py. Run that first.
  - "Contributors" — the roster's per-author headings are siblings, not
    children, so a section-scoped drop removes only two lines. See
    strip_contributor_block.py.

"Acknowledgments" is matched only when it is not numbered. A numbered
"Acknowledgments" inside a chapter is that chapter's funding statement, which
drop_sections would take along with nothing else of value — but the
unnumbered front-matter one is the editors' thanks, and matching by exact
normalised name keeps the two apart without a position gate.

Usage:
    python scripts/preprocess/strip_contents_block.py "Data/UrologyBooks/**/vlm/*.md"
    python scripts/preprocess/books/strip_publisher_sections.py "Data/UrologyBooks/**/vlm/*.md"

Writes a .md.orig backup next to each file before overwriting it in place
(skipped if a backup already exists, so it's safe to chain after the other
strip_*.py scripts without clobbering their backups).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from mdclean import drop_sections, normalize_heading, run_cli

TARGETS = {
    "edited by",
    "notice",
    "terms of use",
    "preface",
    "preface to the first edition",
    "dedication",
    "acknowledgments",
    "acknowledgements",
    "copyright",
    "about the editors",
    "about the authors",
}


def is_publisher_section(text: str) -> bool:
    return normalize_heading(text) in TARGETS


def strip_publisher_sections(text: str) -> tuple[str, int]:
    return drop_sections(text, is_publisher_section)


if __name__ == "__main__":
    run_cli(__doc__, strip_publisher_sections, unit="publisher section(s)")
