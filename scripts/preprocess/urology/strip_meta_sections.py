"""Drop non-clinical meta-sections from EAU guideline markdown.

EAU documents carry housekeeping subsections inside their Introduction
chapter — the panel roster, the list of companion publications and their
ISBNs, the edition changelog. Unlike the trailing boilerplate (see
strip_trailing_boilerplate.py) these are properly numbered sections in the
middle of the document, so each is dropped along with everything nested under
it, up to the next heading at the same or a shallower level.

The Methods/Methodology chapter is deliberately NOT stripped: it defines the
level-of-evidence and strength-rating system that the recommendation tables
throughout the corpus refer to.

"Publication history and summary of changes" is matched as well as its two
child headings, so the whole block goes whether the document nests them or
lists them as siblings. MinerU flattens all headings to level 1 in some
files, in which case they are siblings.

Usage:
    python scripts/preprocess/urology/strip_meta_sections.py "Data/Urology_2025/**/vlm/*.md"

Writes a .md.orig backup next to each file before overwriting it in place
(skipped if a backup already exists, so it's safe to chain after the other
strip_*.py scripts without clobbering their backups).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from mdclean import drop_sections, normalize_heading, run_cli

META_HEADINGS = {
    "panel composition",
    "available publications",
    "publication history",
    "summary of changes",
    "publication history and summary of changes",
}


def is_meta_heading(text: str) -> bool:
    return normalize_heading(text) in META_HEADINGS


def strip_meta_sections(text: str) -> tuple[str, int]:
    return drop_sections(text, is_meta_heading)


if __name__ == "__main__":
    run_cli(__doc__, strip_meta_sections)
