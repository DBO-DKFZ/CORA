"""Drop the "Table of Contents" block from EAU guideline markdown.

MinerU renders the EAU ToC as headings mirroring the document's real section
headings, each with a trailing OCR'd page number ("# 1. INTRODUCTION 6"). The
corresponding real heading appears later with identical text but no page
number ("# 1. INTRODUCTION").

Strategy: find the "TABLE OF CONTENTS" heading, then the first following
heading that isn't a lone "PAGE" marker — that's the ToC's first entry. Strip
its trailing page number to get a key, then scan forward for the next heading
matching that key; everything from "TABLE OF CONTENTS" up to it is the ToC.
If no matching boundary is found the file is left untouched rather than risk
dropping real content.

Usage:
    python scripts/preprocess/urology/strip_toc_sections.py "Data/Urology_2025/**/vlm/*.md"

Writes a .md.orig backup next to each file before overwriting it in place
(skipped if a backup already exists, so it's safe to chain after the other
strip_*.py scripts without clobbering their backups).
"""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from mdclean import iter_headings, normalize_heading, run_cli, strip_trailing_page_number


def toc_key(text: str) -> str:
    """Comparable form of a ToC entry, keeping its section number as part of the key."""
    return re.sub(r"\s+", " ", strip_trailing_page_number(text)).strip().lower().rstrip(":.,")


def strip_toc(text: str) -> tuple[str, int]:
    lines = text.splitlines(keepends=True)
    headings = list(iter_headings(lines))

    toc = next((n for n, (_, _, t) in enumerate(headings)
                if normalize_heading(t) == "table of contents"), None)
    if toc is None:
        return text, 0

    entry = next((n for n in range(toc + 1, len(headings))
                  if normalize_heading(headings[n][2]) not in ("", "page")), None)
    if entry is None:
        return text, 0

    key = toc_key(headings[entry][2])
    boundary = next((n for n in range(entry + 1, len(headings))
                     if toc_key(headings[n][2]) == key), None)
    if boundary is None:
        return text, 0

    return "".join(lines[:headings[toc][0]] + lines[headings[boundary][0]:]), 1


if __name__ == "__main__":
    run_cli(__doc__, strip_toc, unit="ToC block(s)")
