"""Drop the panel/author block from EAU guideline markdown.

EAU documents open with the title rendered as one or more heading lines,
followed by a plain-text block listing panel members, chair/vice-chair,
guidelines associates, patient advocates and the guidelines office — no
clinical content. The next heading after that block starts the real document.

Strategy: consume leading heading/blank lines as the title, take the first
non-blank non-heading line as the start of the author block, and end it at the
next heading. Two gates keep genuine prose from being dropped: the block must
be short and must name at least one panel role, so a document that opens with
an abstract or intro paragraph is left untouched.

Usage:
    python scripts/preprocess/urology/strip_author_block.py "Data/Urology_2025/**/vlm/*.md"

Writes a .md.orig backup next to each file before overwriting it in place
(skipped if a backup already exists, so it's safe to chain after the other
strip_*.py scripts without clobbering their backups).
"""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from mdclean import HEADING_RE, run_cli

ROLE_RE = re.compile(
    r"chair|guidelines associate|guidelines office|panel associate"
    r"|patient advocate|patient representative",
    re.IGNORECASE,
)
MAX_BLOCK_LINES = 40


def strip_author_block(text: str) -> tuple[str, int]:
    lines = text.splitlines(keepends=True)

    start = None
    saw_heading = False
    for i, line in enumerate(lines):
        if HEADING_RE.match(line):
            saw_heading = True
        elif line.strip():
            start = i
            break
    if start is None or not saw_heading:
        return text, 0

    end = next((i for i in range(start, len(lines)) if HEADING_RE.match(lines[i])), None)
    if end is None:
        return text, 0

    block = [line for line in lines[start:end] if line.strip()]
    if len(block) > MAX_BLOCK_LINES or not any(ROLE_RE.search(line) for line in block):
        return text, 0

    return "".join(lines[:start] + lines[end:]), 1


if __name__ == "__main__":
    run_cli(__doc__, strip_author_block, unit="author block(s)")
