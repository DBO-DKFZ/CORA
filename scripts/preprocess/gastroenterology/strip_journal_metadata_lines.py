"""Remove individual journal-metadata lines from gastroenterology markdown.

The block between a BSG title and its first section heading mixes throwaway
publication metadata (correspondence address, submission dates, "To cite:",
copyright line) with, in several documents, an unlabelled abstract that is
real content. Dropping the block wholesale would take the abstract with it,
so this works line by line instead: only lines matching one of the patterns
below are removed, and anything else — abstract prose included — stays.

Each pattern is anchored at the start of the line and specific enough that it
cannot match a clinical sentence; the date-stamped ones additionally require
a date, so a sentence opening "Received antibiotics..." is not affected.

Sections whose whole content is metadata are handled by
strip_metadata_sections.py, which will already have taken some of these lines
away as section content.

Usage:
    python scripts/preprocess/gastroenterology/strip_journal_metadata_lines.py "Data/Gastroenterology/**/vlm/*.md"

Writes a .md.orig backup next to each file before overwriting it in place
(skipped if a backup already exists, so it's safe to chain after the other
strip_*.py scripts without clobbering their backups).
"""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from mdclean import run_cli

METADATA_LINE_RES = [
    re.compile(r"^Correspondence to\b", re.IGNORECASE),
    re.compile(r"^(?:Received|Accepted|Revised)\s+\d{1,2}\s+\w+\s+\d{4}\s*$", re.IGNORECASE),
    re.compile(r"^For numbered affiliations see end of article\.?\s*$", re.IGNORECASE),
    re.compile(r"^To cite:", re.IGNORECASE),
    re.compile(r"^©\s*Author\(s\)", re.IGNORECASE),
    re.compile(r"^▶\s*Additional supplemental material", re.IGNORECASE),
    re.compile(r"^CrossMark\s*$", re.IGNORECASE),
]


def is_metadata_line(line: str) -> bool:
    stripped = line.strip()
    return any(r.match(stripped) for r in METADATA_LINE_RES)


def strip_journal_metadata_lines(text: str) -> tuple[str, int]:
    out, dropped = [], 0
    for line in text.splitlines(keepends=True):
        if is_metadata_line(line):
            dropped += 1
            continue
        out.append(line)
    return "".join(out), dropped


if __name__ == "__main__":
    run_cli(__doc__, strip_journal_metadata_lines, unit="line(s)")
