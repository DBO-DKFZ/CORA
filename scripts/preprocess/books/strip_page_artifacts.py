"""Remove per-page publisher notices from MinerU-converted textbook markdown.

Recurring one-line notices the publisher prints on the page itself, which
MinerU sometimes promotes to a heading and sometimes leaves as prose:

  - "This page intentionally left blank" on a print book's blank verso pages.
    In the ophthalmology corpus that produces 16 headings scattered through
    the text, each of which becomes a chunk boundary or a tiny meaningless
    chunk at indexing time.
  - "Full references for this chapter can be found on www.expertconsult.com."
    which Sleisenger & Fordtran prints under every chapter's KEY REFERENCES
    heading, 46 times.

The expertconsult notice does more damage than its size suggests, and the
damage is why this script has to run BEFORE strip_references_sections.py. In
20 of its 46 occurrences MinerU promoted it to a heading, and MinerU flattens
every heading to level 1 — so a section-scoped drop of "# KEY REFERENCES"
stops dead at the notice and leaves the chapter's key-reference list standing.
Removing the notice line first lets the KEY REFERENCES section run to the next
real heading, as it does in the other 26 chapters.

Line-scoped rather than section-scoped: each notice sits between real
sections, so dropping the "section" under it would take the content that
follows.

Usage:
    python scripts/preprocess/books/strip_page_artifacts.py "Data/GastroenterologyBooks/**/vlm/*.md"

Writes a .md.orig backup next to each file before overwriting it in place
(skipped if a backup already exists, so it's safe to chain after the other
strip_*.py scripts without clobbering their backups).
"""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from mdclean import run_cli

ARTIFACT_LINE_RES = [
    re.compile(r"^#*\s*This page (?:has been )?intentionally left blank\.?\s*$", re.IGNORECASE),
    # Matched on the whole line, so a sentence of prose that merely mentions
    # expertconsult.com cannot be removed -- only the standalone notice.
    re.compile(r"^#*\s*Full references for this chapter can be found on\s+"
               r"www\.expertconsult\.com\.?\s*$", re.IGNORECASE),
]


def strip_page_artifacts(text: str) -> tuple[str, int]:
    out, dropped = [], 0
    for line in text.splitlines(keepends=True):
        if any(r.match(line.strip()) for r in ARTIFACT_LINE_RES):
            dropped += 1
            continue
        out.append(line)
    return "".join(out), dropped


if __name__ == "__main__":
    run_cli(__doc__, strip_page_artifacts, unit="line(s)")
