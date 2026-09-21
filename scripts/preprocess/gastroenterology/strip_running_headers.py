"""Demote MinerU's page running-headers from headings back into body text.

The Journal of Hepatology prints a running header on every page — the journal
name on one side, "Clinical Practice Guidelines" on the other — and MinerU's
VLM reads those as level-1 headings. In the older EASL PDFs (2016-2017, before
the journal changed its page furniture) they land dozens of times per
document, mid-paragraph, splitting continuous prose into fake sections.

That is not merely cosmetic: it breaks strip_references_sections.py. A
reference list is dropped from its "# References" heading up to the next
heading at the same or a shallower level, and a running header interleaved
through the citations IS such a heading, so the drop stops at the first one
and the rest of the list survives. On the gallstones guideline that left 610
citation lines in place and removed 0.8% of the file instead of ~30%. This
script must therefore run BEFORE strip_references_sections.py.

Only the heading LINE is removed; the text beneath it stays. That is
deliberate — the content under a running header is the continuation of the
real section above it, so dropping the section would delete clinical prose.
It also means the one non-header use of this name survives intact: newer EASL
PDFs append a corrigendum introduced by "# Journal of Hepatology", whose body
(the corrected table) is real content and is left where it is.

Usage:
    python scripts/preprocess/gastroenterology/strip_running_headers.py "Data/Gastroenterology/**/vlm/*.md"

Writes a .md.orig backup next to each file before overwriting it in place
(skipped if a backup already exists, so it's safe to chain after the other
strip_*.py scripts without clobbering their backups).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from mdclean import HEADING_RE, normalize_heading, run_cli

# Matched exactly on the normalized heading, so real headings that merely
# contain these words are untouched: every EASL document's own title reads
# "EASL Clinical Practice Guidelines on <topic>", never the bare name.
RUNNING_HEADERS = {
    "journal of hepatology",
    "clinical practice guidelines",
}


def strip_running_headers(text: str) -> tuple[str, int]:
    out = []
    dropped = 0
    for line in text.splitlines(keepends=True):
        m = HEADING_RE.match(line)
        if m and normalize_heading(m.group(2)) in RUNNING_HEADERS:
            dropped += 1
            continue
        out.append(line)
    return "".join(out), dropped


if __name__ == "__main__":
    run_cli(__doc__, strip_running_headers, unit="heading(s)")
