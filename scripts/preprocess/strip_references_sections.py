"""Drop "References"/"Bibliography" sections from MinerU-converted markdown.

Shared across corpora — the reference-heading shapes below occur in both the
ophthalmology and urology guideline sets.

Matches a heading only when its LAST word — after stripping leading numbering
("6.", "11.", "II.1.2.1.1") and trailing colon/page-number OCR noise — is
exactly "reference", "references" or "bibliography": e.g. "References:",
"6. References 58", the textbook per-chapter "# BIBLIOGRAPHY",
and MinerU's page-repeated "{Document Title} PPP: References" all match, but
"Referral pathways for ocular tumours", "Counseling and Referral", and
"Reference Landmarks" (an anatomy heading, last word "Landmarks") do not —
all of which appear in this corpus.

A matched heading and everything nested under it (until the next heading at
the same or a shallower level) is dropped. This handles both patterns seen
in the corpus: references clustered at document end via repeated per-page
headings (AAO PPPs), and many genuine per-subsection reference lists spread
through a long multi-chapter document (the EGS glaucoma guideline).

Usage:
    python scripts/preprocess/strip_references_sections.py "Data/Ophthalmology/**/vlm/*.md"

Writes a .md.orig backup next to each file before overwriting it in place.
"""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mdclean import (
    LEADING_NUMBERING_RE,
    TRAILING_PAGE_NUMBER_RE,
    drop_sections,
    normalize_heading,
    run_cli,
)


TRAILING_QUALIFIER_RE = re.compile(r"\s*(?:\([^)]*\)|\blist\b)\s*$", re.IGNORECASE)


# "Further reading" is a citation list under another name: WGO uses it once in
# the gastroenterology guidelines and Yamada's Handbook ends 36 chapters with
# it. Matched as a whole phrase rather than by last word, so an ordinary
# heading ending in "reading" cannot be caught by accident.
READING_LIST_HEADINGS = {
    "further reading",
    "suggested reading",
    "recommended reading",
}


def is_references_heading(text: str) -> bool:
    if normalize_heading(text) in READING_LIST_HEADINGS:
        return True
    text = LEADING_NUMBERING_RE.sub("", text).strip()
    # "References (Table 1s)" and "Reference list" are reference sections; drop a
    # trailing parenthetical or "list" so the last-word test still sees them.
    # This cannot reach "Reference Landmarks" or "Reference ranges and reference
    # limits", which must survive — neither ends in a parenthetical or "list".
    text = TRAILING_QUALIFIER_RE.sub("", text)
    words = text.split()
    while words and TRAILING_PAGE_NUMBER_RE.match(words[-1]):
        words.pop()
    if not words:
        return False
    return words[-1].lower().rstrip(":.,") in ("reference", "references", "bibliography")


def strip_references(text: str) -> tuple[str, int]:
    return drop_sections(text, is_references_heading)


if __name__ == "__main__":
    run_cli(__doc__, strip_references)
