"""Drop the trailing non-clinical sections of AAO Preferred Practice Patterns.

AAO PPPs close with the PubMed search strategies used to build the guideline
("LITERATURE SEARCHES FOR THIS PPP" — pages of raw MeSH query strings) and a
catalogue of Academy products ("RELATED ACADEMY MATERIALS" and its children:
Basic and Clinical Science Course, Focal Points, patient education handouts).
None of it is clinical content, and it runs to the end of the file.

The clinically useful appendices (glossary, ICD codes, ocular surface dye
staining, systemic antibiotic therapy) sit ABOVE these sections in every file
checked, so truncating from the first match keeps them.

Heading numbering varies — the same section is "LITERATURE SEARCHES FOR THIS
PPP" in one document and "APPENDIX 3. LITERATURE SEARCHES FOR THIS PPP" in
another — so an "APPENDIX <n>." prefix is folded away before matching.
mdclean.truncate_from applies its usual position gate, ignoring a match in
the first half of a document.

Usage:
    python scripts/preprocess/ophthalmology/strip_tail_sections.py "Data/Ophthalmology/**/vlm/*.md"

Writes a .md.orig backup next to each file before overwriting it in place
(skipped if a backup already exists, so it's safe to chain after the other
strip_*.py scripts without clobbering their backups).
"""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from mdclean import normalize_heading, run_cli, truncate_from

APPENDIX_PREFIX_RE = re.compile(r"^appendix\s+\d+\s*[.:]?\s*", re.IGNORECASE)
TAIL_HEADINGS = {
    "literature searches for this ppp",
    "related academy materials",
    "suggested reading",
    "suggested reading and resources",
}


def is_tail_heading(text: str) -> bool:
    return APPENDIX_PREFIX_RE.sub("", normalize_heading(text)) in TAIL_HEADINGS


def strip_tail_sections(text: str) -> tuple[str, int, str]:
    return truncate_from(text, is_tail_heading)


if __name__ == "__main__":
    run_cli(__doc__, strip_tail_sections, unit="tail block(s)")
