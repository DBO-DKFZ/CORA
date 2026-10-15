"""Drop the AAO Preferred Practice Pattern sections that every PPP repeats.

Two sections recur near-verbatim across the AAO PPPs: "OBJECTIVES OF
PREFERRED PRACTICE PATTERN GUIDELINES" (what a PPP is, the Academy's
liability disclaimer, the FDA off-label notice) and the appendix "QUALITY OF
OPHTHALMIC CARE CORE CRITERIA" (the Academy's professional-conduct rules:
records, consent, competence, coverage). Measured 2026-10-10 on the nine PPPs
in the corpus, consecutive 8-word runs overlap 0.91 and 0.87 on average
between documents, against ~0.00 for every clinical section. Neither carries
anything about an eye disease, so the index held nine and eight copies of
text that can match a query without ever answering one.

"METHODS AND KEY TO RATINGS" is just as repetitive (0.82) but deliberately
kept: it defines the SIGN/GRADE ratings ("[I+, Good, Strong]") that every
recommendation in the document carries, as the urology corpus keeps the EAU
methods chapter for the same reason.

Matching is exact on the normalized heading, with the registered-trademark
sign and an "APPENDIX <n>." prefix folded away, so the table-of-contents
entries for these sections ("APPENDIX 1. QUALITY OF ... CRITERIA ......P28")
do not match and are left to strip_contents_block.py. Each match is dropped
with everything nested under it, up to the next heading at the same or a
shallower level.

Usage:
    python scripts/preprocess/ophthalmology/strip_aao_boilerplate_sections.py "Data/Ophthalmology/**/vlm/*.md"

Writes a .md.orig backup next to each file before overwriting it in place
(skipped if a backup already exists, so it's safe to chain after the other
strip_*.py scripts without clobbering their backups).
"""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from mdclean import drop_sections, normalize_heading, run_cli

APPENDIX_PREFIX_RE = re.compile(r"^appendix\s+\d+\s*[.:]?\s*", re.IGNORECASE)
AAO_BOILERPLATE_HEADINGS = {
    "objectives of preferred practice pattern guidelines",
    "quality of ophthalmic care core criteria",
}


def is_aao_boilerplate_heading(text: str) -> bool:
    name = APPENDIX_PREFIX_RE.sub("", normalize_heading(text.replace("®", "")))
    return re.sub(r"\s+", " ", name).strip() in AAO_BOILERPLATE_HEADINGS


def strip_aao_boilerplate_sections(text: str) -> tuple[str, int]:
    return drop_sections(text, is_aao_boilerplate_heading)


if __name__ == "__main__":
    run_cli(__doc__, strip_aao_boilerplate_sections)
