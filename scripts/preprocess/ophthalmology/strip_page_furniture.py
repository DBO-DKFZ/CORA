"""Remove page furniture from the EGS glaucoma guideline's markdown.

The EGS Terminology and Guidelines (6th ed.) in the corpus is the copy
published in the British Journal of Ophthalmology, and MinerU kept two kinds
of per-page print furniture from it:

  - BMJ's download stamp, printed down every page margin and split by MinerU
    into separate lines: "Br J Ophthalmol: first published as ... Downloaded
    from https://bjo.bmj.com/ on ...", "29, 2025 by guest." and "Protected by
    copyright, including for uses related to text and data mining, AI
    training, and similar technologies." -- 76 lines, OCR-varied ("users",
    "All training", "by quest", "blophthalmol", "Br J Optimalmol").
  - The page running header "Part I", which MinerU promoted to a level-1
    heading six times, in the middle of bullet lists and reference lists.

The running headers do real damage, the same way the Journal of Hepatology
headers did in the gastroenterology corpus (see
gastroenterology/strip_running_headers.py): strip_references_sections.py drops
a reference list up to the next heading at the same level, so each fake
"# Part I" stopped the drop and left the rest of the list in the index. This
script therefore has to run BEFORE strip_references_sections.py. Only the
heading LINE goes; the text under it continues the section above and stays.

The bare form is matched exactly ("# Part I", "# Part II", ...). The
guideline's real part headings carry a chapter ("# Part II · Chapter 1",
followed by the chapter title) and are kept.

Usage:
    python scripts/preprocess/ophthalmology/strip_page_furniture.py "Data/Ophthalmology/**/vlm/*.md"

Writes a .md.orig backup next to each file before overwriting it in place
(skipped if a backup already exists, so it's safe to chain after the other
strip_*.py scripts without clobbering their backups).
"""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from mdclean import run_cli

FURNITURE_LINE_RES = [
    re.compile(r"^Br J \w+: first published as\b", re.IGNORECASE),  # OCR: "Optihalmol", "Optimalmol"
    re.compile(r"^Downloaded from https?://bjo\.bmj\.com\b", re.IGNORECASE),
    re.compile(r"^Protected by copyright, including for user?s related to text and data mining\b", re.IGNORECASE),
    re.compile(r"^\d{1,2}[,.]\s*\d{4} by [gq]uest\.?$", re.IGNORECASE),
    re.compile(r"^#\s+Part\s+[IVX]+\s*$"),
]


def strip_page_furniture(text: str) -> tuple[str, int]:
    out, dropped = [], 0
    for line in text.splitlines(keepends=True):
        if any(r.match(line.strip()) for r in FURNITURE_LINE_RES):
            dropped += 1
            continue
        out.append(line)
    return "".join(out), dropped


if __name__ == "__main__":
    run_cli(__doc__, strip_page_furniture, unit="line(s)")
