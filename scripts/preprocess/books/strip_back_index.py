"""Drop the back-of-book index from MinerU-converted textbook markdown.

An alphabetical index is the worst possible retrieval content: a few thousand
keyword-and-page-number fragments ("Dermoids / conjunctival, 86 / orbital,
393") that are semantically dense enough to match almost any clinical query
and carry no answer to any of them. It is small in bytes and large in damage.

An index has to be cut to end of file rather than dropped as a section: its
"# A" ... "# Z" letter headings sit at the same level as the index heading
itself in MinerU output, so a section-scoped drop would stop at "# A" and
remove two lines. Truncating to EOF is the primitive that fails worst when it
misfires, so the cut is not authorised by the heading name or by how late the
heading sits — it is authorised by CONTENT: the block is only removed once
most of its lines are shown to look like index entries.

That test discriminates sharply. In the corpus this was written for, 93% of
the index block's lines end in page numbers against 0% for equal-sized slices
of body text, so the MIN_ENTRY_RATIO threshold has a wide margin on both
sides and a chapter cannot be mistaken for an index. MAX_INDEX_FRACTION is a
second backstop on the size of the cut.

The last matching heading is used, so a cross-reference to the index earlier
in the book cannot trigger the cut.

Usage:
    python scripts/preprocess/books/strip_back_index.py "Data/OphthalmologyBooks/**/vlm/*.md"

Writes a .md.orig backup next to each file before overwriting it in place
(skipped if a backup already exists, so it's safe to chain after the other
strip_*.py scripts without clobbering their backups).
"""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from mdclean import iter_headings, normalize_heading, run_cli

INDEX_NAMES = ("index", "subject index", "author index", "general index")
# "Diplopia, 320, 331, 333, 463" / "retinal, 269-272" / "Descemetocele, 97"
INDEX_ENTRY_RE = re.compile(r"[,\s]\d+(?:[-–]\d+)?(?:\s*,\s*\d+(?:[-–]\d+)?)*\s*$")
MIN_ENTRY_LINES = 50
MIN_ENTRY_RATIO = 0.6
MAX_INDEX_FRACTION = 0.25


def strip_back_index(text: str) -> tuple[str, int, str]:
    lines = text.splitlines(keepends=True)
    starts = [i for i, _, t in iter_headings(lines)
              if normalize_heading(t) in INDEX_NAMES]
    if not starts:
        return text, 0, ""
    start = starts[-1]

    block = lines[start + 1:]
    body = [l.strip() for l in block if l.strip() and not l.lstrip().startswith("#")]
    if len(body) < MIN_ENTRY_LINES:
        return text, 0, f"index candidate has only {len(body)} content line(s), refused"

    ratio = sum(bool(INDEX_ENTRY_RE.search(l)) for l in body) / len(body)
    if ratio < MIN_ENTRY_RATIO:
        return text, 0, f"only {ratio:.0%} of candidate lines look like index entries, refused"

    fraction = sum(len(l) for l in lines[start:]) / len(text) if text else 0
    if fraction > MAX_INDEX_FRACTION:
        return text, 0, f"index candidate {fraction:.0%} of file, refused"

    return "".join(lines[:start]), 1, f"{ratio:.0%} entry lines"


if __name__ == "__main__":
    run_cli(__doc__, strip_back_index, unit="index block(s)")
