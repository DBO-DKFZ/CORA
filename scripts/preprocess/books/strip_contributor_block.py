"""Drop the contributor roster from MinerU-converted textbook markdown.

A multi-author textbook opens with a roster of everyone who wrote a chapter:
one heading per contributor ("# Benjamin N. Breyer, MD, MAS, FACS") followed
by their title, department, institution and city. In Smith & Tanagho that is
59 entries over 609 lines. It is the same failure mode as a back-of-book
index — dense proper nouns and institution names that match a great many
clinical queries while answering none of them — except that here every entry
also names a real person, so retrieving it can put a physician's name next to
a clinical claim they did not make.

It cannot be removed with drop_sections. MinerU flattens every heading to
level 1, so the contributor headings are SIBLINGS of "# Contributors" rather
than nested under it, and a section-scoped drop would stop at the first name
and remove two lines.

So the block is bounded by CONTENT, in the same spirit as strip_back_index:
starting at the "# Contributors" heading, headings are consumed for as long
as they keep matching the credentialed-name shape, and the block ends at the
first heading that does not. Nothing about how late the heading sits or what
follows it is trusted.

The shape is narrow: a comma, a 2-4 word capitalised name before the first
comma, and every comma-separated part after it a degree or fellowship token
("MD", "PhD", "RN", "WOCN", "PharmD", "ScD (Hon)", "FRCS(E)(Hon)") or a
generational suffix ("Jr.", "III"). On the corpus this was written for it
matches all 59 roster headings, stops exactly on the "# Preface" that follows
them, and matches ZERO of the other 2,384 headings in the book — so a chapter
cannot be mistaken for a roster. MAX_BLOCK_FRACTION is a second backstop on
the size of the cut, and a roster shorter than MIN_ENTRIES is left alone on
the grounds that it is probably not a roster.

Chapter author bylines are unaffected: they sit in prose under the chapter
heading, not in a heading of their own.

Usage:
    python scripts/preprocess/books/strip_contributor_block.py "Data/UrologyBooks/**/vlm/*.md"

Writes a .md.orig backup next to each file before overwriting it in place
(skipped if a backup already exists, so it's safe to chain after the other
strip_*.py scripts without clobbering their backups).
"""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from mdclean import iter_headings, normalize_heading, run_cli

ROSTER_NAMES = ("contributors", "contributing authors", "list of contributors")

# One credential or generational suffix: "MD", "PhD", "WOCN", "PharmD", "ScD (Hon)",
# "FRCS(E)(Hon)", "Jr.", "III". Requires either a trailing capital or an all-caps
# run, so an ordinary lowercase word cannot pass as a degree.
CREDENTIAL_RE = re.compile(
    r"^(?:[A-Z][A-Za-z]{0,6}[A-Z]|[A-Z]{2,7}|Jr\.?|Sr\.?|I{1,3}|IV)"
    r"(?:\s*\([A-Za-z]{1,5}\))*\.?$"
)
MAX_HEADING_LEN = 70
MIN_ENTRIES = 5
MAX_BLOCK_FRACTION = 0.15


def is_contributor_heading(text: str) -> bool:
    text = text.strip()
    if len(text) > MAX_HEADING_LEN or "," not in text:
        return False
    parts = [p.strip() for p in text.split(",")]
    if len(parts) < 2:
        return False
    if not all(CREDENTIAL_RE.match(p) for p in parts[1:]):
        return False
    name = parts[0].split()
    return 2 <= len(name) <= 4 and all(w[:1].isupper() for w in name if w)


def strip_contributor_block(text: str) -> tuple[str, int, str]:
    lines = text.splitlines(keepends=True)
    heads = list(iter_headings(lines))

    start = next((k for k, (_, _, t) in enumerate(heads)
                  if normalize_heading(t) in ROSTER_NAMES), None)
    if start is None:
        return text, 0, "no contributor roster heading"

    end = len(heads)
    for k in range(start + 1, len(heads)):
        if not is_contributor_heading(heads[k][2]):
            end = k
            break
    entries = end - start - 1
    if entries < MIN_ENTRIES:
        return text, 0, f"only {entries} credentialed heading(s) after the roster heading"

    first_line = heads[start][0]
    last_line = heads[end][0] if end < len(heads) else len(lines)
    cut = sum(len(l) for l in lines[first_line:last_line])
    fraction = cut / len(text) if text else 0
    if fraction > MAX_BLOCK_FRACTION:
        return text, 0, f"roster would be {fraction:.0%} of file, refused"

    return ("".join(lines[:first_line] + lines[last_line:]), 1,
            f"{entries} contributor entries")


if __name__ == "__main__":
    run_cli(__doc__, strip_contributor_block, unit="contributor roster(s)")
