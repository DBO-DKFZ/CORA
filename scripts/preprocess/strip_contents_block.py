"""Drop the table-of-contents block from guideline markdown.

Shared across corpora. Matching a ToC entry against its later real heading
(as urology/strip_toc_sections.py does for the EAU set) does not generalise:
across publishers MinerU renders ToCs inconsistently. AAO PPPs interleave
page-marked plain-text entries with unmarked "# SECTION I." group headers;
EGS, RCOphth/RCPCH, WGO and NICE documents mix heading and plain-text
entries; page numbers appear as dot leaders ("....P57"), as "P145", as a bare
trailing integer, or not at all.

So the block is found as a RUN rather than by its boundary: from the contents
heading, scan forward remembering the last line that looked like an entry,
and end the block after it once MAX_PROSE_GAP consecutive non-entry lines
have gone by. That tolerates unmarked group headers inside a ToC, and it also
absorbs the list-of-figures and list-of-tables blocks that follow the ToC in
WGO and EGS documents, while still stopping when real prose begins.

A line counts as an entry if it carries a page marker, or — for the WGO
documents whose ToC has no page numbers at all — if it is a short non-heading
line opening with a section number ("2 Methodology and literature review").
That second rule deliberately excludes headings: the body heading right below
such a ToC is itself numbered ("# 1 Introduction"), and treating it as an
entry would run the block on into the document.

A bare trailing integer only counts on a short label line — prose routinely
ends in a number ("...between 2013 and 2019") and would otherwise keep the
run alive. As a backstop each block is refused if it alone would exceed
MAX_BLOCK_FRACTION of the file.

EVERY contents heading is processed, not just the first. A guideline has one
table of contents, but a textbook has one per chapter: Sleisenger & Fordtran
opens each of its 46 chapters with a "# CHAPTER OUTLINE" block, ~40 page-
numbered entries that are the same retrieval liability as a book-level ToC
repeated 46 times. Across the ophthalmology, urology and gastroenterology
guideline sets no document has more than one real contents block, so scanning
for all of them changes nothing there.

Usage:
    python scripts/preprocess/strip_contents_block.py "Data/Gastroenterology/**/vlm/*.md"

Writes a .md.orig backup next to each file before overwriting it in place
(skipped if a backup already exists, so it's safe to chain after the other
strip_*.py scripts without clobbering their backups).
"""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mdclean import HEADING_RE, iter_headings, normalize_heading, run_cli

# "chapter outline" is the ESCRS refractive guideline's name for its ToC.
CONTENTS_NAMES = ("table of contents", "contents", "content", "chapter outline")
# The contents heading can itself carry a dot leader and page number, because
# MinerU promotes the ToC's own first entry to a heading:
# "# Chapter outline ...... 2".
CONTENTS_TRAILER_RE = re.compile(r"\s*\.{2,}\s*P?\s*\d*\s*$", re.IGNORECASE)
DOT_LEADER_RE = re.compile(r"\.{2,}\s*P?\s*\d+\s*$|\s+P\d{1,4}\s*$", re.IGNORECASE)
BARE_NUMBER_RE = re.compile(r"\s+\d{1,4}\s*$")
SECTION_NUMBER_RE = re.compile(r"^\s*\d{1,2}(?:\.\d{1,2})*[.)]?\s+\S")
MAX_LABEL_WORDS = 15
MAX_PROSE_GAP = 5
MAX_BLOCK_FRACTION = 0.25


def is_entry(line: str) -> bool:
    m = HEADING_RE.match(line)
    body = (m.group(2) if m else line).strip()
    if DOT_LEADER_RE.search(body):
        return True
    if len(body.split()) > MAX_LABEL_WORDS:
        return False
    if BARE_NUMBER_RE.search(body):
        return True
    return not m and bool(SECTION_NUMBER_RE.match(body))


def is_contents_heading(text: str) -> bool:
    return normalize_heading(CONTENTS_TRAILER_RE.sub("", text)) in CONTENTS_NAMES


def block_end(lines: list[str], start: int) -> int:
    """Index one past the contents block opened by the heading at `start`."""
    last_entry, gap = start, 0
    for i in range(start + 1, len(lines)):
        if not lines[i].strip():
            continue
        if is_entry(lines[i]):
            last_entry, gap = i, 0
        elif (gap := gap + 1) >= MAX_PROSE_GAP:
            break

    end = last_entry + 1
    while end < len(lines) and not lines[end].strip():
        end += 1
    return end


def strip_contents_block(text: str) -> tuple[str, int, str]:
    lines = text.splitlines(keepends=True)
    starts = [i for i, _, t in iter_headings(lines) if is_contents_heading(t)]
    if not starts:
        return text, 0, ""

    # A block can swallow the heading that opens the next one -- the ToC's own
    # first entry is often promoted to a heading ("# Chapter outline ...... 2")
    # -- so a start already inside the previous block is skipped rather than
    # reprocessed. Working back to front keeps earlier indices valid as lines
    # are removed.
    keep, limit = [], len(lines)
    for start in reversed(starts):
        if start >= limit:
            continue
        keep.append((start, min(block_end(lines, start), limit)))
        limit = start

    dropped, refused = 0, 0
    for start, end in keep:
        removed = sum(len(l) for l in lines[start:end])
        if text and removed / len(text) > MAX_BLOCK_FRACTION:
            refused += 1
            continue
        del lines[start:end]
        dropped += 1

    note = f"{refused} candidate block(s) over {MAX_BLOCK_FRACTION:.0%} of file, refused" if refused else ""
    return "".join(lines), dropped, note


if __name__ == "__main__":
    run_cli(__doc__, strip_contents_block, unit="contents block(s)")
