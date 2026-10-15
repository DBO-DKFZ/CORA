"""Drop unheaded per-chapter outlines, and the front matter above chapter 1.

Written for Kanski's Clinical Ophthalmology (8th ed.). Each of its 21
chapters opens with an outline -- 8 to 105 page-numbered entries such as
"# PTOSIS 38" or "Chalazion 3" -- that, unlike Sleisenger & Fordtran's, has no
"# CHAPTER OUTLINE" heading above it, so strip_contents_block.py cannot find
it. MinerU also emitted the chapter TITLE inconsistently: "# Eyelids" for
most chapters, nothing at all for Cornea and Uveitis, "# Trauma 21" for the
last one, a bare "# 1" number heading for 8 of the 21, and a stray "# Chapter"
for 2. So neither titles nor numbers can anchor the cut.

The anchor is the book's own table of contents instead. It gives every
chapter's first page ("# 2 Lacrimal drainage system....63"), so an outline is
recognised by CONTENT: a run of short entries whose page numbers never
decrease, all fall inside ONE chapter's page range, and start within its
first pages. Body text does not produce that: a heading such as
"# Neurofibromatosis type 1" parses as an entry for page 1, but it cannot sit
in the same run as "CLASSIFICATION 396", so it is trimmed off the run and
stays. Up to MAX_GAP non-entry lines may sit inside a run, which absorbs
entries MinerU wrapped over two lines ("UVEITIS IN" / "SPONDYLOARTHROPATHIES
404"). Above a run, bare chapter-number and "Chapter" markers and an all-caps
fragment of a wrapped first entry go with it; the chapter title stays, since
it names the chapter for every chunk below it.

Front matter is cut in the same pass, because its end is defined by the
first outline: everything between the leading title headings and chapter 1's
title (dedication, copyright, notices, contents, preface, list of
abbreviations) goes. The abbreviations table is dropped too, unlike Khurana's
and Yamada's: it is one dense chunk of terms and expansions, and against 150
of the retrieval agent's real sub-queries it reached the top 10 for 18 and
ranked first for 4 (user decision, 2026-10-10).
books/strip_front_matter.py cannot do this here -- the book has no Section,
Chapter or Part headings, and the first heading it would take as an anchor
sits 72% into the file, which its guard rightly refuses.

Guards: the contents page must list at least MIN_CHAPTERS consecutively
numbered chapters; an outline needs MIN_ENTRIES entries; outlines must be
found for at least MIN_CHAPTER_SHARE of the chapters, or none is removed; the
front matter cut must end within MAX_FRONT_MATTER_FRACTION of the file. An
entry whose label ends in a comma ("cohort study versus, 784") is a
back-of-book index line, not an outline entry: on Smith & Tanagho's
uncleaned file, short alphabetical index runs otherwise pass the page-range
test by chance (12 runs, all in the index). With both rules the script
changes nothing on Smith & Tanagho, Yamada or Khurana.

Usage:
    python scripts/preprocess/books/strip_outlines_and_front_matter.py "Data/OphthalmologyBooks/**/vlm/*.md"

Run it BEFORE strip_contents_block.py, which would remove the contents page
this script reads.

Writes a .md.orig backup next to each file before overwriting it in place
(skipped if a backup already exists, so it's safe to chain after the other
strip_*.py scripts without clobbering their backups).
"""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from mdclean import HEADING_RE, iter_headings, normalize_heading, run_cli

CONTENTS_NAMES = ("contents", "table of contents")
TOC_CHAPTER_RE = re.compile(r"^(?:#\s+)?(\d{1,2})\s+(.+?)(?:\s*\.{2,}\s*|\s+)(\d{1,4})\s*$")
TOC_INDEX_RE = re.compile(r"^(?:#\s+)?index(?:\s*\.{2,}\s*|\s+)(\d{1,4})\s*$", re.IGNORECASE)
TOC_SCAN_LINES = 1000
# An entry: a short label containing a letter, then a page number, after a
# dot leader or a space. A bare "# 12" is a chapter marker, not an entry.
ENTRY_RE = re.compile(r"^(?:#\s+)?(?P<label>.*?[A-Za-z].*?)(?:\s*\.{2,}\s*|\s+)(?P<page>\d{1,4})\s*$")
MARKER_RE = re.compile(r"^#\s+(?:chapter|\d{1,2})\s*$", re.IGNORECASE)
CAPS_FRAGMENT_RE = re.compile(r"^(?:#\s+)?[A-Z][A-Z ,&'/\-]{2,60}$")
MAX_LABEL_WORDS = 15
MAX_GAP = 2
MIN_ENTRIES = 5
MIN_CHAPTERS = 5
MIN_CHAPTER_SHARE = 0.5
START_SLACK_PAGES = 3
MAX_MARKERS_ABOVE = 4
MAX_FRONT_MATTER_FRACTION = 0.05


def entry_page(line: str):
    s = line.strip()
    if not s or s[0] in "!<|":
        return None
    m = ENTRY_RE.match(s)
    if not m or len(m.group("label").split()) > MAX_LABEL_WORDS or m.group("label").endswith(","):
        return None
    return int(m.group("page"))


def chapter_ranges(lines: list[str]):
    """[(first_page, end_page)] per chapter, from the book's contents page."""
    start = next((i for i, _, t in iter_headings(lines) if normalize_heading(t) in CONTENTS_NAMES), None)
    if start is None:
        return []
    firsts, end = [], None
    for line in lines[start + 1:start + TOC_SCAN_LINES]:
        s = line.strip()
        if m := TOC_CHAPTER_RE.match(s):
            if int(m.group(1)) == len(firsts) + 1:
                firsts.append(int(m.group(3)))
        elif (m := TOC_INDEX_RE.match(s)) and firsts:
            end = int(m.group(1))
            break
    if len(firsts) < MIN_CHAPTERS or firsts != sorted(firsts):
        return []
    ends = firsts[1:] + [end if end else 10 ** 6]
    return list(zip(firsts, ends))


def prev_nonblank(lines: list[str], i: int):
    i -= 1
    while i >= 0 and not lines[i].strip():
        i -= 1
    return i if i >= 0 else None


def find_outlines(lines: list[str], ranges) -> list[tuple[int, int]]:
    """(first_line, last_line) of each outline, markers above it included."""
    chapter_of = lambda p: next((k for k, (a, b) in enumerate(ranges) if a <= p < b), None)
    blocks, i = [], 0
    while i < len(lines):
        page = entry_page(lines[i])
        if page is None:
            i += 1
            continue
        run, last, gap, j = [(i, page)], page, 0, i + 1
        while j < len(lines):
            if lines[j].strip():
                p = entry_page(lines[j])
                if p is not None and p >= last:
                    run.append((j, p))
                    last, gap = p, 0
                else:
                    gap += 1
                    if gap > MAX_GAP:
                        break
            j += 1
        i = run[-1][0] + 1

        k = chapter_of(run[-1][1])
        if k is None:
            continue
        first, end = ranges[k]
        while run and not first <= run[0][1] < end:
            run.pop(0)
        if len(run) < MIN_ENTRIES or run[0][1] > first + START_SLACK_PAGES:
            continue

        top = run[0][0]
        for _ in range(MAX_MARKERS_ABOVE):
            t = prev_nonblank(lines, top)
            if t is None:
                break
            s = lines[t].strip()
            if MARKER_RE.match(s) or (CAPS_FRAGMENT_RE.match(s) and entry_page(s) is None):
                top = t
            else:
                break
        blocks.append((top, run[-1][0]))
    return blocks


def strip_outlines_and_front_matter(text: str) -> tuple[str, int, str]:
    lines = text.splitlines(keepends=True)
    ranges = chapter_ranges(lines)
    if not ranges:
        return text, 0, "no numbered contents page"
    blocks = find_outlines(lines, ranges)
    if not blocks:
        return text, 0, "no chapter outlines found"
    if len(blocks) < MIN_CHAPTER_SHARE * len(ranges):
        return text, 0, f"outlines for only {len(blocks)}/{len(ranges)} chapters, refused"

    drop = set()
    for top, bottom in blocks:
        drop.update(range(top, bottom + 1))
        # A stray "# Chapter" above the chapter title belongs to the marker too.
        title = prev_nonblank(lines, top)
        above = prev_nonblank(lines, title) if title is not None else None
        if above is not None and MARKER_RE.match(lines[above].strip()):
            drop.add(above)

    # Front matter: chapter 1's title is the heading right above the first outline.
    front, note = 0, ""
    anchor = prev_nonblank(lines, blocks[0][0])
    start = next((i for i, l in enumerate(lines) if l.strip() and not HEADING_RE.match(l)), None)
    if anchor is None or not HEADING_RE.match(lines[anchor]) or start is None or start >= anchor:
        note = "no chapter title above the first outline; front matter left alone"
    else:
        if sum(len(l) for l in lines[:anchor]) <= MAX_FRONT_MATTER_FRACTION * len(text):
            drop.update(range(start, anchor))
            front = 1
        else:
            note = "front matter cut refused: too far into the file"

    kept = [l for i, l in enumerate(lines) if i not in drop]
    return "".join(kept), len(blocks) + front, note


if __name__ == "__main__":
    run_cli(__doc__, strip_outlines_and_front_matter, unit="outline/front matter block(s)")
