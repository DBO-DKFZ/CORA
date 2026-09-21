"""Drop publisher front matter from MinerU-converted textbook markdown.

A textbook opens with material that is about the book rather than about
medicine: cover pages, the copyright/ISBN/publisher-address block, a
dedication, the preface, and the author's acknowledgements — several
paragraphs of colleagues' names and institutions that will match a great
many retrieval queries without answering any of them.

The block is bounded by the first "body anchor" heading, and there are two
ways to find one. The usual one is a Section, Chapter or Part heading, which
is where the actual content starts. The fallback is for a book whose first
chapter carries no such marker: if the book opens each chapter with a
per-chapter contents block ("# CHAPTER OUTLINE"), then the heading
immediately ABOVE the first of those is the first chapter's title, and front
matter cannot extend past it.

Sleisenger & Fordtran needs the fallback. MinerU emitted a standalone
"# CHAPTER" marker for only 32 of its 46 chapters, and not for chapters 1 or
2, so the first Chapter heading sits 3.75% into the file with two entire
chapters above it — inside MAX_FRONT_MATTER_FRACTION, so the guard would not
have caught the mistake. The outline above chapter 1 puts the anchor where it
belongs. The EARLIER of the two anchors is used, so adding the fallback can
only ever shorten the cut.

A chapter-outline heading is explicitly NOT a body anchor. "chapter outline"
happens to satisfy BODY_ANCHOR_RE, and treating it as the anchor would take
the chapter title on the line above it along with the front matter, leaving
every chunk in chapter 1 with no chapter name.

Everything from the title down to the anchor goes, except the title itself:
the heading lines above the first line of prose are kept, so a title MinerU
split across several headings ("# Comprehensive" / "# OPHTHALMOLOGY")
survives intact while the cover images and plates below it do not.

Three guards, because the anchor is the only thing standing between this and
deleting a chapter:
  - the anchor must sit within MAX_FRONT_MATTER_FRACTION of the file, so a
    book whose first Section heading is genuinely far in is refused rather
    than gutted;
  - at most MAX_FRONT_MATTER_HEADINGS may sit above the anchor. A byte
    fraction alone is too weak: run on Sleisenger & Fordtran with its chapter
    outlines already removed, the anchor lands on chapter 3's "# CHAPTER"
    marker at 3.75% of the file — comfortably inside the fraction guard, and
    two whole chapters would go. Front matter is a dozen headings in every
    book here (14 / 12), a chapter is dozens more (74 above that misfire), so
    the threshold has a wide margin on both sides;
  - if there is no prose above the anchor at all there is no front matter to
    remove, and the file is left alone.

ORDER, and it differs by book — the guards above are what make getting it
wrong safe rather than destructive:
  - Comprehensive Ophthalmology: run strip_contents_block.py FIRST. Its ToC
    group headers look exactly like body anchors ("# SECTION I: ANATOMY,
    PHYSIOLOGY AND DISEASES OF THE EYE"), so on an uncleaned file the cut
    stops at the ToC instead of at the first chapter -- and because the cut
    takes the "# CONTENTS" heading with it, strip_contents_block can no
    longer find the block afterwards and the ToC survives in the output.
  - Sleisenger & Fordtran: run this FIRST. Its anchor is the chapter title
    above chapter 1's outline, and strip_contents_block removes the outline
    that locates it.

Usage:
    python scripts/preprocess/strip_contents_block.py "Data/OphthalmologyBooks/**/vlm/*.md"
    python scripts/preprocess/books/strip_front_matter.py "Data/OphthalmologyBooks/**/vlm/*.md"

    python scripts/preprocess/books/strip_front_matter.py "Data/GastroenterologyBooks/**/vlm/*.md"
    python scripts/preprocess/strip_contents_block.py "Data/GastroenterologyBooks/**/vlm/*.md"

Writes a .md.orig backup next to each file before overwriting it in place
(skipped if a backup already exists, so it's safe to chain after the other
strip_*.py scripts without clobbering their backups).
"""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from mdclean import HEADING_RE, iter_headings, normalize_heading, run_cli

# "Section-I", "Section 1", "CHAPTER", "Chapter 1", "Part II". The numeral is
# optional because MinerU often splits "CHAPTER 1" into two headings. "part\b"
# cannot reach "Parts of the eye" — there is no word boundary inside "parts".
BODY_ANCHOR_RE = re.compile(r"^(?:section|chapter|part)\b[-\s]*[ivxlcm\d]*(?:\s|$)")
# Kept in step with CONTENTS_NAMES in strip_contents_block.py, which removes
# these blocks; here they are only used to locate the first chapter.
CHAPTER_OUTLINE_NAMES = ("chapter outline", "chapter outlines")
MAX_FRONT_MATTER_FRACTION = 0.10
MAX_FRONT_MATTER_HEADINGS = 30


def find_anchor(lines):
    """First line of body content: the earlier of the two anchors, or None."""
    heads = list(iter_headings(lines))
    names = [normalize_heading(h) for _, _, h in heads]

    candidates = [heads[k][0] for k, name in enumerate(names)
                  if BODY_ANCHOR_RE.match(name) and name not in CHAPTER_OUTLINE_NAMES]
    # The chapter title above the first per-chapter outline. k > 0 because an
    # outline with no heading above it says nothing about where chapter 1 starts.
    candidates += [heads[k - 1][0] for k, name in enumerate(names)
                   if name in CHAPTER_OUTLINE_NAMES and k > 0][:1]
    return min(candidates, default=None)


def strip_front_matter(text: str) -> tuple[str, int, str]:
    lines = text.splitlines(keepends=True)
    anchor = find_anchor(lines)
    if not anchor:
        return text, 0, "" if anchor is None else "body anchor is the first line"

    total = len(text)
    position = sum(len(l) for l in lines[:anchor]) / total if total else 0
    if position > MAX_FRONT_MATTER_FRACTION:
        return text, 0, f"first body anchor at {position:.0%} of file, refused"

    heads_above = sum(1 for i, _, _ in iter_headings(lines) if i < anchor)
    if heads_above > MAX_FRONT_MATTER_HEADINGS:
        return text, 0, f"{heads_above} headings above the body anchor, refused"

    first_prose = next((i for i, l in enumerate(lines[:anchor])
                        if l.strip() and not HEADING_RE.match(l)), anchor)
    if first_prose >= anchor:
        return text, 0, "no prose above body anchor"

    # lines[:first_prose] is headings and blanks only, so the title keeps its
    # original spacing and nothing else rides along with it.
    return "".join(lines[:first_prose] + lines[anchor:]), 1, ""


if __name__ == "__main__":
    run_cli(__doc__, strip_front_matter, unit="front matter block(s)")
