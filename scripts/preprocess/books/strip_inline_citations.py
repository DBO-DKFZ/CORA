"""Remove unheaded journal-citation lines from MinerU-converted textbook markdown.

strip_references_sections.py takes reference lists that sit under a heading
("# BIBLIOGRAPHY", "# References"). Smith & Tanagho also ends many
subsections with a short reference list carrying NO heading of its own, so a
section-scoped drop cannot see them: after the headed bibliographies are
removed, 1,073 such lines remain, 5.2% of the file, clustered into ~200 runs.

They are the same retrieval liability as a back-of-book index — author
surnames, journal titles and article titles, densely packed with clinical
vocabulary that matches queries while answering none of them. An article
titled "Treatment of girls with urethral prolapse" will be retrieved for a
question about urethral prolapse and contribute nothing but a reference.

Line-scoped rather than section-scoped, and matched on the citation's own
shape rather than on position: a line must BOTH

  - begin with an author in the book's citation style — surname followed by
    initials, then a comma, " et al" or " and " ("Gill IS, et al:",
    "Toppari J, Kaleva M:", "Sanda MG, Feng Z, Howard DH, et al:"); AND
  - carry a locator — a "year;volume:page" run or a "[PMID: ...]" tag.

Requiring both is what makes this safe. Prose does not open with a surname
and initials, and a sentence that happens to name a year does not also carry
a volume:page pair. On the corpus this was written for, all 1,073 matches are
citations under inspection of the shortest, a random sample, and the subset
whose journal name is unrecognisable — no clinical sentence matched.

In-text parenthetical citations are deliberately untouched: "(Avisse et al,
2000; O'Donoghue et al, 2010)" sits inside a sentence, and the author pattern
is anchored to the start of the line, so the sentence around it survives
whole. Only a citation standing as its own line is removed.

Usage:
    python scripts/preprocess/strip_references_sections.py "Data/UrologyBooks/**/vlm/*.md"
    python scripts/preprocess/books/strip_inline_citations.py "Data/UrologyBooks/**/vlm/*.md"

Writes a .md.orig backup next to each file before overwriting it in place
(skipped if a backup already exists, so it's safe to chain after the other
strip_*.py scripts without clobbering their backups).
"""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from mdclean import run_cli

# "Gill IS, et al:" / "Toppari J, Kaleva M:" / "O'Donoghue PM et al:" / "Meng M, Green K, Turek PJ:"
AUTHOR_RE = re.compile(r"^[A-Z][A-Za-z'\-]+ [A-Z]{1,3}(?:,| et al| and )")
# "2005;173(6):1903" / "1997;158:1543" / "[PMID: 16837825]"
LOCATOR_RE = re.compile(r"\[PMID:\s*\d+\]|\b(?:19|20)\d\d;\s*\d+.{0,12}:\s*\d+")


def is_citation_line(line: str) -> bool:
    line = line.strip()
    if not line or line.startswith("#"):
        return False
    return bool(AUTHOR_RE.match(line) and LOCATOR_RE.search(line))


def strip_inline_citations(text: str) -> tuple[str, int]:
    out, dropped = [], 0
    for line in text.splitlines(keepends=True):
        if is_citation_line(line):
            dropped += 1
            continue
        out.append(line)
    return "".join(out), dropped


if __name__ == "__main__":
    run_cli(__doc__, strip_inline_citations, unit="citation line(s)")
