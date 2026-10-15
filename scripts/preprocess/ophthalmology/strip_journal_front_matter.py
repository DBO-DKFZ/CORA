"""Drop journal-article apparatus from ophthalmology guideline markdown.

Most of the ophthalmology corpus is standalone society documents (AAO PPPs,
EGS, ESCRS, RCOphth), whose apparatus the other scripts already handle. The
2026-10-10 additions are journal articles instead -- EURETINA's DME
(Ophthalmologica, Karger) and neovascular AMD (Br J Ophthalmol, BMJ)
guidelines, and EUGOGO's (Eur J Endocrinol, downloaded from the Amsterdam UMC
repository) -- and they bring a journal's apparatus with them:

1. Repository cover sheet. A Pure repository copy opens with a page of its own:
   repository name, a first copy of the title, DOI/licence/citation lines, then
   "General rights" and "Disclaimer/Complaints regulations" sections. Everything
   from the top of the file to the end of the last cover section goes; the
   article's own title heading comes next and is kept.
2. Publisher logos: image lines above the title heading (BMJ masthead).
3. Author block: the plain text between the title heading and the first
   section heading -- author names with superscript affiliation markers, the
   affiliations, "contributed equally" notes, correspondence and e-mail lines.
   It goes only if EVERY non-blank line in it looks like front matter, so a
   document that opens with an unlabelled abstract keeps it (the
   gastroenterology corpus has such documents; see
   gastroenterology/strip_metadata_sections.py).
4. Declaration sections, dropped with everything nested under them:
   "Correspondence to" (BMJ: holds the address, received/accepted dates, QR
   code, CrossMark and "To cite" lines), "Author affiliations" (BMJ: holds the
   affiliations plus contributors, competing interests, ethics, provenance and
   licence as one run of plain text, as in the BSG documents) and
   "Declaration of interest" (Eur J Endocrinol).
5. Single metadata lines matched anywhere: the Karger copyright line sits
   inside the DME abstract, so it cannot go with a section, and the journal
   name from Eur J Endocrinol's page-1 margin lands just below the EUGOGO
   abstract as two bare lines ("European Journal of" / "Endocrinology").

Each step is gated to its own publisher pattern; on the AAO, EGS, ESCRS and
RCOphth documents the script changes nothing.

Usage:
    python scripts/preprocess/ophthalmology/strip_journal_front_matter.py "Data/Ophthalmology/**/vlm/*.md"

Writes a .md.orig backup next to each file before overwriting it in place
(skipped if a backup already exists, so it's safe to chain after the other
strip_*.py scripts without clobbering their backups).
"""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from mdclean import HEADING_RE, drop_sections, iter_headings, normalize_heading, run_cli

COVER_HEADINGS = {"general rights", "disclaimer/complaints regulations", "take down policy"}
COVER_MAX_FRACTION = 0.10

DECLARATION_HEADINGS = {
    "correspondence to",
    "author affiliations",
    "declaration of interest",
    "declaration of interests",
    "declarations of interest",
    "competing interests",
}

IMAGE_LINE_RE = re.compile(r"^!\[[^\]]*\]\([^)]*\)\s*$")
SUPERSCRIPT_RE = re.compile(r"\$\^\{[^}]*\}\$")
AFFILIATION_RE = re.compile(
    r"department|university|universit|hospital|institut|clinic|klinik|centre|center|school|faculty|unit\b",
    re.IGNORECASE,
)
# Lines that only ever occur in an article's front matter. Each is anchored and
# specific enough that it cannot be a clinical sentence.
FRONT_LINE_RES = [
    re.compile(r"^for numbered affiliations see end of article\.?$", re.IGNORECASE),
    re.compile(r"^\\?\*?\(.*contributed equally.*\)$", re.IGNORECASE),
    re.compile(r"^correspondence$", re.IGNORECASE),
    re.compile(r"^should be addressed to\b", re.IGNORECASE),
    re.compile(r"^e-?mail$", re.IGNORECASE),
    re.compile(r"^\S+@\S+\.\w+$"),
]
MAX_AUTHOR_BLOCK_LINES = 25
# An author line is a run of names, each followed by an affiliation marker, so
# markers are dense; a prose sentence carrying citation superscripts is not.
MAX_WORDS_PER_MARKER = 8

METADATA_LINE_RES = [
    re.compile(r"^©\s*\d{4}\s+S\.\s*Karger AG\b", re.IGNORECASE),
    re.compile(r"^To cite:", re.IGNORECASE),
    re.compile(r"^(?:Received|Accepted|Revised)\s+\d{1,2}\s+\w+\s+\d{4}\s*$", re.IGNORECASE),
    re.compile(r"^CrossMark\s*$", re.IGNORECASE),
    re.compile(r"^European Journal of\s*$"),
    re.compile(r"^Endocrinology\s*$"),
]


def strip_cover_sheet(lines: list[str]) -> tuple[list[str], int]:
    total = sum(len(l) for l in lines)
    covers = [i for i, _, t in iter_headings(lines) if normalize_heading(t) in COVER_HEADINGS]
    if not covers or sum(len(l) for l in lines[:covers[-1]]) > COVER_MAX_FRACTION * total:
        return lines, 0
    end = next((i for i, _, _ in iter_headings(lines) if i > covers[-1]), None)
    if end is None:
        return lines, 0
    return lines[end:], 1


def is_front_line(line: str) -> bool:
    s = line.strip()
    if IMAGE_LINE_RE.match(s) or any(r.match(s) for r in FRONT_LINE_RES):
        return True
    markers = len(SUPERSCRIPT_RE.findall(s))
    if not markers:
        return False
    # Affiliation or footnote: opens with its marker ("$^{a}$ Department of ...").
    if SUPERSCRIPT_RE.match(s.lstrip("\\*")) and (AFFILIATION_RE.search(s) or s.endswith(")")):
        return True
    words = len(SUPERSCRIPT_RE.sub(" ", s).split())
    return markers >= 2 and words / markers <= MAX_WORDS_PER_MARKER


def strip_logos_and_author_block(lines: list[str]) -> tuple[list[str], int]:
    title = next((i for i, _, _ in iter_headings(lines)), None)
    if title is None:
        return lines, 0
    dropped = 0

    above = [l for l in lines[:title] if l.strip()]
    if above and all(IMAGE_LINE_RE.match(l.strip()) for l in above):
        lines, title, dropped = lines[title:], 0, dropped + 1

    start = next((i for i in range(title + 1, len(lines))
                  if lines[i].strip() and not HEADING_RE.match(lines[i])), None)
    if start is None:
        return lines, dropped
    end = next((i for i in range(start, len(lines)) if HEADING_RE.match(lines[i])), len(lines))
    block = [l for l in lines[start:end] if l.strip()]
    if len(block) <= MAX_AUTHOR_BLOCK_LINES and all(is_front_line(l) for l in block):
        lines, dropped = lines[:start] + lines[end:], dropped + 1
    return lines, dropped


def strip_journal_front_matter(text: str) -> tuple[str, int]:
    lines = text.splitlines(keepends=True)
    lines, n_cover = strip_cover_sheet(lines)
    lines, n_front = strip_logos_and_author_block(lines)
    text, n_sections = drop_sections("".join(lines), lambda t: normalize_heading(t) in DECLARATION_HEADINGS)

    out, n_lines = [], 0
    for line in text.splitlines(keepends=True):
        if any(r.match(line.strip()) for r in METADATA_LINE_RES):
            n_lines += 1
            continue
        out.append(line)
    return "".join(out), n_cover + n_front + n_sections + n_lines


if __name__ == "__main__":
    run_cli(__doc__, strip_journal_front_matter, unit="block(s)/line(s)")
