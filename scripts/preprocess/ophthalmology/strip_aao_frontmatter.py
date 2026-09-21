"""Drop the AAO Preferred Practice Pattern front matter.

Every AAO PPP opens with the same run of non-clinical sections between its
title and its table of contents: the "<SPECIALTY> PREFERRED PRACTICE
PATTERN DEVELOPMENT PROCESS AND PARTICIPANTS" preamble, the authoring panel
and Preferred Practice Patterns Committee rosters, Academy and invited
reviewers, FINANCIAL DISCLOSURES (per-member industry relationships),
Secretary for Quality of Care, and Academy Staff.

Above all of that sits a cover block — copyright and trademark notices, the
Board of Trustees approval date, medical editor, Academy staff and a
correspondence address — as plain text between the title heading and the
first section heading. So rather than enumerate section names (they carry the
specialty and edition years and differ per document), everything from the end
of the leading title headings through to the table-of-contents heading is
dropped. The title headings themselves are kept, since they identify the
document, and the contents block is left to strip_contents_block.py, so the
two scripts can run in either order.

The span is only taken when it contains a "development process and
participants" heading, which is what marks the document as an AAO PPP — this
is a no-op on every other publisher in the corpus. It is also refused if it
would exceed MAX_SPAN_FRACTION of the file.

Usage:
    python scripts/preprocess/ophthalmology/strip_aao_frontmatter.py "Data/Ophthalmology/**/vlm/*.md"

Writes a .md.orig backup next to each file before overwriting it in place
(skipped if a backup already exists, so it's safe to chain after the other
strip_*.py scripts without clobbering their backups).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from mdclean import HEADING_RE, iter_headings, normalize_heading, run_cli

PARTICIPANTS_SUFFIX = "development process and participants"
CONTENTS_NAMES = ("table of contents", "contents", "content")
MAX_SPAN_FRACTION = 0.25


def strip_aao_frontmatter(text: str) -> tuple[str, int, str]:
    lines = text.splitlines(keepends=True)
    headings = list(iter_headings(lines))

    end = next((i for i, _, t in headings if normalize_heading(t) in CONTENTS_NAMES), None)
    if end is None:
        return text, 0, ""

    participants = next((i for i, _, t in headings
                         if i < end and normalize_heading(t).endswith(PARTICIPANTS_SUFFIX)), None)
    if participants is None:
        return text, 0, ""

    start = next((i for i, line in enumerate(lines)
                  if line.strip() and not HEADING_RE.match(line)), None)
    if start is None or start >= end:
        return text, 0, "no front matter between title and contents heading"

    # The cover page interleaves cover images with the title, which MinerU may
    # split across several headings ("PREFERRED PRACTICE PATTERN®" / "Dry Eye" /
    # "Syndrome"). Headings above the participants anchor are title fragments and
    # are kept; everything else in the span is cover and roster boilerplate.
    kept_titles = [lines[i] for i in range(start, participants) if HEADING_RE.match(lines[i])]

    removed = sum(len(l) for l in lines[start:end]) - sum(len(l) for l in kept_titles)
    if text and removed / len(text) > MAX_SPAN_FRACTION:
        return text, 0, f"candidate span {removed / len(text):.0%} of file, refused"

    return "".join(lines[:start] + kept_titles + ["\n"] + lines[end:]), 1, ""


if __name__ == "__main__":
    run_cli(__doc__, strip_aao_frontmatter, unit="front matter block(s)")
