"""Drop a textbook's self-assessment question bank, keeping its answer key.

Yamada's Handbook ends with "CHAPTER 44 Questions and Answers": 139 lettered
multiple-choice questions under "# Questions", then their worked answers under
"# Answers". The two halves are worth very different things to a retriever.

A question chunk asserts nothing. "30.1 Which of the following statements
about hemorrhoids is not true? a. ... b. ..." carries no fact a reader could
use, and retrieving it in answer to a clinical query supplies a distractor
where knowledge was wanted. The answer key is the opposite: each entry names
the correct choice and then explains it in clinical prose ("1.1 (b)
Videofluoroscopic swallowing study. The patient's symptoms of coughing and
nasal regurgitation are suggestive of oropharyngeal dysphagia..."), which is
ordinary textbook content that happens to be numbered. So this drops only the
question half.

Not a contamination guard. The question bank was checked against the
gastroenterology evaluation pool and shares no items with it; the near
matches were all stem boilerplate ("Which of the following statements about X
is true?") over different topics and options. This is about retrieval value.

Section-dropping by heading level cannot express this cut: MinerU emits this
book as 1,169 flat level-1 headings, so "# Questions" is followed immediately
by "# Chapter 1 - ..." at the same level and drop_sections would take two
lines. The bank is therefore cut as the range between the two anchors.

Usage:
    python scripts/preprocess/books/strip_self_assessment_questions.py "Data/GastroenterologyBooks/**/vlm/*.md"

Writes a .md.orig backup next to each file before overwriting it in place
(skipped if a backup already exists, so it's safe to chain after the other
strip_*.py scripts without clobbering their backups).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from mdclean import HEADING_RE, normalize_heading, run_cli

OPEN_HEADING = "questions"
CLOSE_HEADING = "answers"

# Below this share of the file the anchors are probably an ordinary section
# named "Questions" rather than a question bank, so the cut is refused.
MAX_BLOCK_FRACTION = 0.25


def strip_self_assessment_questions(text: str) -> tuple[str, int]:
    lines = text.splitlines(keepends=True)
    heads = [
        (i, normalize_heading(m.group(2)))
        for i, line in enumerate(lines)
        if (m := HEADING_RE.match(line))
    ]

    start = next((i for i, name in heads if name == OPEN_HEADING), None)
    if start is None:
        return text, 0
    # The answer key must come after the questions; a document with only one of
    # the two anchors, or with them inverted, is not the shape this expects.
    end = next((i for i, name in heads if name == CLOSE_HEADING and i > start), None)
    if end is None:
        return text, 0

    cut = sum(len(l) for l in lines[start:end])
    if cut > len(text) * MAX_BLOCK_FRACTION:
        return text, 0

    return "".join(lines[:start] + lines[end:]), 1


if __name__ == "__main__":
    run_cli(__doc__, strip_self_assessment_questions, unit="question bank(s)")
