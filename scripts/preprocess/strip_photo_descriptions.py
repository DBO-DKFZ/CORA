"""Drop MinerU's auto-generated photo descriptions from converted markdown.

MinerU follows each figure's image link with a <details> block describing the
figure, typed by its <summary>: mermaid code for a flowchart, a data table for
a chart, the extracted labels for a text_image, and for a natural_image -- a
photograph -- a one-line description written by MinerU's own vision model:
"Fundus photograph showing retinal blood vessels and optic disc (no text or
symbols present)". That line is not the document's text and carries no
clinical content (the document's own caption, "Fig. 14.3 ...", is a separate
line and stays), yet it is full of the words clinical queries use: fundus,
retina, optic disc, cornea.

In a photo-heavy book this adds up. Kanski's Clinical Ophthalmology has 2,423
of them, about 257k characters of machine description; in the Smith & Tanagho
and Yamada books all <details> blocks together are 3-4% of the text, in Kanski
15.7%. The reader-study pipeline already throws them away
(scripts/reader_study/01_sample_questions.py, FigureHandler._transcription),
so this only changes what the retriever and the answering model see.

Only natural_image blocks go. The image link above each one is kept, so the
reader-study PDFs still show the photograph, and so are the blocks that
transcribe real content (flowchart, line/scatter/bar charts, text_image
labels). Blocks are matched from <details> to the first </details>; MinerU
never nests them, and a block that would contain another <details> is left
alone.

Applied to the ophthalmology corpus (2026-10-10). The urology and
gastroenterology corpora were indexed with these descriptions kept.

Usage:
    python scripts/preprocess/strip_photo_descriptions.py "Data/OphthalmologyBooks/**/vlm/*.md"

Writes a .md.orig backup next to each file before overwriting it in place
(skipped if a backup already exists, so it's safe to chain after the other
strip_*.py scripts without clobbering their backups).
"""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mdclean import run_cli

# The leading \n\s* takes the blank line between the image link and the block,
# so the caption ends up one blank line below the image, as in MinerU's output.
PHOTO_DESCRIPTION_RE = re.compile(
    r"\n\s*<details>\s*<summary>\s*natural_image\s*</summary>(?P<body>.*?)</details>",
    re.DOTALL,
)


def strip_photo_descriptions(text: str) -> tuple[str, int]:
    dropped = 0

    def _drop(m: re.Match) -> str:
        nonlocal dropped
        if "<details>" in m.group("body"):
            return m.group(0)
        dropped += 1
        return ""

    return PHOTO_DESCRIPTION_RE.sub(_drop, text), dropped


if __name__ == "__main__":
    run_cli(__doc__, strip_photo_descriptions, unit="photo description(s)")
