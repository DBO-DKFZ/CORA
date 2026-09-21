"""Drop administrative boilerplate sections from guideline markdown.

Shared across corpora. Guideline documents carry non-clinical declarations —
conflict of interest, citation instructions, copyright terms — that are pure
retrieval noise wherever they appear.

Each matching heading is dropped along with everything nested under it, up to
the next heading at the same or a shallower level. An earlier version of this
script instead truncated from the first match through end of file, on the
theory that these sections always close a document. They do in the EAU
guidelines, but not elsewhere: the ESCRS recommendations declare conflicts in
their front matter, and the RCPCH ROP guideline has one at 61% of the way in,
with its appendices and a parent information leaflet still to come — cutting
to EOF there removed 44% of the document. Dropping only the matched section
cannot make that mistake, and under-stripping is the safe direction.

Consequence worth knowing: material that merely FOLLOWS a boilerplate section
is no longer swept up with it. The ESCRS refractive surgery appendix of raw
database search strings survives this script and needs its own rule.

Usage:
    python scripts/preprocess/strip_boilerplate_sections.py "Data/Urology_2025/**/vlm/*.md"

Writes a .md.orig backup next to each file before overwriting it in place
(skipped if a backup already exists, so it's safe to chain after the other
strip_*.py scripts without clobbering their backups).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mdclean import drop_sections, normalize_heading, run_cli

BOILERPLATE_HEADINGS = {
    "conflict of interest",
    "conflicts of interest",
    "citation information",
    "copyright and terms of use",
    # Contributor rosters and funding/disclosure statements: name-and-
    # institution lists that match many queries and answer none. Neither name
    # is ever used for clinical content, so both are safe to drop wholesale.
    "acknowledgements",
    "acknowledgments",
    "disclosures",
    "disclosure",
    "financial disclosures",
    "funding",
    # Journal apparatus from the Elsevier (Journal of Hepatology) and Wiley
    # (United European Gastroenterology Journal) publishing pipelines, which
    # the gastroenterology corpus is full of and the BSG/ESGE-era rules never
    # had to handle. "Supplementary data"/"Supporting information" sections
    # are a sentence pointing at a DOI, never the supplement itself.
    "supplementary data",
    "supplementary material",
    "supporting information",
    "data availability statement",
    "orcid",
    "correspondence",
    "affiliations",
    "disclaimer",
    "disclaimer text",
}

# Matching is exact on the normalized heading, which is what keeps real content
# safe: "Supplementary material: ERCP-related adverse events" is an appendix of
# key questions, and headings like "Is vitamin/micronutrient supplementation a
# treatment option..." are clinical. Neither is equal to a name above, so
# neither is dropped. Do not loosen this to a substring test.


def is_boilerplate_heading(text: str) -> bool:
    return normalize_heading(text) in BOILERPLATE_HEADINGS


def strip_boilerplate_sections(text: str) -> tuple[str, int]:
    return drop_sections(text, is_boilerplate_heading)


if __name__ == "__main__":
    run_cli(__doc__, strip_boilerplate_sections)
