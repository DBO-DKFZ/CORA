"""Drop publication-metadata sections from gastroenterology guideline markdown.

The corpus is mostly journal-published guidance (BSG in Gut/Frontline
Gastroenterology, ESGE in Endoscopy) plus WGO global guidelines and one NICE
guideline, so each document carries the apparatus of a journal article rather
than the front matter of a standalone guideline: author lists, institutional
affiliations, ORCID identifiers, funding and competing-interest declarations,
contributor statements, and journal citation blocks.

The BSG documents are the most rewarding case. Everything from "Author
affiliations" to "REFERENCES" — numbered affiliations, Acknowledgements,
Contributors, Funding, Competing interests, Patient consent, Ethics approval,
Provenance and peer review, Open access, ORCID iDs — is a single run of plain
text under one heading, so dropping that one section takes all of it.

Each match is dropped along with everything nested under it, up to the next
heading at the same or a shallower level, which is what keeps "OPEN ACCESS"
safe: it sits immediately above the document title at the same heading level,
so only the heading itself goes and the title survives.

Deliberately NOT handled here: the plain-text block between a BSG title and
its first section heading. It holds the author list and correspondence
details in some documents but an unlabelled abstract in others (see
BSG_Consensus_Guideline_Genomic_Diagnosis_Monogenic_IBD), so removing it
wholesale would destroy content. strip_journal_metadata_lines.py takes the
unambiguous lines out of it instead.

Usage:
    python scripts/preprocess/gastroenterology/strip_metadata_sections.py "Data/Gastroenterology/**/vlm/*.md"

Writes a .md.orig backup next to each file before overwriting it in place
(skipped if a backup already exists, so it's safe to chain after the other
strip_*.py scripts without clobbering their backups).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from mdclean import drop_sections, normalize_heading, run_cli

METADATA_HEADINGS = {
    # journal furniture
    "open access",
    "check for updates",
    "author affiliations",
    "author affiliation",
    "authors",
    "institutions",
    "bibliography",
    "corresponding author",
    "correspondence to",
    "orcid ids",
    # declarations
    "acknowledgements",
    "acknowledgments",
    "contributors",
    "author contributions",
    "competing interests",
    "declaration of interests",
    "declarations of interest",
    # WGO roster
    "review team",
    # NICE boilerplate
    "your responsibility",
    "update information",
    "accreditation",
    # Standalone-guideline apparatus, as published by the German Guideline
    # Program in Oncology (GGPO). Unlike the journal-article corpus above these
    # arrive as numbered sections ("1.1. Editors", "1.9.2. Involved medical
    # societies and authors") — normalize_heading strips the numbering before
    # the lookup, so the bare names below match. Section 1 of the GGPO
    # colorectal guideline is 17.8k chars of editors, societies, funding and
    # contributor rosters. "Abbreviations used" is deliberately NOT listed: it
    # is kept, matching the decision to keep Yamada's List of Abbreviations.
    "editors",
    "leading professional society",
    "guideline funding",
    "contact",
    "citation method",
    "special note",
    "goal of the german guideline program in oncology",
    "available documents on the guideline and implementation",
    "composition of the guideline group",
    "coordination and editorial work",
    "involved medical societies and authors",
    "patientinvolvement",
    "patient involvement",
    "methodological support",
    # Pure navigation aids, no clinical content.
    "list of figures",
    "list of tables",
}


def is_metadata_heading(text: str) -> bool:
    return normalize_heading(text) in METADATA_HEADINGS


def strip_metadata_sections(text: str) -> tuple[str, int]:
    return drop_sections(text, is_metadata_heading)


if __name__ == "__main__":
    run_cli(__doc__, strip_metadata_sections)
