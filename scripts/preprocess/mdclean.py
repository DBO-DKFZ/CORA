"""Shared helpers for the MinerU markdown cleanup scripts.

The per-corpus scripts under urology/ and ophthalmology/ differ only in which
headings they consider noise; the heading parsing, section-dropping and CLI
plumbing live here.

On heading numbering: guideline headings carry prefixes like "6.", "1.4.2" and
"II.1.2.1.1", which have to come off before a heading text can be compared
against a target name. Matching roman numerals means matching bare letters, so
the pattern requires the prefix to be followed by whitespace or end-of-line —
without that lookahead "Conflict of interest" loses its leading "C" to the
roman-numeral branch and silently stops matching.
"""
import argparse
import glob
import re
from pathlib import Path

HEADING_RE = re.compile(r"^(#{1,6})\s+(.*)$")
LEADING_NUMBERING_RE = re.compile(
    r"^(?:\d+|[IVXLCM]+)(?:[.\-](?:\d+|[IVXLCM]+))*\.?(?=\s|$)\s*",
    re.IGNORECASE,
)
TRAILING_PAGE_NUMBER_RE = re.compile(r"^\d+[:.,]?$")


def normalize_heading(text: str) -> str:
    """Heading text reduced to a comparable name: numbering, case and "&" folded."""
    text = LEADING_NUMBERING_RE.sub("", text).strip().lower().rstrip(":.,")
    return re.sub(r"\s+", " ", text.replace("&", "and"))


def strip_trailing_page_number(text: str) -> str:
    """Drop a table-of-contents page number ("1. INTRODUCTION 6" -> "1. INTRODUCTION")."""
    words = text.strip().split()
    if words and TRAILING_PAGE_NUMBER_RE.match(words[-1]):
        words = words[:-1]
    return " ".join(words)


def iter_headings(lines):
    """Yield (index, level, text) for each markdown heading line."""
    for i, line in enumerate(lines):
        if m := HEADING_RE.match(line):
            yield i, len(m.group(1)), m.group(2)


def drop_sections(text: str, is_target) -> tuple[str, int]:
    """Drop each heading matching is_target(heading_text) plus everything nested
    under it, up to the next heading at the same or a shallower level."""
    out = []
    skip_level = None
    dropped = 0
    for line in text.splitlines(keepends=True):
        m = HEADING_RE.match(line)
        if m:
            level = len(m.group(1))
            if skip_level is not None:
                if level <= skip_level:
                    skip_level = None
                else:
                    continue
            if skip_level is None and is_target(m.group(2)):
                skip_level = level
                dropped += 1
                continue
        elif skip_level is not None:
            continue
        out.append(line)
    return "".join(out), dropped


def truncate_from(text: str, is_target, min_position: float = 0.5) -> tuple[str, int, str]:
    """Cut from the first heading matching is_target through end of file.

    Only fires on a match at or beyond min_position through the document, so
    front matter cannot trigger a cut that swallows the whole document.

    The position gate alone is NOT enough to make this safe — a heading two
    thirds of the way in can still have appendices after it. Only call this
    with a predicate specific enough that a match reliably means "everything
    below is boilerplate"; for a heading that merely tends to sit near the
    end, drop_sections is the right primitive instead.
    """
    lines = text.splitlines(keepends=True)
    total = len(text)
    skipped = []
    for i, _, heading in iter_headings(lines):
        if not is_target(heading):
            continue
        position = sum(len(l) for l in lines[:i]) / total if total else 0
        if position < min_position:
            skipped.append(f"{position:.0%}")
            continue
        return "".join(lines[:i]), 1, ""
    note = f"skipped early match(es) at {', '.join(skipped)} of document" if skipped else ""
    return text, 0, note


def run_cli(doc: str, strip_fn, unit: str = "section(s)") -> None:
    """Standard CLI: glob pattern, --dry-run, one-time .md.orig backup.

    strip_fn(text) returns (cleaned, count) or (cleaned, count, note).
    """
    p = argparse.ArgumentParser(description=doc, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("pattern", help='Glob pattern, e.g. "Data/Urology_2025/**/vlm/*.md"')
    p.add_argument("--dry-run", action="store_true", help="Report what would change without writing")
    args = p.parse_args()

    paths = sorted(Path(p) for p in glob.glob(args.pattern, recursive=True))
    if not paths:
        raise SystemExit(f"No files matched: {args.pattern}")

    for path in paths:
        original = path.read_text(encoding="utf-8")
        result = strip_fn(original)
        cleaned, count = result[0], result[1]
        note = result[2] if len(result) > 2 else ""
        removed = len(original) - len(cleaned)
        pct = removed / len(original) * 100 if original else 0
        suffix = f" [{note}]" if note else ""
        print(f"{path.name}: {count} {unit} dropped, "
              f"{removed:,}/{len(original):,} chars removed ({pct:.1f}%){suffix}")
        if not args.dry_run and count:
            backup = path.with_suffix(path.suffix + ".orig")
            if not backup.exists():
                backup.write_text(original, encoding="utf-8")
            path.write_text(cleaned, encoding="utf-8")
