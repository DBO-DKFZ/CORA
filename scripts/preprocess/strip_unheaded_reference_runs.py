"""Drop search-strategy listings and unheaded reference lists from MinerU markdown.

strip_references_sections.py removes reference lists that sit under a
recognisable heading. Two kinds of bibliographic apparatus have none:

1. Literature-search strategies: numbered Ovid / PubMed / Cochrane / KSR query
   lines ("1. exp retinopathy of prematurity/", "2. (retinopathy adj2
   prematurity).tw.", "3. or/1-2", "limit 20 to english language"). The
   RCOphth macular hole guideline appends one block per review question
   under "# QUESTION 2a" / "# MEDLINE" / "# Embase" headings; the RCPCH ROP
   guideline has a search appendix in mid-document whose section headings
   repeat real ones ("Screening indications"); the ESCRS refractive surgery
   guideline ends with "APPENDIX 1 - SEARCH METHODS".
2. Reference lists without a references heading: the macular hole
   guideline's whole reference list sits inside its last "# Embase" search
   section, and its "Main evidence considered" sections are lettered
   citation lists with SIGN grades; the cataract-in-dementia and
   post-operative macular oedema guidelines append their references to an
   appendix that also holds a useful table.

Both are found by CONTENT, line by line. A search line carries Ovid, PubMed
or Cochrane syntax; a citation line carries a bibliographic locator
("2009;116(12):2271-76", "2019 Feb;39(2):314", "16:351-354, 2022", a doi or
a PMID). A line is removed only inside a RUN of at least MIN_RUN such lines
(blank lines between them allowed; a heading ends a run), so a citation
quoted in a sentence survives. Inside a run, a single numbered line without
a locator, or an Ovid record count wrapped onto its own line, is taken along
with its neighbours; and list items next to a run that continue its
numbering are taken too -- the "1." to "3." above "4. Nagarajan N, ..." in
the dementia guideline are a WHO report, an ICD manual and a WHO fact sheet,
references without a journal locator.

Headings are cleaned up afterwards. A section that lost at least
EMPTIED_SHARE of its characters goes whole, heading and leftovers ("Records
found: 3660"), unless what is left holds a table or a figure; a heading with
no text of its own goes when the section right after it went ("# QUESTION 2a"
above "# MEDLINE"). Shares are counted in characters because a table is one
long line: counted in lines, twenty short citations outvoted the NSAID dosing
table in the post-operative macular oedema guideline's "Appendix 2" and took
the whole appendix with them in the first test run.

Usage:
    python scripts/preprocess/strip_unheaded_reference_runs.py "Data/Ophthalmology/**/vlm/*.md"

Run it after strip_references_sections.py, which takes the headed lists whole.

Writes a .md.orig backup next to each file before overwriting it in place
(skipped if a backup already exists, so it's safe to chain after the other
strip_*.py scripts without clobbering their backups).
"""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mdclean import HEADING_RE, run_cli

# (pattern, max words on the line). Every pattern is Ovid/PubMed/Cochrane
# syntax that prose does not produce; the word caps keep the looser ones off
# numbered prose lists. Truncation must be the ESCAPED "\$" that MinerU
# writes for Ovid's "$": an unescaped "$" is MinerU's LaTeX ("$13.3$",
# "$\mu$g"), and matching it removed whole EURETINA trial paragraphs in a
# test run.
SEARCH_RES = [
    (re.compile(r"\.(?:tw|mp|ti|ab|ti,ab|kw|kf|sh|pt|fs|hw|so|st)\.", re.IGNORECASE), 100),
    (re.compile(r"\badj\d+\b", re.IGNORECASE), 100),
    # Truncation on a numbered query line, not followed by a digit: "AU\$5,515" is money.
    (re.compile(r"^\s*\d{1,3}\.?\s+.*\w\\\$(?=[\s)\]]|$)"), 100),
    # Search-log lines that only appear in a search appendix.
    (re.compile(r"^(?:Date searched|Records (?:found|retrieved|identified)):", re.IGNORECASE), 10),
    (re.compile(r"\b(?:or|and)/\d+(?:\s*[-,]\s*\d+)*\b", re.IGNORECASE), 100),
    (re.compile(r"^\s*\d{1,3}\.?\s+limit \d+ to\b", re.IGNORECASE), 30),
    (re.compile(r"^\s*\d{1,3}\.?\s+\(?\d+\s+(?:and|or|not)\s+\(?\d+", re.IGNORECASE), 12),
    # MeSH line, with optional subheading ("/ae", "/su [Surgery]") and Ovid's record count.
    (re.compile(r"^\s*\d{1,3}\.?\s+(?:exp\s+)?\\?\*?[^.]{2,120}/(?:[a-z]{2})?(?:\s*\[[^\]]+\])?\s*\d*\s*$"), 15),
    (re.compile(r"\[(?:mh|mesh|majr|tiab|ti|ab|pt|all fields|mesh terms)\]", re.IGNORECASE), 100),
    (re.compile(r"\bMeSH descriptor\b", re.IGNORECASE), 100),
    # Cochrane Library / KSR Evidence: "#2 macula\* NEAR/2 (hole\* or break)",
    # "#3 #1 or #2", "... in All text 222 results". The escaped "\*" truncation
    # only counts on a numbered query line: MinerU also escapes footnote
    # asterisks in ordinary text.
    (re.compile(r"^\s*#\d{1,3}\s"), 60),
    (re.compile(r"#\d+\s+(?:or|and|not)\s+#\d+", re.IGNORECASE), 100),
    (re.compile(r"\bNEAR/\d+\b"), 100),
    (re.compile(r"^\s*#?\d{1,3}\.?\s+.*\w\\\*"), 60),
    (re.compile(r"\bin All text\b.*\b\d+ results?\b", re.IGNORECASE), 100),
]
LOCATOR_RE = re.compile(
    r"(?:19|20)\d{2}[a-z]?(?:\s+[A-Z][a-z]{2,8}\.?(?:\s+\d{1,2})?)?\s*;\s*\d+"
    r"(?:\s*\(\s*[^)]{1,15}\))?\s*:\s*[eES]?\d+"
    r"|\b\d{1,4}\s*:\s*\d+\s*[-–]\s*\d+,\s*(?:19|20)\d{2}\b"
    r"|\bdoi:?\s*10\.\d{4,}/"
    r"|\bPMID:?\s*\d{5,}",
    re.IGNORECASE,
)
ENUMERATED_RE = re.compile(r"^\s*(?:\[(?P<b>\d{1,3})\]|(?P<n>\d{1,3})[.)]|(?P<l>[A-Z])[.)])\s+\S")
COUNT_LINE_RE = re.compile(r"^\s*\d{3,}\s*$")  # an Ovid record count wrapped onto its own line
MAX_CITATION_WORDS = 120
MIN_RUN = 3
EMPTIED_SHARE = 0.8
KEEP_SECTION_RE = re.compile(r"<table\b|!\[", re.IGNORECASE)


def is_reference_line(line: str) -> bool:
    s = line.strip()
    if not s or HEADING_RE.match(s) or s.startswith(("<", "|", "!")):
        return False
    words = len(s.split())
    if any(r.search(s) and words <= cap for r, cap in SEARCH_RES):
        return True
    return bool(LOCATOR_RE.search(s)) and words <= MAX_CITATION_WORDS


def enum_value(line: str):
    """("number", 12) for "12. ...", ("letter", ord("B")) for "B. ...", else None."""
    m = ENUMERATED_RE.match(line)
    if not m:
        return None
    if m.group("l"):
        return "letter", ord(m.group("l"))
    return "number", int(m.group("b") or m.group("n"))


def neighbour(lines: list[str], i: int, step: int):
    j = i + step
    while 0 <= j < len(lines) and not lines[j].strip():
        j += step
    return j if 0 <= j < len(lines) else None


def extend_by_numbering(lines: list[str], run: list[int]) -> list[int]:
    """Take the list items next to a run that continue its numbering: the
    "1." to "3." above "4. Nagarajan N, ..." are references too, even when
    (like a WHO report) they carry no journal locator."""
    run = sorted(run)
    for edge, step in ((0, -1), (-1, 1)):
        i = run[edge]
        v = enum_value(lines[i])
        while v is not None:
            j = neighbour(lines, i, step)
            if j is None or HEADING_RE.match(lines[j]) or KEEP_SECTION_RE.search(lines[j]):
                break
            w = enum_value(lines[j])
            if w is None or w[0] != v[0] or w[1] != v[1] + step or len(lines[j].split()) > MAX_CITATION_WORDS:
                break
            if step < 0:
                run.insert(0, j)
            else:
                run.append(j)
            i, v = j, w
    return run


def reference_runs(lines: list[str]) -> set[int]:
    """Indices of lines inside runs of at least MIN_RUN reference lines."""
    drop, run, pending = set(), [], None

    def close():
        if sum(1 for i in run if is_reference_line(lines[i])) >= MIN_RUN:
            drop.update(extend_by_numbering(lines, run))

    for i, line in enumerate(lines):
        s = line.strip()
        if not s:
            continue
        if HEADING_RE.match(s):
            close()
            run, pending = [], None
        elif is_reference_line(s):
            if pending is not None:
                run.append(pending)
                pending = None
            run.append(i)
        elif run and pending is None and (ENUMERATED_RE.match(s) or COUNT_LINE_RE.match(s)):
            pending = i  # kept only if the next line continues the run
        else:
            close()
            run, pending = [], None
    close()
    return drop


def strip_unheaded_reference_runs(text: str) -> tuple[str, int]:
    lines = text.splitlines(keepends=True)
    drop = reference_runs(lines)
    if not drop:
        return text, 0

    # Sections: (heading index or None, [body line indices]).
    sections, cur, body = [], None, []
    for i, line in enumerate(lines):
        if HEADING_RE.match(line):
            sections.append((cur, body))
            cur, body = i, []
        else:
            body.append(i)
    sections.append((cur, body))

    # Shares are taken by characters: a table is one long line, and counting
    # lines would let twenty short citations outvote it.
    next_dropped = False
    for heading, body in reversed(sections):
        content = [i for i in body if lines[i].strip()]
        removed = sum(len(lines[i]) for i in content if i in drop)
        total = sum(len(lines[i]) for i in content)
        leftover = [lines[i] for i in content if i not in drop]
        emptied = removed and removed >= EMPTIED_SHARE * total and not any(KEEP_SECTION_RE.search(l) for l in leftover)
        bare = heading is not None and not content and next_dropped
        if heading is not None and (emptied or bare):
            drop.add(heading)
            drop.update(body)
            next_dropped = True
        else:
            next_dropped = False

    kept = [l for i, l in enumerate(lines) if i not in drop]
    removed_lines = sum(1 for i in drop if lines[i].strip())
    return "".join(kept), removed_lines


if __name__ == "__main__":
    run_cli(__doc__, strip_unheaded_reference_runs, unit="line(s)")
