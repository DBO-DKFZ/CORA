"""
Add highlights to reader study JSON files produced by prepare_reader_study.py.

Reads group_*.json from INPUT_DIR, asks an LLM which sentences in each source are
relevant to the question stem and its answer options, wraps them in tags, and
writes the updated files to OUTPUT_DIR. The LLM never sees the correct answer or
the AI's chosen answer, so highlights mark relevance to the question, not support
for the AI -- which is what readers are asked to judge.

Fixes vs previous version:
  - Spans collected first, applied right-to-left to avoid offset drift
  - Fuzzy search uses step=1 (no skipping) to prevent mid-word matches
  - Fuzzy threshold raised to 0.92 to avoid false-positive matches
  - reasoning_effort set to "medium" for GPT-5
"""

import argparse
import difflib
import html
import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import yaml
from dotenv import load_dotenv
from openai import OpenAI
from tqdm import tqdm

load_dotenv()

# ── Defaults (overridden by config file) ─────────────────────────────────────
INPUT_DIR  = Path("./reader_studies/dermatology/manifests")
OUTPUT_DIR = Path("./reader_studies/dermatology/materials/en")

MAX_WORKERS               = 8
HIGHLIGHT_FUZZY_THRESHOLD = 0.75
ANNOTATION_STYLE          = "highlight"

PROVIDER        = "local"
MODEL           = "llama4"
LOCAL_BASE_URL  = "http://localhost:8080/v1"
HIGHLIGHT_MODE  = "llm"   # "keyword", "llm", or "both"
LLM_STRATEGY    = "exclude"   # "exclude" or "include"


def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}

# ── Prompt ────────────────────────────────────────────────────────────────────
HIGHLIGHT_SYSTEM_PROMPT_INCLUDE = """You are a medical text analyst assisting with a clinical evidence grounding study.

You receive a clinical question, ONE answer option under consideration, and a numbered source text where each sentence or discrete item is labelled [1], [2], [3], etc.
A table row is one item, its cells separated by " | "; an unnumbered "Table header:" line gives the table's column names and is context only.

Your task: identify ALL numbered units that help evaluate whether this answer option is correct or incorrect — regardless of which way they point.

COVERAGE IS CRITICAL. Err heavily on the side of inclusion:
- Include every unit that mentions a concept, drug, condition, mechanism, finding, or value related to the question stem or this answer option.
- Include every unit that provides epidemiological, diagnostic, therapeutic, or prognostic context even if the connection is indirect.
- When in doubt, include the number.

Return ONLY a comma-separated list of unit numbers, e.g.: 1, 3, 5, 7
No other text, no explanations.
""".strip()

HIGHLIGHT_SYSTEM_PROMPT_EXCLUDE = """You are a medical text analyst assisting with a clinical evidence grounding study.

You receive a clinical question, all answer options, and a numbered source text where each sentence or discrete item is labelled [1], [2], [3], etc.
A table row is one item, its cells separated by " | "; an unnumbered "Table header:" line gives the table's column names and is context only.

Your task: identify numbered units to EXCLUDE — units that are CLEARLY IRRELEVANT to the question stem and answer options.

When uncertain, err toward keeping.

Return ONLY a comma-separated list of unit numbers to exclude, e.g.: 4, 7, 12
If nothing should be excluded, return exactly: none
No other text, no explanations, no reasoning.
""".strip()


# ── Keyword highlighting ──────────────────────────────────────────────────────

_STOPWORDS = frozenset({
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "do", "does", "did", "will", "would", "could",
    "should", "may", "might", "shall", "can", "to", "of", "in", "for",
    "on", "with", "at", "by", "from", "up", "about", "into", "and", "but",
    "or", "not", "if", "as", "when", "that", "which", "who", "this", "these",
    "those", "it", "its", "they", "their", "them", "he", "she", "his", "her",
    "we", "our", "you", "your", "my", "i", "no", "so", "than", "also",
    "each", "most", "likely", "patient", "presents", "single", "more",
    "what", "how", "where", "following",
})


def _extract_keywords(question: str, answer_options: dict[str, str]) -> list[str]:
    combined = question + " " + " ".join(answer_options.values())
    words = re.findall(r"[A-Za-z][A-Za-z0-9]*(?:['\-][A-Za-z0-9]+)*", combined)
    seen: set[str] = set()
    keywords: list[str] = []
    for w in words:
        lower = w.lower()
        if lower not in _STOPWORDS and len(w) >= 3 and lower not in seen:
            seen.add(lower)
            keywords.append(lower)
    return keywords


def highlight_keyword(cleaned_text: str, question: str, answer_options: dict[str, str]) -> list[str]:
    keywords = _extract_keywords(question, answer_options)
    if not keywords:
        return _split_into_units(cleaned_text)
    pattern = re.compile(
        r'\b(?:' + '|'.join(re.escape(k) for k in keywords) + r')\b',
        re.IGNORECASE,
    )
    return [unit for unit in _split_into_units(cleaned_text) if pattern.search(unit)]


# ── Helpers ───────────────────────────────────────────────────────────────────

def _row_display(row: str) -> str:
    """Plain text of one <tr>: cell texts joined by ' | ', empty cells dropped."""
    cells = (html.unescape(" ".join(re.sub(r"<[^>]+>", " ", inner).split()))
             for _, inner, _ in _CELL_RE.findall(row))
    return " | ".join(c for c in cells if c)


def _listing(text: str) -> list[tuple[str | None, str]]:
    """(unit, shown) pairs in document order: what the LLM sees, and what gets marked.

    Prose is split into sentences / list items (unit == shown). Each table row is
    one unit: the raw <tr>…</tr> is the unit (inject_marks shades it whole, so a
    mark never lands between tags) and the LLM is shown its cell text. A table's
    first row is its header, shown as an unnumbered context line (unit None).
    """
    out: list[tuple[str | None, str]] = []
    pos = 0
    for m in _TABLE_RE.finditer(text):
        out += [(u, u) for u in _prose_units(text[pos:m.start()])]
        rows = _ROW_RE.findall(m.group(0))
        for i, row in enumerate(rows):
            shown = _row_display(row)
            if not shown:
                continue
            if i == 0 and len(rows) > 1:
                out.append((None, f"Table header: {shown}"))
            else:
                out.append((row, shown))
        pos = m.end()
    out += [(u, u) for u in _prose_units(text[pos:])]
    return out


def _split_into_units(text: str) -> list[str]:
    """The highlightable units of a source text (prose sentences and table rows)."""
    return [u for u, _ in _listing(text) if u is not None]


def _prose_units(text: str) -> list[str]:
    """Split prose into sentences / discrete items for numbered presentation.

    Figure lines and any stray table lines are left out: under the "exclude"
    strategy every unit the LLM doesn't reject gets highlighted, which would
    paint whole images, and the sentence split below cuts table HTML at any
    ". " inside a cell. Whole tables are split into rows by _listing instead.
    """
    units: list[str] = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or _NON_TEXT_LINE_RE.match(stripped):
            continue
        if _BLOCK_MARKER_RE.match(stripped):
            units.append(stripped)
        else:
            for sent in re.split(r'(?<=[.!?])\s+', stripped):
                if sent.strip():
                    units.append(sent.strip())
    return units


def make_client(provider: str, local_base_url: str) -> OpenAI:
    if provider == "openai":
        return OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
    elif provider == "together":
        return OpenAI(
            api_key=os.getenv("TOGETHER_API_KEY"),
            base_url="https://api.together.xyz/v1",
        )
    elif provider == "fireworks":
        return OpenAI(
            api_key=os.getenv("FIREWORKS_API_KEY"),
            base_url="https://api.fireworks.ai/inference/v1",
        )
    elif provider == "local":
        return OpenAI(base_url=local_base_url, api_key="none")
    else:
        raise ValueError(f"Unknown provider {provider!r}. Use 'openai', 'together', 'fireworks', or 'local'.")


def highlight_one(
    client: OpenAI,
    cache_key: str,
    question: str,
    answer_options: dict[str, str],
    cleaned_text: str,
    provider: str = PROVIDER,
    model: str = MODEL,
    strategy: str = LLM_STRATEGY,
    max_tokens: int | None = None,
) -> tuple[str, list[str] | None]:
    units: list[str] = []
    lines: list[str] = []
    for unit, shown in _listing(cleaned_text):
        if unit is None:
            lines.append(shown)
        else:
            units.append(unit)
            lines.append(f"[{len(units)}] {shown}")
    if not units:
        return cache_key, []

    numbered_text = "\n".join(lines)
    extra = (
        {"reasoning_effort": "low"}
        if (provider == "openai" and model in ("gpt-5", "gpt-5-mini"))
        else {"temperature": 0}
    )
    if max_tokens is not None:
        extra["max_tokens"] = max_tokens

    def _call(system: str, user: str) -> str | None:
        for attempt in range(3):
            try:
                response = client.chat.completions.create(
                    model=model, **extra,
                    messages=[{"role": "system", "content": system},
                               {"role": "user",   "content": user}],
                )
                content = response.choices[0].message.content
                # A reasoning model can burn the whole budget on hidden reasoning
                # and return finish_reason="length" with no visible content, or
                # (seen with minimax-m3) finish_reason="stop" with content still
                # None -- both are worth a bigger budget / retry, not a crash.
                if not content:
                    raise ValueError(f"empty reply (finish_reason={response.choices[0].finish_reason})")
                return content.strip()
            except Exception as e:
                wait = 2 ** attempt
                print(f"\n  API error (attempt {attempt + 1}): {e} — retrying in {wait}s")
                time.sleep(wait)
        return None

    if strategy == "exclude":
        options_block = "\n".join(f"  ({k}) {v}" for k, v in answer_options.items())
        user = (
            f"Question: {question}\n\n"
            f"Answer options:\n{options_block}\n\n"
            f"Source text:\n{numbered_text}"
        )
        raw = _call(HIGHLIGHT_SYSTEM_PROMPT_EXCLUDE, user)
        if raw is None:
            return cache_key, None
        if raw.strip().lower() == "none":
            excluded: set[int] = set()
        else:
            excluded = {int(m) - 1 for m in re.findall(r'\d+', raw) if 1 <= int(m) <= len(units)}
        return cache_key, [units[i] for i in range(len(units)) if i not in excluded]

    else:  # strategy == "include": one call per answer option, union
        selected_indices: set[int] = set()
        for opt_key, opt_text in answer_options.items():
            user = (
                f"Question: {question}\n\n"
                f"Answer option under consideration: ({opt_key}) {opt_text}\n\n"
                f"Source text:\n{numbered_text}"
            )
            raw = _call(HIGHLIGHT_SYSTEM_PROMPT_INCLUDE, user)
            if raw is None:
                return cache_key, None
            for m in re.findall(r'\d+', raw):
                idx = int(m) - 1
                if 0 <= idx < len(units):
                    selected_indices.add(idx)
        return cache_key, [units[i] for i in sorted(selected_indices)]


def get_highlights(
    client: OpenAI | None,
    cache_key: str,
    question: str,
    answer_options: dict[str, str],
    cleaned_text: str,
    provider: str,
    model: str,
    mode: str,
    llm_strategy: str = LLM_STRATEGY,
    max_tokens: int | None = None,
) -> tuple[str, list[str] | None]:
    """Dispatch to keyword, LLM, or union of both highlight strategies."""
    quotes: list[str] = []

    if mode in ("keyword", "both"):
        quotes.extend(highlight_keyword(cleaned_text, question, answer_options))

    if mode in ("llm", "both"):
        _, llm_quotes = highlight_one(client, cache_key, question, answer_options,
                                      cleaned_text, provider, model, llm_strategy, max_tokens)
        if llm_quotes is None:
            return cache_key, None
        quotes.extend(llm_quotes)

    seen: set[str] = set()
    deduped = [q for q in quotes if not (q in seen or seen.add(q))]
    return cache_key, deduped


_ANNOTATION_TAGS: dict[str, tuple[str, str]] = {
    "highlight": ("<mark>",                          "</mark>"),
    "underline": ("<u>",                             "</u>"),
    "color":     ('<span style="color:#2563eb">',    "</span>"),
    "bold":      ("<strong>",                        "</strong>"),
}

# Matches markdown block-level prefixes: list items (-, *, 1.) or headings (##)
_BLOCK_MARKER_RE = re.compile(r'^(\s*(?:-|\*|\d+\.)\s+|#+\s+)')

# Lines that aren't prose: a markdown image, or an HTML table (MinerU writes each
# table on one line; the row/cell tags cover any that wrap).
_NON_TEXT_LINE_RE = re.compile(r'^(?:!\[[^\]]*\]\([^)]*\)|</?(?:table|thead|tbody|tr|td|th)\b)', re.I)

_TABLE_RE = re.compile(r'<table\b.*?</table>', re.S | re.I)
_ROW_RE   = re.compile(r'<tr\b.*?</tr>', re.S | re.I)
_CELL_RE  = re.compile(r'(<t[dh]\b[^>]*>)(.*?)(</t[dh]>)', re.S | re.I)


def _mark_row(text: str, row: str) -> str:
    """Highlight one table row: the configured tags go inside each non-empty
    cell, never across cell boundaries, so the table stays intact."""
    idx = text.find(row)
    if idx < 0:
        return text
    open_tag, close_tag = _ANNOTATION_TAGS[ANNOTATION_STYLE]
    marked = _CELL_RE.sub(lambda m: f"{m[1]}{open_tag}{m[2]}{close_tag}{m[3]}" if m[2].strip() else m[0], row)
    return text[:idx] + marked + text[idx + len(row):]


def _wrap(text: str, start: int, end: int) -> str:
    """Insert annotation tags around text[start:end], respecting block markers and trailing newlines."""
    open_tag, close_tag = _ANNOTATION_TAGS[ANNOTATION_STYLE]
    content = text[start:end]

    # Keep block markers (-, *, ##) outside the opening tag so markdown parsers see them.
    block_prefix = ""
    if start == 0 or text[start - 1] == "\n":
        m = _BLOCK_MARKER_RE.match(content)
        if m:
            block_prefix = m.group(0)
            content = content[m.end():]

    # Move trailing newlines outside the closing tag.
    rstripped = content.rstrip("\n")
    trailing  = content[len(rstripped):]
    content   = rstripped

    return f"{text[:start]}{block_prefix}{open_tag}{content}{close_tag}{trailing}{text[end:]}"


def _find_span_exact(text: str, quote: str) -> int | None:
    """Return the start index of an exact match, or None."""
    idx = text.find(quote)
    return idx if idx >= 0 else None


def _find_span_fuzzy(text: str, quote: str) -> tuple[int, float] | None:
    """
    Slide a window of len(quote) over text at step=1 and return (best_start, best_ratio).
    Returns None if best_ratio < HIGHLIGHT_FUZZY_THRESHOLD.

    step=1 (no skipping) prevents the mid-word alignment errors caused by the
    previous step = max(1, n // 20) implementation.
    """
    n = len(quote)
    if n > len(text):
        return None

    best_ratio, best_start = 0.0, -1
    q_lower = quote.lower()

    for start in range(len(text) - n + 1):
        ratio = difflib.SequenceMatcher(
            None, q_lower, text[start:start + n].lower(), autojunk=False
        ).ratio()
        if ratio > best_ratio:
            best_ratio, best_start = ratio, start
            if ratio == 1.0:          # perfect match — stop early
                break

    if best_ratio >= HIGHLIGHT_FUZZY_THRESHOLD:
        return best_start, best_ratio
    return None


def inject_marks(text: str, quotes: list[str]) -> str:
    """
    Wrap each quote using the configured ANNOTATION_STYLE.

    Key fix: collect ALL (start, end) spans first, then apply them in
    reverse order (right-to-left).  Applying left-to-right shifts every
    subsequent offset by the length of the inserted tags, causing the
    cascading misalignment seen in the previous version.
    """
    # Table rows are units in their own right: mark them by position, not by quote
    rows = {q for q in quotes if _ROW_RE.fullmatch(q)}
    for row in rows:
        text = _mark_row(text, row)

    spans: list[tuple[int, int]] = []

    for quote in quotes:
        if quote in rows or len(quote) < 10:
            continue

        # 1. Exact match
        idx = _find_span_exact(text, quote)
        if idx is not None:
            spans.append((idx, idx + len(quote)))
            continue

        # 2. Fuzzy match (step=1, threshold=HIGHLIGHT_FUZZY_THRESHOLD)
        result = _find_span_fuzzy(text, quote)
        if result is not None:
            best_start, _ = result
            spans.append((best_start, best_start + len(quote)))

    # Remove duplicate / fully-overlapping spans, keep the larger one
    spans = _deduplicate_spans(spans)

    # Apply right-to-left so earlier offsets remain valid
    for start, end in sorted(spans, key=lambda s: s[0], reverse=True):
        text = _wrap(text, start, end)

    return text


def _deduplicate_spans(spans: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """
    Remove spans that are fully contained within another span.
    Keeps the outermost span when two spans overlap or are nested.
    """
    if not spans:
        return spans
    # Sort by start, then by length descending
    sorted_spans = sorted(spans, key=lambda s: (s[0], -(s[1] - s[0])))
    result: list[tuple[int, int]] = []
    max_end = -1
    for start, end in sorted_spans:
        if start >= max_end:          # no overlap with last kept span
            result.append((start, end))
            max_end = end
        elif end > max_end:           # partial overlap — extend current span
            result[-1] = (result[-1][0], end)
            max_end = end
        # else: fully contained — skip
    return result


# ── Main ──────────────────────────────────────────────────────────────────────

def _write_group(
    path: Path,
    cases: list[dict],
    highlight_cache: dict[str, str],
    output_dir: Path,
    open_tag: str,
) -> int:
    """Inject cached highlights into cases and write the group JSON. Returns mark count."""
    for case in cases:
        for source in case["used_sources"]:
            key = f"{case['question_id']}:{source['document_id']}"
            if key in highlight_cache:
                source["text"] = highlight_cache[key]

    group_out_dir = output_dir / path.parent.name
    group_out_dir.mkdir(parents=True, exist_ok=True)
    out_path = group_out_dir / path.name
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(cases, f, indent=2, ensure_ascii=False)

    marks = sum(s["text"].count(open_tag) for c in cases for s in c["used_sources"])
    print(f"\n  Wrote {out_path}  [{marks} spans]")
    return marks


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=None, help="Path to YAML config file")
    parser.add_argument("--group", default=None, help="Only process this group name (e.g. group_01)")
    parser.add_argument("--force", action="store_true", help="Overwrite existing output files")
    args = parser.parse_args()

    cfg = load_config(args.config) if args.config else {}

    provider        = cfg.get("provider",        PROVIDER)
    model           = cfg.get("model",           MODEL)
    local_base_url  = cfg.get("local_base_url",  LOCAL_BASE_URL)
    input_dir       = Path(cfg.get("input_dir",  INPUT_DIR))
    output_dir      = Path(cfg.get("output_dir", OUTPUT_DIR))
    max_workers     = cfg.get("max_workers",     MAX_WORKERS)
    highlight_mode  = cfg.get("highlight_mode",  HIGHLIGHT_MODE)
    llm_strategy    = cfg.get("llm_strategy",    LLM_STRATEGY)
    max_tokens      = cfg.get("max_tokens",      None)

    group_files = sorted(input_dir.glob("group_*/group_*.json"))
    if args.group:
        group_files = [p for p in group_files if p.parent.name == args.group]
    if not group_files:
        print(f"No group_*/group_*.json files found in {input_dir}")
        return

    print(f"Found {len(group_files)} group file(s) in {input_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    open_tag, _ = _ANNOTATION_TAGS[ANNOTATION_STYLE]

    # Load all cases; skip groups whose output file already exists
    all_groups: list[tuple[Path, list[dict]]] = []
    highlight_tasks: dict[str, tuple[str, dict, str]] = {}   # key → (question, answer_options, source_text)
    # A case repeated in several groups (reuse_incorrect_if_short, manual swaps) gives the
    # same key in each, so a key maps to every group that needs it -- with one group per
    # key, the earlier groups never emptied their pending set and were silently not written.
    key_to_groups: dict[str, list[Path]] = {}
    group_pending: dict[Path, set[str]] = {}   # path → keys not yet highlighted

    for path in group_files:
        with open(path, encoding="utf-8") as f:
            cases = json.load(f)
        all_groups.append((path, cases))

        out_path = output_dir / path.parent.name / path.name
        if out_path.exists() and not args.force:
            print(f"  Skipping {path.name} (output already exists)")
            continue

        pending: set[str] = set()
        for case in cases:
            for source in case["used_sources"]:
                key = f"{case['question_id']}:{source['document_id']}"
                highlight_tasks[key] = (case["question"], case["answer_options"], source["text"])
                key_to_groups.setdefault(key, []).append(path)
                pending.add(key)
        group_pending[path] = pending

    if not highlight_tasks:
        print("Nothing to do — all groups already highlighted.")
        return

    path_to_cases = {path: cases for path, cases in all_groups}
    total_sources = len(highlight_tasks)
    print(f"  {len(group_pending)} group(s) remaining, {total_sources} (question, source) pairs to highlight")
    print(f"  Mode: {highlight_mode}  strategy: {llm_strategy}  model: {provider}/{model}  workers: {max_workers}")

    client = make_client(provider, local_base_url) if highlight_mode in ("llm", "both") else None
    highlight_cache: dict[str, str] = {}
    group_failed:    dict[Path, int] = {}   # path → count of failed calls
    total_marks     = 0
    written         = 0

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {
            pool.submit(get_highlights, client, key, q, opts, t, provider, model, highlight_mode, llm_strategy, max_tokens): key
            for key, (q, opts, t) in highlight_tasks.items()
        }
        for future in tqdm(as_completed(futures), total=len(futures), desc="Highlighting spans"):
            key, quotes = future.result()

            if quotes is not None:
                highlight_cache[key] = inject_marks(highlight_tasks[key][2], quotes)

            for group_path in dict.fromkeys(key_to_groups[key]):
                if quotes is None:
                    group_failed[group_path] = group_failed.get(group_path, 0) + 1
                group_pending[group_path].discard(key)
                if not group_pending[group_path]:
                    if group_path in group_failed:
                        print(f"\n  Skipping {group_path.name} — {group_failed[group_path]} failed call(s), will retry on next run")
                    else:
                        marks = _write_group(group_path, path_to_cases[group_path], highlight_cache, output_dir, open_tag)
                        total_marks += marks
                        written += 1

    skipped = len(group_failed)
    print(f"\nWrote {written} annotated file(s) → {output_dir}/  [style={ANNOTATION_STYLE}]")
    if skipped:
        print(f"  {skipped} group(s) skipped due to LLM failures — re-run to retry")
    print(f"  {total_marks} {open_tag!r} spans injected across {len(highlight_cache)} sources")


if __name__ == "__main__":
    main()