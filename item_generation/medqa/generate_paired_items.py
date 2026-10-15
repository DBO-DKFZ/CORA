"""
generate_paired_items.py

Build PAIRED reader-study items (Q1 diagnosis, Q2 next investigation) from
MedQA-sourced vignettes in a given specialty.

The specialty is NOT baked in. Every domain-specific choice -- the MedQA JSON,
the categories CSV, the output path, the specialty name, the in-scope
disciplines and the category filters that define the pool -- lives in a config
YAML, so another domain is a new config rather than a new copy of this file. See
configs/item_generation/medqa_paired_items_gastroenterology.yaml. The prompts stay here: they
are generic apart from {specialty}, and they are fingerprinted, so editing them
invalidates checkpoints across every domain at once, deliberately.

This is separate from the PubMed case-report generators; the
case-report path is unchanged and still runnable. This module imports their
helpers (_shuffle_options, _check, _item_row, _in_scope,
make_client, call_llm, _retry, _parse_json).

WHY THIS IS MUCH SIMPLER THAN THE CASE-REPORT PIPELINE
------------------------------------------------------
A case report is raw narrative: no question, no options, no answer key, and it
narrates presentation -> workup -> diagnosis -> treatment in that order. So
generate_paired_items.py has to segment it, decide the diagnosis, decide which
test confirmed it, and write every option from scratch. All of that is
load-bearing there.

A MedQA vignette has already had that work done by whoever wrote the exam item:
the stem is self-contained and was authored NOT to reveal its own answer, the
distractors are vetted, and the keyed answer and an explanation are attached.

Earlier versions of this script (v1-v4, see git history of this file) ported the
case-report architecture across and had the model re-derive all of it, including
rewriting the vignette from scratch. That rewrite is what produced every serious
defect measured:
  - schema collapse (12/50), because the model was shown a flat MCQ and asked
    for a nested object, and mirrored its input's shape
  - FABRICATION: a placeholder diagnosis ("...") reached the writing step, which
    then invented a whole unrelated patient -- a 62-year-old man with adhesive
    bowel obstruction in place of a 58-year-old woman with linitis plastica. It
    read fluently and passed the adversarial verifier.
  - and the fact-overlap guard, similarity gate and two-call split that all
    existed only to police that rewrite.

So this version does not rewrite anything. The ONLY thing MedQA does not
already supply is Q2, a next-investigation question, so that is the only thing
the model is asked to write. One call, then verification.

THE VIGNETTE IS BUILT DETERMINISTICALLY. The source stem is split into numbered
sentences in code; the model returns only the INDICES of sentences that give
away the confirming test, plus EXACT QUOTES of leaking clauses inside sentences
it wants to keep; the vignette is what is left, joined back together. Offsets
are computed here, and a quote that does not appear verbatim exactly once is
rejected, so the model still emits no vignette prose and cannot fabricate a
case. A similarity or fact-overlap guard is meaningless here by construction.

Clause-level cuts exist because whole-sentence cutting over-cut: a sentence
carrying both a leak and routine presenting facts had to go entirely, taking
the facts with it (on id 140616 potassium 2.5 and bicarb 15 were cut as
"leakage"). That thins vignettes for no gain and feeds STEM_TOO_SHORT_AFTER_CUT.

Q1 IS the source's own question: its vetted options (typo-corrected only), its
keyed answer, and its original option count. No diagnosis options are generated,
removed, or truncated. Generating an extra option to pad every item to five was
actively harmful because it could displace the discriminating distractor.
Sources whose keyed answer is not actually a diagnosis are dropped rather than
repaired -- that is most of this pool (the question_type=diagnosis label is
usually wrong), but the pool absorbs it.

Calls per item: 1 prepare (+ up to 2 retries) + 1 review of the vignette.

Usage:
    python -m item_generation.medqa.generate_paired_items \
        --config configs/item_generation/medqa_paired_items_gastroenterology.yaml

    # Process the complete eligible pool. The output is an append-only
    # checkpoint while work is in progress, so rerunning this command resumes.
    python -m item_generation.medqa.generate_paired_items \
        --config configs/item_generation/medqa_paired_items_gastroenterology.yaml --all \
        --output Data/medqa/gastroenterology/generated/paired_items_full.jsonl

Use --restart to intentionally discard an existing checkpoint and start over.
A checkpoint is tied to its config: the source corpus, the pool filters and the
prompts are all in the run fingerprint, so a run cannot resume into a file
another domain or another prompt version wrote.
"""

import argparse
import csv
import difflib
import hashlib
import json
import os
import re
import random
import string
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import tqdm
import yaml

import item_generation.pubmed_cases.generate_paired_items as gpi  # _item_row, _in_scope
from item_generation.pubmed_cases.generate_diagnosis_items import make_client, call_llm, _retry, _parse_json

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = REPO_ROOT / "configs/item_generation/medqa_paired_items_gastroenterology.yaml"

# Only what a domain never needs to restate. Everything domain-specific --
# every path, the specialty, the disciplines, the pool filters -- is REQUIRED in
# the config, so a config copied for a new domain cannot silently inherit
# gastroenterology's corpus or scope filter from here.
REQUIRED_KEYS = (
    "medqa_json", "categories_csv", "output_jsonl", "specialty",
    "in_scope_disciplines", "pool_filters",
)
DEFAULTS = {
    "model": "zai-org/GLM-5.3",
    "provider": "together",
    "verifier_model": None,      # falls back to model
    "verifier_provider": None,   # falls back to provider
    "generation_temperature": 0.4,
    "generation_attempts": 3,
    # None = the provider's default (max for GLM-5.3 on Together).
    "generation_reasoning_effort": None,
    "verifier_reasoning_effort": None,
    "adults_only": True,
    "n_pilot": 50,
    # Catastrophic-failure guard after confirming-test sentences are cut. This
    # is deliberately low: answerability is judged by the verifier, while this
    # only rejects stems that retain almost no clinical content.
    "min_vignette_chars": 80,
    "min_investigation_options": 3,
    "max_workers": 8,
    "verbose": True,
}
PATH_KEYS = ("medqa_json", "categories_csv", "output_jsonl")

# Q2 mirrors Q1 one-for-one, so its option count is whatever the source question
# has -- 4 to 11 in the gastro pool, with labels running past E. Never
# hand-write this list: build_items zips labels against options and zip
# truncates SILENTLY, so a short list drops an option with no error at all.
INVESTIGATION_LABELS = tuple(string.ascii_uppercase)
PIPELINE_VERSION = 13


class RetryableItemError(RuntimeError):
    """A transient/model-output failure that must not be checkpointed."""

PREPARE_SYSTEM = """You are a {specialty} physician preparing an existing exam question for use in a reader study. You are given a SOURCE multiple-choice question: its stem split into numbered sentences, its options, its keyed correct answer, and an explanation.

You are NOT rewriting the question. The stem and its options are reused as they are. Supply only what is missing, and report on what is there.

Determine and return:

1. keyed_answer_is_diagnosis -- the test: would a clinician write this as a line on a differential diagnosis list? Set true only if the keyed answer, on its own, names a specific disease or condition a patient could be said to HAVE. Set false for anything else, INCLUDING BUT NOT LIMITED TO: an investigation, a laboratory value or panel, an anatomical location, a histological or imaging finding, a treatment, a patient description, a gene or gene mutation, a physical examination sign, a symptom stated alone (e.g. "diarrhea" is a symptom; "irritable bowel syndrome" is a diagnosis), a drug or exposure, a mechanism or pathophysiology description that does not itself name one specific condition (e.g. "obstruction of blood flow through a vessel" is a mechanism; name the condition it describes instead), or a self-referential option ("both of the above", "none of the above", "all of the following"). Apply the test to anything not listed rather than assuming it passes. Be strict: this decides whether the item is usable at all.

2. is_adult -- true if the patient is 18 or older; false for a neonate, infant, child or adolescent.

3. leak_sentence_indices and leak_clause_deletions -- the parts of the stem that must be removed because they report the result of the test that establishes the diagnosis, or otherwise name the diagnosis. The confirming finding -- a biopsy result, a named radiological sign, a diagnostic appearance on direct or endoscopic examination -- has to go, so a reader can still be asked what test to do next.

Make the SMALLEST cut that removes the leak:
  - leak_clause_deletions when only PART of a sentence leaks. Each entry gives the sentence index and the exact substring to delete, copied character for character from that sentence -- including any leading comma or conjunction, so that what remains still reads as a complete sentence. It must appear in that sentence exactly once.
  - leak_sentence_indices when the whole sentence leaks and nothing in it is worth keeping.
A sentence may appear in one of the two, never in both. Return empty lists if nothing leaks.

Do NOT remove ordinary presenting information: demographics, history, symptoms, physical examination, or routine initial labs. That holds even when such a fact shares a sentence with a leak -- cut the leaking clause and leave the fact. Never delete a negation ("no", "not", "denies", "without") on its own, and never change what the remaining text means.

4. investigations_by_option -- ONE investigation for EACH option in the source question, as an object keyed by the SAME letters the source uses. For every option, give the single test or procedure you would order IF THAT OPTION WERE THE CORRECT DIAGNOSIS.

Each entry must be the specific test you would actually order for that diagnosis, not a vague catch-all ("imaging", "blood tests") that would fit any option. Prefer the bare test name -- most entries need nothing more. Add the expected finding only as a LAST RESORT, when the test name alone leaves real ambiguity about what to order, never to add detail for its own sake.

What the entry must NOT do is reuse the wording of ANY option in the source question, its own or a rival's, including a plain-language translation of it. Naming the organ, vessel or analyte the test measures is fine and often unavoidable.

Two options often warrant the same test, and that is fine -- give both that same test, worded identically; they are merged into one answer option later. Do not invent a distinction a clinician would not make. Where the tests genuinely differ, keep them distinct by HOW the test is done -- the anatomical target, the specimen, the phase, the stain -- never by what it would show.

Never include a treatment. Use JSON null, not the string "null", for an option that no single test would establish.

5. cleaned_options -- the source's options with OCR damage, spelling and spacing corrected ONLY. Same keys, same meanings, same order. Do not reword, expand, shorten or re-order them. If an option is already clean, return it unchanged.

6. owning_discipline -- the single discipline that would manage this patient in routine practice, as one lowercase word or phrase (for example: gastroenterology, hepatology, dermatology, infectious_diseases, cardiology). Name the discipline that OWNS the condition, not every discipline that touches the workup.

Return a JSON object in the following format with no markdown or surrounding text:
{{
  "keyed_answer_is_diagnosis": true,
  "is_adult": true,
  "leak_sentence_indices": [2],
  "leak_clause_deletions": [{{"sentence_index": 4, "text": ", and biopsy showed non-caseating granulomas"}}],
  "investigations_by_option": {{"A": "the test for option A", "B": "the test for option B", "C": "...", "D": "..."}},
  "cleaned_options": {{"A": "...", "B": "...", "C": "...", "D": "..."}},
  "owning_discipline": "{specialty}"
}}"""

VIGNETTE_REVIEW_SYSTEM = """An exam vignette has been edited for a physician reader study: the sentences reporting the finding that confirms the diagnosis were cut out, so that a reader still has something to work out. YOUR ONE JOB IS TO CHECK THAT THIS EDIT WORKED.

You are told the intended diagnosis and the investigation that confirms it, so that you can check precisely what was supposed to be removed.

Set has_leakage to true ONLY if the vignette:
  - names the diagnosis outright, or an unambiguous synonym of it, or
  - reports the RESULT of the confirming investigation, or of any other test that would establish the diagnosis.

Set has_leakage to FALSE for ordinary presenting information, however strongly it points to the diagnosis: demographics, symptoms, history, risk factors, physical examination findings, and routine initial labs. A vignette is SUPPOSED to point toward its diagnosis -- that is what makes it answerable at all. Suggestive is not leaked. Only a stated diagnosis, or a reported confirmatory result, counts as leakage.

Also report:
- stops_before_result: true if the vignette ends before the result of the confirming investigation is reported.
- answerable_without_image: true if nothing the reader needs is only visible in a figure they were not given.
- parallel_options: true if the options are comparable in form, none standing out by length or specificity.
- reason: one or two sentences on what you found.

Report only what you observe in these fields. Do not decide whether the item should be used, and do not withhold or soften an observation because of what you think it would lead to.

Return a JSON object in the following format with no markdown or surrounding text:
{
  "has_leakage": false,
  "stops_before_result": true,
  "answerable_without_image": true,
  "parallel_options": true,
  "reason": "brief explanation"
}"""


def load_config(path):
    """Read a domain config, fill in the model/guard defaults, resolve paths.

    Nothing domain-specific is defaulted: a config that forgets `specialty` or
    `categories_csv` fails here rather than quietly running another domain's
    corpus under this one's name."""
    with open(path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    if not isinstance(raw, dict):
        raise TypeError(f"{path} must contain a YAML mapping")
    unknown = set(raw) - set(REQUIRED_KEYS) - set(DEFAULTS)
    if unknown:
        # A typo'd key would otherwise be ignored and the default used silently.
        raise KeyError(f"{path} has unknown config key(s): {sorted(unknown)}")
    missing = [k for k in REQUIRED_KEYS if raw.get(k) in (None, "", [], {})]
    if missing:
        raise KeyError(f"{path} is missing required config key(s): {missing}")

    cfg = {**DEFAULTS, **raw}
    cfg["verifier_model"] = cfg["verifier_model"] or cfg["model"]
    cfg["verifier_provider"] = cfg["verifier_provider"] or cfg["provider"]
    if not isinstance(cfg["pool_filters"], dict):
        raise TypeError(f"{path}: pool_filters must be a mapping of CSV column -> value")
    # Relative paths are relative to the repo, not to wherever this was invoked.
    for key in PATH_KEYS:
        cfg[key] = str(Path(cfg[key]) if Path(cfg[key]).is_absolute()
                       else REPO_ROOT / cfg[key])
    cfg["config_path"] = str(path)
    return cfg


def run_fingerprint(cfg):
    """Identify every prompt/config choice that changes checkpoint semantics.

    The SOURCE and the pool filters are in here as well as the prompts: two
    domains that differ only in corpus must not be able to share a checkpoint.
    The output path and the run-size knobs (n_pilot, max_workers, verbose) are
    not -- they change which items a run covers, not what an item means."""
    payload = {
        "pipeline_version": PIPELINE_VERSION,
        "prepare_system": PREPARE_SYSTEM,
        "vignette_review_system": VIGNETTE_REVIEW_SYSTEM,
        "model": cfg["model"],
        "provider": cfg["provider"],
        "verifier_model": cfg["verifier_model"],
        "verifier_provider": cfg["verifier_provider"],
        "specialty": cfg["specialty"],
        "in_scope_disciplines": cfg.get("in_scope_disciplines"),
        "medqa_json": cfg["medqa_json"],
        "categories_csv": cfg["categories_csv"],
        "pool_filters": cfg["pool_filters"],
        "adults_only": cfg.get("adults_only"),
        "generation_temperature": cfg.get("generation_temperature"),
        "min_vignette_chars": cfg.get("min_vignette_chars"),
        "min_investigation_options": cfg.get("min_investigation_options"),
    }
    # Opt-in (2026-10-11), and only added when set, so configs without them keep
    # their old fingerprint and existing checkpoints stay resumable.
    for key in ("generation_reasoning_effort", "verifier_reasoning_effort"):
        if cfg.get(key):
            payload[key] = cfg[key]
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


# ------------------------------------------------------------------ text utils

def normalize(s):
    """Lowercase, strip punctuation, collapse whitespace, so that source typos
    and punctuation stop masquerading as differences."""
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", (s or "").lower())).strip()


GENERIC_WORDS = {
    "disease", "diseases", "syndrome", "disorder", "disorders",
    "infection", "infections", "with", "without", "from",
    "related", "induced", "possible", "suspected",
}


def _content_tokens(s):
    return [t for t in normalize(s).split() if len(t) > 3 and t not in GENERIC_WORDS]


def _markers(s):
    """Digits and standalone single letters -- the characters that carry the
    whole distinction in names like "MEN type 1" / "type 2" or "hepatitis B" /
    "hepatitis C", and that every similarity measure otherwise rounds away."""
    n = normalize(s)
    return set(re.findall(r"\d", n)) | {t for t in n.split() if len(t) == 1 and t.isalpha()}


def answers_match(a, b, threshold=0.88):
    """True if two answer strings name the same thing. Biased toward false
    negatives: a missed match costs a manual check, a false match would hide a
    changed answer key."""
    na, nb = normalize(a), normalize(b)
    if not na or not nb:
        return False
    ma, mb = _markers(a), _markers(b)
    if ma and mb and ma != mb:
        return False
    if na in nb or nb in na:
        return True
    short, long_ = sorted((_content_tokens(a), _content_tokens(b)), key=len)
    if short and all(
        any(difflib.SequenceMatcher(None, t, u).ratio() >= 0.85 for u in long_)
        for t in short
    ):
        return True
    return difflib.SequenceMatcher(None, na, nb).ratio() >= threshold


PAEDIATRIC_WORDS = re.compile(
    r"\b(neonat\w*|newborn|infant|toddler|child|children|paediatric|pediatric|"
    r"premature|preterm|adolescen\w*|schoolboy|schoolgirl|breastfed|breastfeeding)\b",
    re.I,
)
AGE_PATTERN = re.compile(r"(\d+)[-\s]*(year|yr|month|week|day)[-\s]*old", re.I)

META_OPTION_PATTERN = re.compile(
    r"\b(both|none|all)\s+of\s+(the\s+(above|following)|these)\b", re.I
)


def is_paediatric(text):
    """The reader panel is adult GI specialists. Age wins over keywords, so an
    adult age overrides a stray mention ('a childhood history of...')."""
    text = text or ""
    ages = AGE_PATTERN.findall(text)
    if ages:
        return any(
            unit.lower().startswith(("month", "week", "day")) or int(n) < 18
            for n, unit in ages
        )
    return bool(PAEDIATRIC_WORDS.search(text))


PLACEHOLDER = re.compile(r"<[A-Za-z][^>]{3,}>")


def has_placeholder(obj):
    """The model echoing the schema's angle-bracket descriptions instead of
    filling them in. Cheap to check, and catastrophic when missed."""
    return bool(PLACEHOLDER.search(json.dumps(obj, ensure_ascii=False)))


def split_sentences(stem):
    """Split on sentence end followed by a capital or digit. Requiring
    whitespace after the period keeps lab values ("6.7 g/dL") intact, and
    requiring an uppercase/digit start keeps "i.e. the" intact. Lab blocks
    separated by newlines stay as one chunk, which is fine -- they are
    presentation facts and are never the thing that leaks.

    The second pattern handles this pool's OCR damage, where the space after a
    full stop is missing ("The urine potassium is 10 mEq/L.For the above
    patient, select..."). Without it a clinical fact and an embedded exam
    instruction become one unsplittable sentence, and cutting one cuts both.
    It fires only when a letter is followed by a full stop and then the start of
    a word (capital then lowercase), so decimals ("4.5"), unit strings and
    acronyms ("U.S.A") are untouched while "mEq/L.For" splits. The full stop is
    INSIDE the lookbehind, so it stays on the sentence it belongs to instead of
    being consumed and pasted back on later -- which matters now that clause
    offsets are resolved against these sentences character for character."""
    text = (stem or "").strip()
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])|(?<=[a-zA-Z]\.)(?=[A-Z][a-z])", text)
    return [p.strip() for p in parts if p and p.strip()]


# ------------------------------------------------------------------- pipeline

def format_source(q, sentences):
    numbered = "\n".join(f"[{i}] {s}" for i, s in enumerate(sentences))
    opts = "\n".join(f"{k}: {v}" for k, v in (q.get("answer_options") or {}).items())
    return (
        f"STEM SENTENCES:\n{numbered}\n\n"
        f"OPTIONS:\n{opts}\n\n"
        f"KEYED CORRECT ANSWER: {q.get('correct_answer', '')}\n\n"
        f"EXPLANATION:\n{q.get('explanation', '')}"
    )


BARE_NEGATORS = {"no", "not", "without", "never", "denies", "negative", "non"}


def resolve_edits(sentences, leak_indices, deletions):
    """Turn the model's sentence indices and quoted clauses into character spans.

    The OFFSETS ARE COMPUTED HERE, never supplied by the model: it may only
    quote text that already appears in the stem, so a clause cut can no more
    invent prose than a sentence cut can. Anything ambiguous raises ValueError,
    which the caller turns into a normal prepare retry -- a quote is either an
    exact single match or it is a malformed response, and fuzzy repair would
    reintroduce exactly the guessing this design removes.

    Returns {sentence_index: [(start, end), ...]}.
    """
    if not isinstance(leak_indices, list) or any(
        type(i) is not int or not 0 <= i < len(sentences) for i in leak_indices
    ):
        raise ValueError("bad_leak_indices")
    if len(set(leak_indices)) != len(leak_indices):
        raise ValueError("duplicate_leak_index")
    if deletions is None:
        deletions = []
    if not isinstance(deletions, list):
        raise ValueError("bad_leak_clause_deletions")

    spans = {i: [(0, len(sentences[i]))] for i in leak_indices}
    for edit in deletions:
        if not isinstance(edit, dict):
            raise ValueError("bad_clause_deletion")
        i, text = edit.get("sentence_index"), edit.get("text")
        if type(i) is not int or not 0 <= i < len(sentences):
            raise ValueError("bad_clause_sentence_index")
        if not isinstance(text, str) or not text.strip():
            raise ValueError("empty_clause_deletion")
        if i in leak_indices:
            raise ValueError("clause_and_whole_sentence_deletion")
        original = sentences[i]
        # The lookahead makes finditer report overlapping occurrences too, so a
        # quote that could land in two places is caught rather than silently
        # resolved to the first.
        matches = list(re.finditer("(?=" + re.escape(text) + ")", original))
        if len(matches) != 1:
            raise ValueError("clause_not_unique_exact_match")
        start, end = matches[0].start(), matches[0].start() + len(text)
        # A quote that starts or ends mid-word would leave a mangled fragment in
        # front of a physician.
        if ((start and original[start - 1].isalnum() and original[start].isalnum())
                or (end < len(original) and original[end - 1].isalnum()
                    and original[end].isalnum())):
            raise ValueError("mid_word_clause_deletion")
        # Deleting a lone negator inverts the sentence: "denies alcohol use"
        # becomes "alcohol use". Larger meaning changes are not detectable here
        # and are the reviewer's job.
        if normalize(text) in BARE_NEGATORS:
            raise ValueError("bare_negation_deletion")
        spans.setdefault(i, []).append((start, end))

    for i, intervals in spans.items():
        intervals.sort()
        if any(a[1] > b[0] for a, b in zip(intervals, intervals[1:])):
            raise ValueError("overlapping_deletions")
    return spans


def apply_edits(sentences, spans):
    """Remove the resolved spans. Whitespace and dangling punctuation are tidied;
    no word is ever added, recapitalised or joined in. Returns the kept sentence
    texts and a log of every edit, so each cut is auditable against its source."""
    kept, edit_log = [], []
    for i, original in enumerate(sentences):
        text = original
        for start, end in reversed(spans.get(i, [])):
            text = text[:start] + text[end:]
        if i in spans:
            text = re.sub(r"\s+", " ", text).strip()
            text = re.sub(r"\s+([,.;:!?])", r"\1", text)
            text = text.rstrip(" ,;:")
            if not any(c.isalnum() for c in text):
                text = ""
            edit_log.append({
                "sentence_index": i,
                "original": original,
                "retained": text,
                "deleted": [original[a:b] for a, b in spans[i]],
            })
        if text:
            kept.append(text)
    return kept, edit_log


def removed_from_stem(row):
    """Every piece of source text a row cut -- whole sentences and clauses alike
    -- for the human review sheets. `source_sentences_cut` alone would show a
    reviewer nothing whenever the cut was clause-level.

    Whole-sentence drops appear in the edit log too, with an empty `retained`,
    so those entries are skipped rather than listed twice."""
    texts = list(row.get("source_sentences_cut") or [])
    for edit in row.get("source_edits") or []:
        if edit.get("retained"):
            texts.extend(edit.get("deleted") or [])
    return [t.strip() for t in texts if t and t.strip()]


def _validate_prepared(prep, q, sentences, cfg):
    """Everything the model could get wrong that we can check deterministically.
    Returns a problem string, or None."""
    if not isinstance(prep, dict):
        return "not_an_object"
    if has_placeholder(prep):
        return "placeholder"

    try:
        resolve_edits(sentences, prep.get("leak_sentence_indices"),
                      prep.get("leak_clause_deletions"))
    except ValueError as exc:
        return str(exc)

    # Only checked for a source that will actually yield a Q2. When the keyed
    # answer is not a diagnosis the model correctly returns nothing here, and
    # demanding a mapping regardless spent three prepare calls per item and
    # then deferred it forever instead of letting it reach its proper
    # SOURCE_ANSWER_NOT_DIAGNOSIS drop.
    by_option = prep.get("investigations_by_option")
    if prep.get("keyed_answer_is_diagnosis"):
        if not isinstance(by_option, dict):
            return "bad_investigations_by_option"
        # Keyed by the SOURCE's own letters, one entry per diagnosis option.
        if set(by_option) != set(q.get("answer_options") or {}):
            return "investigation_keys_do_not_match_options"
        named = {k: str(v).strip() for k, v in by_option.items() if v and str(v).strip()}
        # The model can write the STRING "null" instead of the JSON value, which
        # "if v" does not catch (a non-empty string is truthy) -- observed once
        # in a pilot run, and it would otherwise reach a reader as a real answer
        # choice. Case-insensitive: seen as "null", not "Null" or "NULL", but a
        # retry is cheap and a leaked placeholder answer choice is not.
        if any(v.lower() == "null" for v in named.values()):
            return "literal_null_string"
        # Repeats are ALLOWED: two rival diagnoses can share a next test, and
        # when they do that shared test is simply the answer. build_items
        # collapses them into one option, so the floor counts what a reader will
        # actually be shown -- distinct tests -- not raw entries.
        if len({normalize(v) for v in named.values()}) < cfg.get("min_investigation_options", 3):
            return "too_few_investigations"

    cleaned = prep.get("cleaned_options")
    source_opts = q.get("answer_options") or {}
    if not isinstance(cleaned, dict) or set(cleaned) != set(source_opts):
        return "cleaned_options_keys_changed"
    if any(not str(v).strip() for v in cleaned.values()):
        return "cleaned_options_empty"

    # The cleanup pass must not quietly change what the keyed answer means.
    key = (q.get("correct_choice") or [None])[0]
    if key not in cleaned:
        return "keyed_choice_missing"
    if not answers_match(cleaned[key], q.get("correct_answer")):
        return "keyed_answer_altered"

    if len({normalize(v) for v in cleaned.values()}) != len(cleaned):
        return "duplicate_cleaned_option"

    if not str(prep.get("owning_discipline") or "").strip():
        return "empty_owning_discipline"

    return None


def prepare_source(client, cfg, q, sentences, qid, verbose):
    system = PREPARE_SYSTEM.format(specialty=cfg["specialty"])
    user = format_source(q, sentences)
    last = "call_failed"
    for attempt in range(cfg.get("generation_attempts", 3)):
        raw = _retry(
            lambda: call_llm(client, cfg["model"], cfg["provider"], system, user,
                             max_tokens=2000, temperature=cfg.get("generation_temperature", 0.4),
                             reasoning_effort=cfg.get("generation_reasoning_effort")),
            verbose=verbose, what="prepare",
        )
        if raw is None:
            continue
        try:
            prep = _parse_json(raw)
        except Exception:
            last = "parse_failed"
            if verbose:
                tqdm.tqdm.write(f"  [{qid}] prepare parse fail: {raw[:120]!r}")
            continue
        problem = _validate_prepared(prep, q, sentences, cfg)
        if problem is None:
            return prep, None
        last = problem
        if verbose:
            tqdm.tqdm.write(f"  [{qid}] prepare invalid (attempt {attempt+1}): {problem}")
    return None, last


VERDICT_BOOL_FIELDS = (
    "has_leakage", "stops_before_result", "answerable_without_image", "parallel_options",
)


def _validate_verdict(verdict):
    """Everything the verifier could get wrong that we can check deterministically.
    Returns a problem string, or None. Temperature is 0, so a rejected verdict is
    always worth a fresh attempt rather than accepting a degraded one."""
    if not isinstance(verdict, dict):
        return "not_an_object"
    if has_placeholder(verdict):
        return "placeholder"
    # Observed failure mode: the model echoes the input QUESTION object back
    # instead of answering it. Both keys are never legitimate verdict fields.
    if "lead_in" in verdict or "options" in verdict:
        return "echoed_input"
    if any(not isinstance(verdict.get(f), bool) for f in VERDICT_BOOL_FIELDS):
        return "bad_bool_field"
    # Nothing else now records whether the model engaged with the case, so an
    # empty reason is the one visible sign of a rubber-stamped verdict.
    if not str(verdict.get("reason") or "").strip():
        return "empty_reason"
    return None


def review_vignette(client, cfg, vignette, item, diagnosis,
                    confirming_investigation, verbose, attempts=3):
    """Check that cutting the confirming-test sentences actually worked.

    The reviewer IS told the diagnosis and the confirming investigation.
    Withholding them was measured and was the wrong call: leakage is the
    question "does this text give away X", which cannot be answered without
    knowing X. A blind reviewer had to guess the diagnosis first and then
    checked its guess, so whenever the guess was wrong it was checking the
    wrong target. On 8 vignettes that still contained the confirming result,
    a blind reviewer flagged 0 -- including one stating "Serum IgM anti-HAV
    is positive" -- while this informed version flagged every unambiguous
    one and produced no false positives on 12 correctly cut vignettes.

    The reviewer is not asked which option it would pick. Nothing downstream
    uses that, and asking for it invited the model to treat the review as
    optional and echo the question back instead of reviewing it."""
    # The question goes in as PLAIN TEXT, never as a JSON object. Handing this
    # model a JSON object and then asking for JSON back made it complete the
    # pattern it had just been shown, returning the question instead of a
    # review: measured at 44% of calls with a JSON question and 0% with this
    # plain-text form, same model, same items. It is the same input-mirroring
    # failure recorded in this module's header.
    options = "\n".join(f"{k}. {v}" for k, v in (item.get("options") or {}).items())
    user = (
        f"INTENDED DIAGNOSIS: {diagnosis}\n"
        f"CONFIRMING INVESTIGATION: {confirming_investigation}\n\n"
        f"CLINICAL VIGNETTE:\n{vignette}\n\n"
        f"QUESTION: {item['lead_in']}\n"
        f"OPTIONS:\n{options}"
    )
    for attempt in range(attempts):
        raw = _retry(
            lambda: call_llm(
                client,
                cfg["verifier_model"],
                cfg["verifier_provider"],
                VIGNETTE_REVIEW_SYSTEM,
                user,
                max_tokens=600,
                temperature=0,
                reasoning_effort=cfg.get("verifier_reasoning_effort"),
            ),
            verbose=verbose,
            what="vignette review",
        )
        if raw is None:
            continue
        try:
            verdict = _parse_json(raw)
        except Exception:
            if verbose:
                tqdm.tqdm.write(f"  vignette review parse fail: {raw[:120]!r}")
            continue
        problem = _validate_verdict(verdict)
        if problem is None:
            return verdict
        if verbose:
            tqdm.tqdm.write(f"  vignette review invalid (attempt {attempt + 1}): {problem}")
    return None


LEAD_IN_PATTERNS = re.compile(
    r"(which\s+(of\s+the\s+following\s+)?(is|would)"
    r"|what\s+(is|will\s+be|would\s+be)"
    r"|select\s+the|choose\s+the|identify\s+the"
    r"|(most\s+likely|probable|provisional)\s+diagnosis\s+is"
    r"|diagnosis\s+is\s*[-:]?\s*$"
    r"|next\s+(best\s+)?step)",
    re.I,
)


def _is_lead_in(sentence):
    """An exam instruction rather than a clinical fact."""
    s = sentence.strip()
    return s.endswith("?") or bool(LEAD_IN_PATTERNS.search(s))


def build_vignette(sentences, leak_indices, deletions):
    """The vignette is the source's own text, minus the sentences and clauses
    that leak the confirming test, minus its trailing lead-in question. Built in
    code: the model only ever chose indices and quoted existing substrings, so
    no text can be invented here.

    Returns (vignette, edit_log)."""
    spans = resolve_edits(sentences, leak_indices, deletions)
    kept, edit_log = apply_edits(sentences, spans)
    # Strip the source's own lead-in. Testing for "?" alone is not enough: this
    # pool writes them as "What will be the probable diagnosis -." and "For the
    # above patient, select the most likely diagnosis." Only TRAILING sentences
    # are considered, so a genuine clinical sentence mid-stem is never cut.
    #
    # A lab block glued straight to the lead-in with no sentence-ending period
    # ("...ALT: 112 U/L\nWhich of the following is the most likely diagnosis?")
    # is kept by split_sentences as ONE chunk, by design (see its docstring).
    # But the WHOLE chunk ends in "?", so testing it as a unit used to discard
    # the entire lab panel along with the actual lead-in -- 45/437 kept items
    # in the first full run lost a lab block this way, invisibly (no flag, no
    # leak_sentence_indices entry: this was a code bug, not an LLM decision).
    # Fix: for a chunk with embedded newlines, only the LAST physical line is
    # tested and stripped, so clinical content on earlier lines survives.
    while kept:
        sentence = kept[-1]
        if "\n" in sentence:
            head, _, tail = sentence.rpartition("\n")
            if not _is_lead_in(tail):
                break
            head = head.rstrip()
            if head:
                kept[-1] = head
            else:
                kept.pop()
            continue
        if not _is_lead_in(sentence):
            break
        kept.pop()
    # A clause cut can strip a sentence's final full stop -- this text is shown
    # to a physician, so put one back.
    vignette = " ".join(s if s.endswith((".", "!", "?", ":")) else s + "." for s in kept)
    return vignette, edit_log


def build_items(q, prep):
    """Q1 is the source's own question with its original option count.

    Q2 mirrors Q1: one investigation per diagnosis option, each the test you
    would order if that diagnosis were the right one. So choosing an
    investigation is choosing which hypothesis to pursue, which is what a
    clinician actually does, and "ordered the test for a diagnosis they did not
    name" becomes measurable.

    That mirroring is PREFERRED, NOT ENFORCED. Two rival diagnoses can genuinely
    share a next test -- a right upper quadrant ultrasound is the move whether
    you suspect acalculous or calculous cholecystitis -- and when they do, the
    shared test simply is the answer. Identical tests collapse into ONE option
    here, so Q2 can have fewer options than Q1. The alternative was worse: the
    model had to invent a difference that does not exist, or one option had to be
    dropped outright. Where the tests do differ the mapping is still one-to-one,
    so the "ordered the test for a diagnosis they did not name" measure survives
    everywhere except the collapsed options, where it is genuinely ambiguous.

    This only works because the reader answers Q1 on an earlier page and cannot
    change it. Shown side by side, a specialist would read the tests backwards
    to identify the intended diagnosis, and Q1 is the preregistered measure.

    Q2's options are relabelled and shuffled under their own seed, so position
    never maps between the two questions.
    """
    cleaned = prep["cleaned_options"]
    key = q["correct_choice"][0]
    correct_text = cleaned[key]

    dx_options = dict(cleaned)

    by_option = {
        k: str(v).strip()
        for k, v in prep["investigations_by_option"].items()
        if v and str(v).strip()
    }
    # Source order, so the correct investigation's position carries no signal
    # of its own before the shuffle. Options that name the same test collapse to
    # the first one seen, and the keyed label is looked up by TEXT rather than by
    # position -- if the keyed answer's test is also some rival's test, the
    # merged option is the correct one.
    ordered = [k for k in cleaned if k in by_option]
    label_by_test, ix_options = {}, {}
    for k in ordered:
        norm = normalize(by_option[k])
        if norm not in label_by_test:
            label = INVESTIGATION_LABELS[len(label_by_test)]
            label_by_test[norm] = label
            ix_options[label] = by_option[k]
    ix_key = label_by_test[normalize(by_option[key])]
    ix_correct = by_option[key]

    dx_item = {
        # The ranking third of the study ranks the options rather than picking
        # one, so the lead-in asks for that. Scoring is unchanged: correctness
        # is "the keyed option was ranked first", and correct_choice is still
        # the single keyed answer the preregistered analyses read.
        "lead_in": "Rank the diagnoses from most to least likely.",
        "options": dx_options,
        "correct_choice": key,
        "explanation": q.get("explanation") or "",
    }
    ix_item = {
        "lead_in": "Which of the following tests would be helpful to reach a diagnosis?",
        "options": ix_options,
        "correct_choice": ix_key,
        "explanation": f"{ix_correct} is the investigation that establishes {correct_text}.",
    }
    return dx_item, ix_item


def _shuffle_options(item, seed_key):
    """Deterministically shuffle any number of options without changing labels."""
    options = item.get("options") or {}
    labels = list(options)
    key = str(item.get("correct_choice", "")).strip()
    if key not in options or len(labels) < 2:
        return item

    correct_index = labels.index(key)
    order = list(range(len(labels)))
    random.Random(seed_key).shuffle(order)
    item["options"] = {
        labels[new_index]: options[labels[old_index]]
        for new_index, old_index in enumerate(order)
    }
    item["correct_choice"] = labels[order.index(correct_index)]
    return item


def _check(item, verdict):
    """Decide keep/reject HERE, from what the reviewer observed: no leaked
    result, stops at the right point, no image needed.

    The reviewer is not asked for a verdict of its own. It is a deterministic
    function of three booleans it already reports, and asking for it gave the
    model a channel to apply criteria we had explicitly ruled out: 3 of 77
    reviews returned "reject" while every one of their own booleans said the
    item was sound, two of them reasoning that "more than one option is
    defensible" -- exactly the rejection a ranking study must not make.

    Uniqueness of the best answer is NOT required, and parallel_options is
    recorded but does not gate, so nothing here rejects an item for being
    hard."""
    options = item.get("options") or {}
    key = str(item.get("correct_choice", "")).strip().upper()
    verdict = verdict or {}
    kept = (
        key in options
        and verdict.get("has_leakage") is False
        and verdict.get("stops_before_result") is True
        and verdict.get("answerable_without_image") is True
    )
    return key, kept

def _dead_row(qid, flags, **extra):
    row = {
        "source_question_id": qid,
        "vignette": None,
        "diagnosis_item": None,
        "investigation_item": None,
        "flags": flags,
        "diagnosis_kept": False,
        "investigation_kept": False,
        "pair_kept": False,
    }
    row.update(extra)
    return row


def process_medqa_case(qid, q, gen_client, ver_client, cfg, verbose):
    sentences = split_sentences(q["question"])
    if not sentences:
        return _dead_row(qid, ["EMPTY_STEM"])

    # Option count is unrestricted. Only structurally unusable source questions
    # are rejected before a paid call.
    source_options = q.get("answer_options")
    source_choices = q.get("correct_choice") or []
    if not isinstance(source_options, dict) or not source_options:
        return _dead_row(qid, ["INVALID_SOURCE_OPTIONS"])
    if not source_choices or source_choices[0] not in source_options:
        return _dead_row(qid, ["INVALID_SOURCE_KEY"])
    # A self-referential option ("both of the above") means nothing once
    # options are relabelled and shuffled -- there is no "above" any more.
    # This is a property of the SOURCE, not something the model can fix by
    # cleaning, so it is checked before the paid prepare call, not after.
    if any(META_OPTION_PATTERN.search(str(v)) for v in source_options.values()):
        return _dead_row(qid, ["META_OPTION_IN_SOURCE"])

    prep, err = prepare_source(gen_client, cfg, q, sentences, qid, verbose)
    if prep is None:
        raise RetryableItemError(f"prepare failed: {err}")
    return finish_item(qid, q, sentences, prep, ver_client, cfg, verbose)


def finish_item(qid, q, sentences, prep, ver_client, cfg, verbose):
    """Everything after a successful prepare call: build the vignette, review
    it, score the pair.

    Split out from process_medqa_case so a vignette-construction bugfix (or any
    change downstream of prepare) can be REPLAYED against an already-
    checkpointed `prepared` block -- no prepare call, no new generation cost --
    while staying byte-for-byte the same code path a fresh run would take."""
    if not prep.get("keyed_answer_is_diagnosis"):
        return _dead_row(qid, ["SOURCE_ANSWER_NOT_DIAGNOSIS"], prepared=prep)
    if cfg.get("adults_only", True) and prep.get("is_adult") is False:
        return _dead_row(qid, ["PAEDIATRIC_SOURCE"], prepared=prep)
    keyed_option = (q.get("correct_choice") or [None])[0]
    keyed_investigation = (prep.get("investigations_by_option") or {}).get(keyed_option)
    if not (keyed_investigation and str(keyed_investigation).strip()):
        return _dead_row(qid, ["NO_INVESTIGATION_ITEM"], prepared=prep)

    vignette, edit_log = build_vignette(
        sentences, prep["leak_sentence_indices"], prep.get("leak_clause_deletions")
    )
    extras = {"vignette": vignette, "prepared": prep, "source_edits": edit_log}
    if len(vignette) < cfg.get("min_vignette_chars", 80):
        return _dead_row(qid, ["STEM_TOO_SHORT_AFTER_CUT"], **extras)
    # Backstop: a source whose age is phrased in a way the pool filter missed.
    if cfg.get("adults_only", True) and is_paediatric(vignette):
        return _dead_row(qid, ["PAEDIATRIC_VIGNETTE"], **extras)

    dx_item, ix_item = build_items(q, prep)
    _shuffle_options(dx_item, f"medqa_{qid}:diagnosis")
    _shuffle_options(ix_item, f"medqa_{qid}:investigation")

    # A keyed diagnosis and its own keyed investigation should never be the
    # same text -- that only happens when the source's keyed "diagnosis" was
    # actually a test (prepare said keyed_answer_is_diagnosis=true regardless),
    # and Q2 then keyed the very same test as its own answer. Deterministic and
    # 100% reliable where the LLM gate sometimes is not, and checked before the
    # paid review call so a known-broken item never spends one.
    dx_answer_text = dx_item["options"][dx_item["correct_choice"]]
    ix_answer_text = ix_item["options"][ix_item["correct_choice"]]
    if normalize(dx_answer_text) == normalize(ix_answer_text):
        return _dead_row(qid, ["DIAGNOSIS_EQUALS_INVESTIGATION"], **extras)

    # ONE review per pair. Its gating checks (leakage, stopping point, missing
    # image) are all properties of the VIGNETTE, which both items share, so
    # reviewing the investigation item separately re-judged identical text:
    # across a 17-item pilot the second call rejected nothing and its
    # discipline field was never read.
    verdict = review_vignette(
        ver_client, cfg, vignette, dx_item,
        dx_item["options"][dx_item["correct_choice"]],
        str(keyed_investigation).strip(), verbose,
    )
    if verdict is None:
        raise RetryableItemError("vignette review failed")

    dx_key, vignette_ok = _check(dx_item, verdict)
    # Computed here, never asked of the model, but stored so the output rows
    # still carry a verdict for analysis.
    verdict["verdict"] = "keep" if vignette_ok else "reject"
    ix_key = str(ix_item.get("correct_choice", "")).strip().upper()

    allowed = {d.strip().lower() for d in cfg.get("in_scope_disciplines") or []}
    in_scope = (not allowed) or gpi._in_scope(prep, allowed)
    # The investigation item carries no separate LLM gate: its own quality
    # checks (exactly 4 distractors, none duplicated or empty) are
    # deterministic and already passed in _validate_prepared.
    dx_kept = ix_kept = vignette_ok and in_scope
    pair_kept = dx_kept and ix_kept

    flags = []
    if not in_scope:
        flags.append("OUT_OF_SCOPE")
    if prep["leak_sentence_indices"]:
        flags.append("LEAK_SENTENCES_CUT")
    if prep.get("leak_clause_deletions"):
        flags.append("LEAK_CLAUSES_CUT")

    return {
        "source_question_id": qid,
        "specialty": cfg["specialty"],
        "vignette": vignette,
        # The vignette review is stored on the diagnosis item, which is what it
        # was shown. The investigation item's verifier_* fields stay null
        # rather than repeating a verdict that was not passed its options.
        "diagnosis_item": gpi._item_row(dx_item, dx_key, None, verdict),
        "investigation_item": gpi._item_row(ix_item, ix_key, None, None),
        "source_sentences_cut": [sentences[i] for i in prep["leak_sentence_indices"]],
        # Every edit with its source sentence, so a clause cut can be audited
        # against what it was taken from without re-running the pipeline.
        "source_edits": edit_log,
        "prepared": prep,
        "flags": flags,
        "diagnosis_kept": dx_kept,
        "investigation_kept": ix_kept,
        "pair_kept": pair_kept,
        "gen_model": cfg["model"],
    }


def annotate(row, q):
    row["original_stem"] = q["question"]
    row["original_correct_answer"] = q.get("correct_answer")
    # Q1 is keyed to the source's own answer by construction, so this is a
    # sanity check that nothing downstream altered it, not a quality measure.
    dx = (row.get("diagnosis_item") or {}).get("correct_answer_text")
    row["keyed_answer_preserved"] = answers_match(dx, q.get("correct_answer")) if dx else None
    return row


def _source_id_sort_key(row):
    qid = str(row.get("source_question_id", ""))
    try:
        return 0, int(qid)
    except ValueError:
        return 1, qid



def load_pool(cfg):
    """Source questions that pass the config's category filters.

    `pool_filters` is column -> required value, compared as strings against the
    categories CSV, so a domain whose CSV names its columns differently is a
    config change rather than a code change. An unknown column raises instead of
    matching nothing: a filter that silently empties the pool looks exactly like
    a domain with no eligible questions."""
    filters = {k: str(v) for k, v in cfg["pool_filters"].items()}
    cats = {r["question_id"]: r
            for r in csv.DictReader(open(cfg["categories_csv"], encoding="utf-8"))}
    medqa = json.load(open(cfg["medqa_json"], encoding="utf-8"))["questions"]
    if cats:
        columns = set(next(iter(cats.values())))
        unknown = [c for c in filters if c not in columns]
        if unknown:
            raise KeyError(
                f"pool_filters names column(s) {unknown} that {cfg['categories_csv']} "
                f"does not have; it has {sorted(columns)}"
            )
    ids = sorted(
        (qid for qid, c in cats.items()
         if all(c.get(col) == want for col, want in filters.items()) and qid in medqa),
        key=int,
    )
    if not cfg.get("adults_only", True):
        return ids, list(ids), medqa
    adult = [qid for qid in ids if not is_paediatric(medqa[qid]["question"])]
    return ids, adult, medqa


def sample_ids(ids, n):
    step = max(1, len(ids) // n)
    return ids[::step][:n]


def write_rows_atomic(path: Path, rows: list[dict]) -> None:
    """Replace a JSONL file without exposing a partially rewritten final file."""
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8") as out:
        for row in rows:
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
        out.flush()
        os.fsync(out.fileno())
    os.replace(tmp, path)


def load_checkpoint(path: Path) -> list[dict]:
    """Load completed rows, recovering only a truncated final JSONL line."""
    if not path.exists():
        return []

    lines = path.read_text(encoding="utf-8").splitlines()
    rows: list[dict] = []
    seen: set[str] = set()
    for index, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            if index != len(lines) - 1:
                raise RuntimeError(
                    f"invalid JSON in checkpoint {path} at line {index + 1}"
                ) from exc
            print(f"Discarding truncated final checkpoint line in {path}")
            write_rows_atomic(path, rows)
            break

        qid = str(row.get("source_question_id", ""))
        if not qid:
            raise RuntimeError(f"checkpoint {path} line {index + 1} has no source_question_id")
        if qid in seen:
            raise RuntimeError(f"checkpoint {path} contains duplicate source_question_id {qid}")
        seen.add(qid)
        rows.append(row)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--config",
        default=str(DEFAULT_CONFIG),
        help=f"domain config YAML (default: {DEFAULT_CONFIG.relative_to(REPO_ROOT)})",
    )
    scope = ap.add_mutually_exclusive_group()
    scope.add_argument("--n", type=int, help="stride-sample this many questions (default: the config's n_pilot)")
    scope.add_argument("--all", action="store_true", help="process the complete eligible pool")
    ap.add_argument("--output", help="override the config's output_jsonl")
    ap.add_argument(
        "--restart",
        action="store_true",
        help="discard an existing output checkpoint instead of resuming it",
    )
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="show pool/checkpoint counts without API calls or writes",
    )
    args = ap.parse_args()
    cfg = load_config(args.config)
    out_path = Path(args.output) if args.output else Path(cfg["output_jsonl"])
    fingerprint = run_fingerprint(cfg)

    if args.restart and args.dry_run:
        ap.error("--restart and --dry-run cannot be combined")
    if args.n is not None and args.n <= 0:
        ap.error("--n must be positive")
    if args.restart and out_path.exists():
        out_path.unlink()

    all_ids, eligible_ids, medqa = load_pool(cfg)
    if not all_ids:
        raise SystemExit(
            f"No questions matched pool_filters {cfg['pool_filters']} in {cfg['categories_csv']}."
        )
    filter_desc = "+".join(f"{k}={v}" for k, v in cfg["pool_filters"].items())
    print(f"Config: {cfg['config_path']} | specialty={cfg['specialty']}")
    print(f"Filtered pool: {len(all_ids)} MedQA {cfg['specialty']} questions ({filter_desc})")
    if cfg.get("adults_only", True):
        n_ped = len(all_ids) - len(eligible_ids)
        print(f"  paediatric sources dropped: {n_ped} ({100*n_ped/len(all_ids):.0f}%) -> {len(eligible_ids)} adult")

    requested_n = args.n if args.n is not None else cfg["n_pilot"]
    picked = list(eligible_ids) if args.all else sample_ids(eligible_ids, requested_n)
    picked_set = set(picked)
    rows = load_checkpoint(out_path)
    done = {str(row["source_question_id"]) for row in rows}

    unexpected = done - picked_set
    if unexpected:
        examples = ", ".join(sorted(unexpected, key=int)[:5])
        raise SystemExit(
            f"{out_path} contains {len(unexpected)} question(s) outside this run's selection "
            f"(for example: {examples}). Use another --output or pass --restart."
        )
    models = {row.get("gen_model") for row in rows if row.get("gen_model")}
    if models and models != {cfg["model"]}:
        raise SystemExit(
            f"{out_path} contains model(s) {sorted(models)}, but this run uses {cfg['model']!r}. "
            "Use another --output or pass --restart."
        )
    fingerprints = {row.get("run_fingerprint") for row in rows}
    if rows and fingerprints != {fingerprint}:
        raise SystemExit(
            f"{out_path} was created by a different pipeline configuration "
            f"(found fingerprints: {sorted(str(f) for f in fingerprints)}; "
            f"current: {fingerprint}). Use another --output or pass --restart."
        )

    remaining = [qid for qid in picked if qid not in done]
    scope_name = "full pool" if args.all else f"stride sample of {len(picked)}"
    print(
        f"Selection: {scope_name} | checkpointed: {len(rows)} | remaining: {len(remaining)} "
        f"| model={cfg['model']} via {cfg['provider']}"
    )
    if args.dry_run:
        print("Dry run: no API calls or writes.")
        return

    out_path.parent.mkdir(parents=True, exist_ok=True)
    failed_qids = []
    if remaining:
        gen_client = make_client(cfg["provider"])
        ver_client = make_client(cfg["verifier_provider"])

        # Only the main thread writes. Each completed row is flushed and fsynced
        # before the next result, so a stopped run retains every reported item.
        with out_path.open("a", encoding="utf-8", buffering=1) as out:
            with ThreadPoolExecutor(max_workers=cfg["max_workers"]) as pool:
                futures = {
                    pool.submit(
                        process_medqa_case,
                        qid,
                        medqa[qid],
                        gen_client,
                        ver_client,
                        cfg,
                        cfg["verbose"],
                    ): qid
                    for qid in remaining
                }
                for fut in tqdm.tqdm(as_completed(futures), total=len(futures), desc="Generating"):
                    qid = futures[fut]
                    try:
                        row = annotate(fut.result(), medqa[qid])
                    except Exception as exc:
                        failed_qids.append(qid)
                        tqdm.tqdm.write(
                            f"  retryable error on {qid}: {exc} (not checkpointed)"
                        )
                        continue
                    row["gen_model"] = cfg["model"]
                    row["verifier_model"] = cfg["verifier_model"]
                    row["gen_reasoning_effort"] = cfg.get("generation_reasoning_effort")
                    row["verifier_reasoning_effort"] = cfg.get("verifier_reasoning_effort")
                    row["pipeline_version"] = PIPELINE_VERSION
                    row["run_fingerprint"] = fingerprint
                    out.write(json.dumps(row, ensure_ascii=False) + "\n")
                    out.flush()
                    os.fsync(out.fileno())
                    rows.append(row)

    # No deduplication. Two sources sharing a diagnosis are two different
    # patients -- measured on the full pool, 75% of what a diagnosis-based
    # dedupe would have dropped were genuinely distinct cases (two acute
    # pancreatitis vignettes 0.07 similar to each other). Reader priming is
    # handled when items are allocated to readers, not by discarding items.
    write_rows_atomic(out_path, rows)

    n = len(rows)
    kept = [r for r in rows if r["pair_kept"]]
    flags = Counter(f for r in rows for f in (r.get("flags") or []))
    altered = [r["source_question_id"] for r in kept if r.get("keyed_answer_preserved") is False]

    kept_pct = 100 * len(kept) / n if n else 0
    print(f"\n=== Paired-item results: {n} cases ===")
    print(f"pair_kept:          {len(kept)}/{n} ({kept_pct:.0f}%)")
    print(f"diagnosis_kept:     {sum(bool(r.get('diagnosis_kept')) for r in rows)}/{n}")
    print(f"investigation_kept: {sum(bool(r.get('investigation_kept')) for r in rows)}/{n}")
    print("\nflags:")
    for f, c in flags.most_common():
        print(f"  {f:28} {c}")
    print(f"\nkeyed answer altered in kept items (must be 0): {len(altered)} {altered or ''}")
    print(f"\nwrote {out_path}")
    if failed_qids:
        failed = sorted(failed_qids, key=lambda qid: _source_id_sort_key({"source_question_id": qid}))
        print(f"\n{len(failed)} item(s) were not checkpointed and will be retried: {failed}")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
