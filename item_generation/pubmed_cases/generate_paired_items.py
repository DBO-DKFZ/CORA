"""
generate_paired_items.py

Turn open-access case reports into PAIRED reader-study items: one shared
clinical vignette with two single-best-answer questions attached to it.

  Q1  most likely diagnosis          -> keyed to the confirmed condition
  Q2  most important next investigation -> keyed to the test that confirmed it

This is the case-report format for the urology / gastroenterology /
ophthalmology reader-study arms. It differs from generate_diagnosis_items.py in
three ways that matter:

  1. SEGMENT-THEN-WITHHOLD. The generator is made to split the report into
     A (presentation + initial workup), B1 (the investigation that established
     the diagnosis), B2 (the diagnosis itself) and C (treatment) before writing
     anything. Case reports narrate presentation -> workup -> diagnosis ->
     treatment in that order, so a model shown the whole text will happily copy
     the answer into the stem. Segmenting first is what prevents that.

  2. ONE STEM, TWO QUESTIONS. Both questions are asked from segment A only.
     Q2 deliberately does NOT reveal the diagnosis. Telling the reader the
     diagnosis and asking for treatment turns the item into recall, which
     saturates immediately (gastro already sits at 90.9% unaided) and removes
     the diagnostic uncertainty the reader study is built to measure -- whether
     exposure to an incorrect AI answer moves a physician off a correct workup.

  3. THE PAIR IS THE UNIT. A case is kept only if BOTH questions survive
     verification, because the reader study presents them together. Rows are
     written one per case report, not one per question.

Segments C and D (treatment, outcome) are extracted only to be discarded from
the stems; they are retained in the output purely as an answer-key audit trail
and must not reach the physician-facing export.

Two LLM passes, as in generate_diagnosis_items.py:
  GENERATE  -- segment, then write both items.
  VERIFY    -- an adversarial reviewer independently solves each item and checks
               leakage, single-correctness, groundedness, image dependence, and
               (new) that the stem stops before the confirming test is performed.

Resumable: source PMCIDs already in the output JSONL are skipped.

Usage:
    python -m item_generation.pubmed_cases.generate_paired_items \
        --config configs/item_generation/pubmed_paired_items_gastroenterology.yaml
"""

import argparse
import json
import random
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import tqdm
import yaml


# Reuse the transport / parsing helpers rather than copying them again.
from item_generation.common.llm import make_client, call_llm, _parse_json, _retry, TokenLimitError
from item_generation.pubmed_cases.generate_diagnosis_items import (
    format_case,
    load_records,
)

REQUIRED_KEYS = ("model", "provider", "specialty", "input_jsonl", "output_jsonl")

CHOICES = {"A", "B", "C", "D", "E"}


GENERATOR_SYSTEM = """You are a medical board-exam question writer. From a single published {specialty} case report, write ONE paired reader-study item: a single clinical vignette with TWO single-best-answer multiple-choice questions attached to it.

Work through these steps in order. Do not skip the segmentation step, and do not let information from a later segment appear in an earlier one.

STEP 1 - SEGMENT the case report into:
  A. PRESENTATION: demographics, history, symptoms, physical examination, and the routine initial workup (basic labs, initial imaging) - up to but NOT including the investigation that established the diagnosis.
  B1. CONFIRMING INVESTIGATION: the specific test, procedure or study that established the diagnosis (e.g. upper GI endoscopy, cystoscopy, temporal artery biopsy, MR cholangiopancreatography). Name the investigation itself, not its result.
  B2. DIAGNOSIS: the confirmed condition, and the finding that established it.
  C. MANAGEMENT: the treatment actually given.
  D. OUTCOME: everything after treatment began.

STEP 2 - WRITE THE SHARED VIGNETTE from segment A only.
  - It must read as a standalone clinical scenario. A physician should not be able to tell it was cut out of a longer report.
  - It must NOT name the condition in segment B2, or any near-synonym of it.
  - It must NOT state that the segment B1 investigation was performed, ordered, or planned, and must NOT report its result. The vignette stops at the point where a clinician would have to decide what to do next.
  - Findings from the routine initial workup in segment A may be included, and should be, since they are what make the item answerable.
  - The vignette is prose only. Do NOT append, embed or repeat either question sentence inside it - the lead_in fields carry those, and a reader who sees them twice is reading a malformed item.

STEP 3 - WRITE Q1 (DIAGNOSIS).
  - lead_in: "Which is the most likely diagnosis?"
  - Correct answer = the condition from segment B2.
  - CRITICAL - the diagnosis must be reachable from the vignette ALONE. In a case report the diagnosis is usually established BY the segment B1 investigation, so keying Q1 to it can make the question circular: the reader is asked for an answer that only the test in Q2 could produce. Before keying this question, check that segment A already contains findings that point to this condition ahead of any confirmatory test. If it does not - if the vignette says the workup failed to find the cause, or the diagnosis rests on a histological or molecular feature nobody could infer - then this case cannot support a diagnosis question. Say so by returning "diagnosis_item": null rather than writing an unanswerable item.
  - Do not key the answer to a feature that is itself a finding of the B1 investigation (an endoscopic appearance, a biopsy pattern, a specific receptor result).
  - Four distractors: real conditions a {specialty} physician would genuinely consider for this presentation. Prefer the differential the case report itself discusses; otherwise construct condition-matched alternatives (same organ system, similar acuity, plausible for this patient's age and sex). If the correct diagnosis carries a qualifying clause naming its cause, mechanism, or an associated finding ("X secondary to Y", "X with Z"), give every distractor a comparably specific qualifying clause of its own -- a plausible but wrong cause, mechanism or associated finding. A distractor left as the bare condition name while the correct answer carries extra clinical detail gives the answer away by its length alone.

STEP 4 - WRITE Q2 (NEXT INVESTIGATION).
  - lead_in: "Which of the following tests would be helpful to reach a diagnosis?"
  - Correct answer = the investigation from segment B1, named as a single test or procedure plus AT MOST one modifier (the site, the technique, or its single most important component) -- e.g. "diagnostic paracentesis with cytology", never "diagnostic paracentesis with fluid biochemistry, cell count, cytology, and CA19-9 measurement". Put any further detail about what the test measures or shows in the explanation field, not the option text. A compound list of everything the real test includes is itself a length tell: no invented distractor will ever accumulate that much detail, so the option text must not either, even though the source case mentions it.
  - Four distractors: investigations a physician might reasonably order at this point but which would not establish the diagnosis - e.g. a test appropriate for the common alternative explanation, a test that is premature, a test that is excessive for this severity, a test that would come later in the pathway. Match the correct investigation's structural complexity: if it names a specific site, technique or accompanying analysis, give each distractor a comparably specific procedure rather than a generic one-word test.
  - The answer must be a test, imaging study, laboratory panel, or procedure that produces a clinical finding. Do NOT key this question to a treatment, a decision to stop or change a medication, a dechallenge/rechallenge trial, or a clinical scoring or probability-assessment tool (e.g. Naranjo, Wells, Child-Pugh) -- none of those are investigations.

STEP 5 - LABEL AND SELF-CHECK.
  - requires_image: true if either question can only be answered by viewing an actual photograph, radiograph or histology slide because the finding is not described in words; otherwise false.
  - low_specificity: true if a competent {specialty} physician could answer both questions from general specialty knowledge without needing this case's particular details.

RULES FOR BOTH QUESTIONS:
  - Exactly 5 options labelled A-E, one unambiguously correct and four plausible.
  - Keep all five options structurally parallel. No option's word count may exceed the shortest option's by more than about 50% -- if that forces the correct answer to be shortened or a distractor lengthened, do that rather than leave the mismatch. No option may be identifiable as correct by being longer, more specific, or differently phrased than the others.
  - Both keyed answers must be verifiable from the case text.
  - The two questions must not be restatements of each other.
  - explanation is an audit note, not reader-facing copy: one sentence, no more than 25 words. Do not use it as a place to restate the full case.

Output ONLY this JSON object, no markdown and no surrounding text. Every value below is written as <a description in angle brackets>: REPLACE each one with real content from this case. Never return a field still containing a placeholder, an ellipsis, or the description itself, and never flatten the nested objects.
{{
  "segments": {{
    "A_presentation": "<brief summary, for audit only>",
    "B1_confirming_investigation": "<the investigation>",
    "B2_diagnosis": "<the condition>",
    "C_management": "<the treatment given>"
  }},
  "vignette": "<shared clinical stem, built from segment A only>",
  "diagnosis_item": {{
    "lead_in": "Which is the most likely diagnosis?",
    "options": {{"A": "<a candidate diagnosis>", "B": "<a candidate diagnosis>", "C": "<a candidate diagnosis>", "D": "<a candidate diagnosis>", "E": "<a candidate diagnosis>"}},
    "correct_choice": "A|B|C|D|E",
    "explanation": "<why this is correct, grounded in the case -- <=25 words>"
  }},
  "investigation_item": {{
    "lead_in": "Which of the following tests would be helpful to reach a diagnosis?",
    "options": {{"A": "<a candidate investigation>", "B": "<a candidate investigation>", "C": "<a candidate investigation>", "D": "<a candidate investigation>", "E": "<a candidate investigation>"}},
    "correct_choice": "A|B|C|D|E",
    "explanation": "<why this is correct, grounded in the case -- <=25 words>"
  }},
  "requires_image": false,
  "low_specificity": false
}}"""


VERIFIER_SYSTEM = """You are a strict, adversarial medical exam-item reviewer. You are given the SOURCE case report, a shared clinical vignette, and ONE multiple-choice question asked from that vignette. Evaluate it and return ONLY JSON.

Perform these checks:
- predicted_answer: independently solve the item using clinical reasoning and the source. Give the single letter (A-E) you believe is correct.
- single_correct: true if exactly one option is defensibly correct (not two equally valid, not none).
- has_leakage: true if the vignette names the diagnosis, or a near-synonym of it, that the reader is meant to work out.
- stops_before_result: true if the vignette stops BEFORE the confirming investigation. Set this false if the vignette states that the confirming investigation was performed, ordered or planned, or reports its result, or otherwise makes the answer to the "next investigation" question obvious by narrating that it was already done. This check applies to both questions, since a leaked test result gives away the diagnosis as well.
- grounded: true if the keyed correct answer is supported by the source case text.
- answerable_without_image: true if the item can be answered from the text alone, with no figure, photograph or slide required.
- parallel_options: true if the five options are structurally comparable, so that the correct one is not identifiable from its length, specificity or phrasing alone.
- owning_discipline: name the ONE clinical discipline that would take primary responsibility for diagnosing and treating the keyed diagnosis, chosen from exactly this list:
    gastroenterology, hepatology, gastrointestinal surgery, neurology, nephrology,
    pulmonology, cardiology, urology, haematology, oncology, infectious diseases,
    endocrinology, rheumatology, dermatology, ophthalmology, otolaryngology,
    gynaecology, general surgery, other
  Judge the DIAGNOSIS itself, not the presenting complaint, not the setting, and not who physically performs the test. A patient who first presented with a {specialty} complaint, or whose condition arose as a complication of treatment given for a {specialty} problem, still gets classified by whichever discipline owns the final diagnosis. For a tumour arising in an organ that {specialty} itself looks after, name {specialty} rather than oncology; use oncology only for tumours arising outside this specialty's organs.
- verdict: "keep" only if single_correct AND (not has_leakage) AND stops_before_result AND grounded AND answerable_without_image; otherwise "reject". parallel_options and owning_discipline are reported but do not themselves decide the verdict.
- reason: one short sentence.

Output ONLY this JSON object, no markdown or extra text:
{{"predicted_answer":"A","single_correct":true,"has_leakage":false,"stops_before_result":true,"grounded":true,"answerable_without_image":true,"parallel_options":true,"owning_discipline":"gastroenterology","verdict":"keep","reason":"..."}}"""


def with_addendum(system, addendum):
    """Insert config-supplied, specialty-specific rules just before the prompt's
    output-format block. Empty addendum -> prompt unchanged, so specialties that
    don't set one keep the exact prompt their items were generated with."""
    addendum = (addendum or "").strip()
    if not addendum:
        return system
    marker = "Output ONLY this JSON object"
    i = system.rfind(marker)
    return system[:i] + addendum + "\n\n" + system[i:]


def load_config(path):
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    missing = [k for k in REQUIRED_KEYS if k not in cfg]
    if missing:
        raise KeyError(f"Missing required config keys: {missing}")
    return cfg


def verify_item(client, cfg, vignette, item, case_text, verbose):
    """Adversarially verify one of the two questions. The verifier sees the
    shared vignette separately from the question so it can judge leakage and
    the stops_before_result check against the stem the reader will actually see."""
    vmodel = cfg.get("verifier_model", cfg["model"])
    vprovider = cfg.get("verifier_provider", cfg["provider"])
    user = (
        f"SOURCE CASE REPORT:\n{case_text}\n\n"
        f"SHARED VIGNETTE SHOWN TO THE READER:\n{vignette}\n\n"
        f"QUESTION UNDER REVIEW:\n{json.dumps(item, ensure_ascii=False)}"
    )
    try:
        raw = _retry(
            lambda: call_llm(client, vmodel, vprovider,
                             with_addendum(VERIFIER_SYSTEM.format(specialty=cfg["specialty"]),
                                           cfg.get("verifier_addendum")),
                             user, max_tokens=600,
                             reasoning_effort=cfg.get("verifier_reasoning_effort"),
                             hard_max_tokens=cfg.get("verifier_max_tokens")),
            verbose=verbose, what="verify",
        )
    except TokenLimitError:
        # No verdict -> the item is rejected; the marker lets process_case flag why.
        return {"token_limit": True}
    if raw is None:
        return None
    try:
        return _parse_json(raw)
    except Exception:
        return None


def _shuffle_options(item, seed_key):
    """Spread the keyed answer across A-E.

    Measured on the existing diagnosis-only sets (pubmed_derma/vignettes.jsonl
    n=1061, Data/pubmed_cases/gastroenterology/generated/diagnosis_items.jsonl n=165): the keyed answer is A in 74% of
    kept items in BOTH, and E in 0%. Generators put the right answer first, and
    answering models are known to favour early options, so the bias inflates
    measured accuracy and leaves one distractor dead.

    Shuffling happens BEFORE verification, so the verifier has to solve the item
    rather than lean on position. Seeded by pmcid + item name so runs are
    reproducible and resumable.
    """
    opts = item.get("options") or {}
    key = str(item.get("correct_choice", "")).strip().upper()[:1]
    letters = sorted(k for k in opts if k in CHOICES)
    if key not in letters or len(letters) < 2:
        return item
    old_pos = letters.index(key)
    order = list(range(len(letters)))
    random.Random(seed_key).shuffle(order)
    item["options"] = {letters[j]: opts[letters[order[j]]] for j in range(len(letters))}
    item["correct_choice"] = letters[order.index(old_pos)]
    return item


def _in_scope(verdict, allowed):
    """Whether the keyed diagnosis belongs to this specialty.

    Asking the verifier for an in-scope boolean directly proved unstable: across
    three pilot runs the same 30 cases gave 9 out-of-scope rejections on one
    wording (3 of them wrong, e.g. Wilson's disease rejected because a slit-lamp
    exam is done by ophthalmology) and 2 on a softer wording (letting through
    pleural mesothelioma, ICI encephalitis and HEV glomerulonephritis). Naming
    which discipline owns the diagnosis is a far steadier judgement, and keeping
    the decision here means the allowlist can be retuned without another run.
    """
    d = str((verdict or {}).get("owning_discipline") or "").strip().lower()
    if not d:
        return True   # unclassified: leave it for physician review rather than drop it
    return d in allowed


def _check(item, verdict):
    """An item is kept only if the verifier passes it AND independently arrives
    at the keyed answer. Agreement is the real filter; the boolean checks catch
    the failure modes the verifier might solve around."""
    key = str(item.get("correct_choice", "")).strip().upper()[:1]
    pred = str((verdict or {}).get("predicted_answer", "")).strip().upper()[:1]
    kept = (
        (verdict or {}).get("verdict") == "keep"
        and pred == key
        and key in CHOICES
    )
    return key, pred, kept


def _item_row(item, key, pred, verdict):
    return {
        "lead_in": item.get("lead_in"),
        "options": item.get("options"),
        "correct_choice": key,
        "correct_answer_text": (item.get("options") or {}).get(key),
        "explanation": item.get("explanation"),
        "verifier_predicted": pred,
        "verifier_verdict": (verdict or {}).get("verdict"),
        "verifier_reason": (verdict or {}).get("reason"),
        "single_correct": (verdict or {}).get("single_correct"),
        "has_leakage": (verdict or {}).get("has_leakage"),
        "stops_before_result": (verdict or {}).get("stops_before_result"),
        "grounded": (verdict or {}).get("grounded"),
        "answerable_without_image": (verdict or {}).get("answerable_without_image"),
        "parallel_options": (verdict or {}).get("parallel_options"),
        "owning_discipline": (verdict or {}).get("owning_discipline"),
    }


def process_case(record, gen_client, ver_client, cfg, verbose):
    body_char_limit = cfg.get("body_char_limit", 14000)
    body_len = len(record.get("body") or "")
    if body_len > body_char_limit:
        # Truncating a long case and generating from the partial document
        # measurably hurt quality (gastro production run: 32% vs 39% kept,
        # ~4x the DEGENERATE rate) -- probably because cutting mid-document
        # leaves the model a less coherent structure to segment. Skipping
        # oversized cases entirely, for free, before any API call, is cheaper
        # and safer than paying to generate from a truncated one. Writes a row
        # (rather than returning None) so this pmcid is marked done and is not
        # retried forever on resume, and so the exclusion is auditable like
        # every other drop reason.
        return {
            "source_pmcid": record.get("pmcid"),
            "source_pmid": record.get("pmid"),
            "source_doi": record.get("doi"),
            "source_title": record.get("title"),
            "source_journal": record.get("journal"),
            "earliest_public_date": record.get("earliest_public_date"),
            "specialty": cfg["specialty"],
            "vignette": None,
            "diagnosis_item": None,
            "investigation_item": None,
            "requires_image": None,
            "segments": None,
            "flags": ["TOO_LONG"],
            "diagnosis_kept": False,
            "investigation_kept": False,
            "pair_kept": False,
            "gen_model": cfg["model"],
            "body_chars": body_len,
        }
    case_text = format_case(record, body_char_limit)
    system = with_addendum(GENERATOR_SYSTEM.format(specialty=cfg["specialty"]),
                           cfg.get("generator_addendum"))
    # temp 0 is greedy decoding, and greedy decoding is what produces the
    # degenerate failure mode -- the model loops and echoes the schema
    # template's placeholders back verbatim instead of filling them in.
    # Measured on GLM-5.3 over 20 cases: temp 0 degenerated 4/20 (plus 1 parse
    # fail); temp 0.4 degenerated 3/20 and had no parse failures. Config-driven
    # so the verifier and other generators keep their existing temp-0 behaviour.
    gen_temperature = cfg.get("generation_temperature", 0)
    # generation_max_tokens is now ENFORCED (sent as max_tokens); before
    # 2026-10-11 call_llm silently dropped it. generation_reasoning_effort was
    # added the same day: GLM-5.3 on Together had started thinking ~20-35k
    # tokens per case (vs a few k on 2026-10-05), and a cap alone just cut every
    # call off mid-thought. A call that hits the cap is recorded as a drop
    # below, not retried, since a retry would pay for the same cut-off again.
    try:
        raw = _retry(
            lambda: call_llm(gen_client, cfg["model"], cfg["provider"], system, case_text,
                             max_tokens=cfg.get("generation_max_tokens", 6000), temperature=gen_temperature,
                             reasoning_effort=cfg.get("generation_reasoning_effort"),
                             hard_max_tokens=cfg.get("generation_max_tokens")),
            verbose=verbose, what="generate",
        )
    except TokenLimitError:
        if verbose:
            tqdm.tqdm.write(f"  {record.get('pmcid')} hit generation_max_tokens -- recorded as GEN_TOKEN_LIMIT")
        return {
            "source_pmcid": record.get("pmcid"),
            "source_pmid": record.get("pmid"),
            "source_doi": record.get("doi"),
            "source_title": record.get("title"),
            "source_journal": record.get("journal"),
            "earliest_public_date": record.get("earliest_public_date"),
            "specialty": cfg["specialty"],
            "vignette": None,
            "diagnosis_item": None,
            "investigation_item": None,
            "requires_image": None,
            "segments": None,
            "flags": ["GEN_TOKEN_LIMIT"],
            "diagnosis_kept": False,
            "investigation_kept": False,
            "pair_kept": False,
            "gen_model": cfg["model"],
            "gen_reasoning_effort": cfg.get("generation_reasoning_effort"),
        }
    if raw is None:
        # GLM-5.3 can spend the whole budget reasoning and return no content
        # (finish_reason=length). No row is written, so a resume retries it.
        if verbose:
            tqdm.tqdm.write(f"  empty generation for {record.get('pmcid')} (token budget used up?) -- will retry on resume")
        return None
    try:
        pair = _parse_json(raw)
    except Exception:
        if verbose:
            tqdm.tqdm.write(f"  parse fail for {record.get('pmcid')}: {raw[:200]!r}")
        return None

    vignette = pair.get("vignette")
    dx_item = pair.get("diagnosis_item") or {}
    ix_item = pair.get("investigation_item") or {}
    if "diagnosis_item" in pair and pair["diagnosis_item"] is None:
        # The prompt's sanctioned way of saying "this case cannot support a
        # diagnosis question". Record it as a drop: returning None here would
        # pay to regenerate the same refusal on every resume.
        return {
            "source_pmcid": record.get("pmcid"),
            "source_pmid": record.get("pmid"),
            "source_doi": record.get("doi"),
            "source_title": record.get("title"),
            "source_journal": record.get("journal"),
            "earliest_public_date": record.get("earliest_public_date"),
            "specialty": cfg["specialty"],
            "vignette": vignette,
            "diagnosis_item": None,
            "investigation_item": None,
            "requires_image": pair.get("requires_image"),
            "diagnosis_basis": pair.get("diagnosis_basis"),
            "segments": pair.get("segments"),
            "flags": ["NO_DIAGNOSIS_ITEM"],
            "diagnosis_kept": False,
            "investigation_kept": False,
            "pair_kept": False,
            "gen_model": cfg["model"],
        }
    if not vignette or not dx_item or not ix_item:
        if verbose:
            tqdm.tqdm.write(f"  incomplete generation for {record.get('pmcid')} (missing vignette or item) -- will retry on resume")
        return None

    pmcid = record.get("pmcid") or ""
    _shuffle_options(dx_item, f"{pmcid}:diagnosis")
    _shuffle_options(ix_item, f"{pmcid}:investigation")

    dx_verdict = verify_item(ver_client, cfg, vignette, dx_item, case_text, verbose) or {}
    ix_verdict = verify_item(ver_client, cfg, vignette, ix_item, case_text, verbose) or {}

    dx_key, dx_pred, dx_kept = _check(dx_item, dx_verdict)
    ix_key, ix_pred, ix_kept = _check(ix_item, ix_verdict)

    allowed = {d.strip().lower() for d in cfg.get("in_scope_disciplines") or []}
    in_scope = (not allowed) or _in_scope(dx_verdict, allowed)
    dx_kept = dx_kept and in_scope
    ix_kept = ix_kept and in_scope

    # The reader study presents both questions from one case, so the pair is the
    # unit: keeping a diagnosis question whose partner was rejected would leave a
    # case that cannot be used.
    pair_kept = dx_kept and ix_kept

    flags = []
    if pair.get("low_specificity"):
        flags.append("LOW_SPECIFICITY")
    if pair.get("requires_image"):
        flags.append("REQUIRES_IMAGE")
    if not (dx_verdict.get("parallel_options", True) and ix_verdict.get("parallel_options", True)):
        flags.append("NON_PARALLEL_OPTIONS")
    if not in_scope:
        flags.append("OUT_OF_SCOPE")
    if dx_verdict.get("token_limit") or ix_verdict.get("token_limit"):
        flags.append("VERIFIER_TOKEN_LIMIT")

    return {
        "source_pmcid": record.get("pmcid"),
        "source_pmid": record.get("pmid"),
        "source_doi": record.get("doi"),
        "source_title": record.get("title"),
        "source_journal": record.get("journal"),
        # Contamination control: the audited earliest public appearance, not the
        # stored publication year, which is unreliable.
        "earliest_public_date": record.get("earliest_public_date"),
        "specialty": cfg["specialty"],
        "vignette": vignette,
        "diagnosis_item": _item_row(dx_item, dx_key, dx_pred, dx_verdict),
        "investigation_item": _item_row(ix_item, ix_key, ix_pred, ix_verdict),
        "requires_image": pair.get("requires_image"),
        # Only asked for when a generator_addendum requests it (ophthalmology:
        # "pattern" vs "integrative"); None everywhere else.
        "diagnosis_basis": pair.get("diagnosis_basis"),
        # Audit trail only. Must NOT reach the physician-facing export.
        "segments": pair.get("segments"),
        "flags": flags,
        "diagnosis_kept": dx_kept,
        "investigation_kept": ix_kept,
        "pair_kept": pair_kept,
        "gen_model": cfg["model"],
        # Rows made before 2026-10-11 ~15:30 lack these keys: they ran at the
        # provider's default (long) thinking.
        "gen_reasoning_effort": cfg.get("generation_reasoning_effort"),
        "verifier_reasoning_effort": cfg.get("verifier_reasoning_effort"),
    }


def load_date_audit(path) -> dict:
    """earliest_public_date lives in the date-audit sidecar, not in the clean
    corpus, and the corpus's stored `year` is not a reliable substitute."""
    if not path:
        return {}
    dates = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            try:
                d = json.loads(line)
            except Exception:
                continue
            if d.get("pmcid"):
                dates[d["pmcid"]] = d.get("earliest_public_date")
    return dates


def load_done_pmcids(path: Path) -> set:
    """PMCIDs to SKIP on a resume.

    A DEGENERATE row (the model echoed the schema template) is deliberately NOT
    counted as done, so a resume retries it instead of leaving it permanently
    stuck at pair_kept=false. That gap let 15 degenerate rows from the first
    production run go unrecovered even after the prompt was tightened, because
    load_done_pmcids treated "produced a row" and "produced a usable row" as the
    same thing.
    """
    if not path.exists():
        return set()
    done = set()
    with open(path, encoding="utf-8") as f:
        for line in f:
            try:
                row = json.loads(line)
            except Exception:
                continue
            if "DEGENERATE" in (row.get("flags") or []):
                continue
            pmcid = row.get("source_pmcid")
            if pmcid:
                done.add(pmcid)
    return done


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    cfg = load_config(args.config)
    verbose = cfg.get("verbose", True)
    output_path = Path(cfg["output_jsonl"])
    output_path.parent.mkdir(parents=True, exist_ok=True)

    records = load_records(cfg["input_jsonl"], cfg.get("sample_size"))
    done = load_done_pmcids(output_path)
    remaining = [r for r in records if r.get("pmcid") not in done]

    dates = load_date_audit(cfg.get("dateaudit_jsonl"))
    for r in remaining:
        r["earliest_public_date"] = dates.get(r.get("pmcid"))

    print(f"Specialty: {cfg['specialty']}")
    if cfg.get("dateaudit_jsonl"):
        n_dated = sum(1 for r in remaining if r.get("earliest_public_date"))
        print(f"Date audit: {n_dated}/{len(remaining)} cases matched")
    print(f"Cases: {len(records)} | done: {len(done)} | remaining: {len(remaining)}")
    if not remaining:
        print("Nothing to do.")
        return

    gen_client = make_client(cfg["provider"])
    ver_client = make_client(cfg.get("verifier_provider", cfg["provider"]))

    n_pairs = n_kept = 0
    out = open(output_path, "a", encoding="utf-8")
    bar = tqdm.tqdm(total=len(remaining), desc="Generating", unit="case")
    with ThreadPoolExecutor(max_workers=cfg.get("max_workers", 4)) as pool:
        futures = {pool.submit(process_case, r, gen_client, ver_client, cfg, verbose): r for r in remaining}
        for fut in as_completed(futures):
            r = futures[fut]
            try:
                row = fut.result()
            except Exception as e:
                tqdm.tqdm.write(f"  error on {r.get('pmcid')}: {e}")
                row = None
            if row:
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
                out.flush()
                n_pairs += 1
                n_kept += bool(row["pair_kept"])
                if verbose:
                    status = "kept" if row["pair_kept"] else (
                        f"rejected (dx={row['diagnosis_kept']}, ix={row['investigation_kept']})"
                    )
                    extra = f" flags={','.join(row['flags'])}" if row["flags"] else ""
                    tqdm.tqdm.write(f"  [{r.get('pmcid')}] {status}{extra}")
            bar.update(1)
            bar.set_postfix(pairs=n_pairs, kept=n_kept)
    bar.close()
    out.close()
    print(f"\nDone. {n_kept}/{n_pairs} pairs kept across {len(remaining)} cases -> {output_path}")


if __name__ == "__main__":
    main()
