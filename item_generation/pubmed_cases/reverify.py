"""
reverify.py

Second verification pass that sees ONLY what a reader sees.

Why it exists: the verifier in generate_paired_items.py is given the source case
report, so when it "independently solves" an item it already knows the answer.
That makes it blind to the one failure this item format invites -- a diagnosis
question that cannot be answered from the vignette at all.

In a case report the diagnosis is usually established BY the confirming
investigation. Key Q1 to the diagnosis and Q2 to that investigation, and Q1 can
become circular: the reader is asked to produce an answer that only the test in
Q2 could deliver. Example from the first GLM-5.3 run (PMC13219148): the vignette
states that endoscopy and CT FAILED to find a primary tumour, then asks for the
most likely diagnosis, keyed to a metastatic RECTAL neuroendocrine tumour -- a
primary only revealed later by the 68Ga-DOTATOC PET that is Q2's answer, and one
the stem actively argues against by saying colonoscopy found nothing.

This pass withholds the source entirely and asks a reviewer to judge, from the
vignette alone, whether the keyed diagnosis is reachable, whether it's
circular, and whether the stem gives away or argues against an option.

Only circular / contradicted / stem-names-an-option gate the item (pair_kept
= false, flagged, never deleted). answerable_from_vignette does NOT gate,
even though it sounds like the most direct test of item quality: it is the
SAME model used everywhere else in this pipeline judging whether IT can
solve the item without the source, which conflates "the vignette lacks
information" with "this model's reasoning fell short" -- and this pool's own
base-arm accuracy (70.2%, WITH the source available) shows that gap is real.
It is surfaced as an advisory UNANSWERABLE flag for physician review instead.

Resumable: rows that already carry blind_check are skipped.

    python -m item_generation.pubmed_cases.reverify \
        --input Data/pubmed_cases/gastroenterology/generated/paired_items.jsonl \
        --config configs/item_generation/pubmed_paired_items_gastroenterology.yaml
"""

import argparse
import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import tqdm
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from item_generation.pubmed_cases.generate_paired_items import load_config, with_addendum  # noqa: E402  (also loads .env)
from item_generation.common.llm import make_client, call_llm, _parse_json, _retry, TokenLimitError  # noqa: E402


BLIND_SYSTEM = """You are reviewing a multiple-choice item for a physician reader study. You are shown ONLY what the reader will see: a clinical vignette and two questions asked from it. You are NOT shown the source case report, and you must not assume facts that are not in the vignette.

You are told which option each question is keyed to. Judge whether those keys are defensible given the vignette alone.

Return these fields:
- answerable_from_vignette: true if a competent {specialty} specialist, reading ONLY this vignette, could reach the keyed diagnosis as the single best answer. Set it false if the vignette lacks the findings needed to prefer that diagnosis over the other options.
- circular: true if the keyed DIAGNOSIS could only be established by performing the investigation that is the keyed answer to the second question. This is the failure to catch: the reader is being asked to already know what the next test would reveal.
- stem_names_an_option: true if the vignette NAMES one of the diagnosis options and asserts it as the diagnosis, the leading differential, or what the findings are "consistent with" or "suggestive of". Judge assertion, not mention. It is normal and correct for a vignette to give the patient's known conditions, current medications, anatomy, and tests that came back negative -- none of that counts. What counts is the stem telling the reader which diagnosis to favour, whether that is the keyed answer (which makes the item free) or a distractor (which steers the reader away from the key).
- contradicted_by_stem: true if the vignette contains a statement that argues AGAINST the keyed diagnosis - for example it reports that a test which would normally reveal that condition was performed and found nothing.
- workup_sequence_plausible: true if the investigations ALREADY performed in the vignette are what a competent clinician would have ordered by this point, in a sensible order. Set it false when the stem shows a workup that does not follow from the presenting complaint - a test that would not yet be indicated, or an obvious first-line test skipped. Case reports are often published BECAUSE the workup went wrong, and a vignette built from one inherits that, which makes the item read as broken or turns the anomaly into an unintended clue.
- missing_expected_workup: name, in a short phrase, any standard test a {specialty} specialist would consider essential for this presentation that the vignette does not report - for example serum amylase and lipase where pancreatitis is raised, or a coagulation screen before an intervention. NEVER name the investigation that is the keyed answer to Question 2, or anything equivalent to it: the vignette stops before that test BY DESIGN, and reporting its absence as a gap describes the format working correctly. Use "" if nothing essential is missing. Case reports document a narrative rather than a complete workup, so these gaps are common and are not automatically disqualifying.
- blind_answer: the letter you would choose for the diagnosis question, reading only the vignette. Give your genuine best answer even if you are unsure.
- investigation_reasonable: true if the keyed investigation is a defensible next step given the vignette.
- missing_information: one short phrase naming what the vignette would need for the diagnosis key to be sound, or "" if nothing is missing.
- reason: one short sentence.

A hard item is fine. An UNANSWERABLE item is not. Do not mark something unanswerable merely because it is difficult; mark it unanswerable when the vignette does not contain the information the key depends on.

Output ONLY this JSON object, no markdown or extra text:
{{"answerable_from_vignette":true,"circular":false,"stem_names_an_option":false,"contradicted_by_stem":false,"workup_sequence_plausible":true,"missing_expected_workup":"","blind_answer":"A","investigation_reasonable":true,"missing_information":"","reason":"..."}}"""


# Opt-in via check_giveaway_finding. Added for ophthalmology, where the written
# exam finding is often the diagnosis itself, which makes an item trivially easy
# without making it broken -- hence advisory unless giveaway_finding_gates is set.
GIVEAWAY_FIELD = """- giveaway_finding: true if the vignette reports one examination or imaging finding - a named sign, an eponym, or a description so characteristic - that a {specialty} specialist would recognise as settling the keyed diagnosis on its own, so the rest of the vignette is not needed to answer. A finding that merely narrows the differential does not count.
"""


def blind_system(cfg):
    system = BLIND_SYSTEM
    if cfg.get("check_giveaway_finding"):
        system = system.replace("- blind_answer:", GIVEAWAY_FIELD.replace("{specialty}", "{{specialty}}") + "- blind_answer:")
        system = system.replace('"missing_expected_workup":"",', '"missing_expected_workup":"","giveaway_finding":false,')
    return with_addendum(system.format(specialty=cfg["specialty"]), cfg.get("blind_addendum"))


def build_user(row):
    dx, ix = row["diagnosis_item"], row["investigation_item"]

    def opts(it):
        return "\n".join(f"  {k}. {v}" for k, v in (it["options"] or {}).items())

    return (
        f"VIGNETTE:\n{row['vignette']}\n\n"
        f"QUESTION 1: {dx['lead_in']}\n{opts(dx)}\n"
        f"KEYED ANSWER: {dx['correct_choice']}. {dx.get('correct_answer_text')}\n\n"
        f"QUESTION 2: {ix['lead_in']}\n{opts(ix)}\n"
        f"KEYED ANSWER: {ix['correct_choice']}. {ix.get('correct_answer_text')}"
    )


def check_row(row, client, cfg):
    system = blind_system(cfg)
    try:
        raw = _retry(
            lambda: call_llm(client, cfg.get("verifier_model", cfg["model"]),
                             cfg.get("verifier_provider", cfg["provider"]),
                             system, build_user(row), max_tokens=700,
                             reasoning_effort=cfg.get("verifier_reasoning_effort"),
                             hard_max_tokens=cfg.get("blind_max_tokens")),
            attempts=3, what="blind-verify")
    except TokenLimitError:
        # Non-empty, so a resume does not pay for the same cut-off again; gated below.
        return {"token_limit": True}
    if raw is None:
        return None
    try:
        return _parse_json(raw)
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--output", help="default: overwrite --input")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    cfg = load_config(args.config)
    rows = [json.loads(l) for l in open(args.input, encoding="utf-8")]
    # A failed call stores blind_check = {}. Testing for the KEY alone would treat
    # that as done and silently leave the row verified-by-default, which is how 16
    # unchecked rows survived the first pass. Test the value.
    todo = [r for r in rows if r.get("pair_kept") and not r.get("blind_check")]
    print(f"{len(rows)} rows | {sum(r['pair_kept'] for r in rows)} kept | "
          f"{len(todo)} to check")
    if not todo:
        print("Nothing to do.")
        return

    client = make_client(cfg.get("verifier_provider", cfg["provider"]))
    bar = tqdm.tqdm(total=len(todo), desc="Blind verify", unit="item")
    with ThreadPoolExecutor(max_workers=cfg.get("max_workers", 4)) as pool:
        futs = {pool.submit(check_row, r, client, cfg): r for r in todo}
        for fut in as_completed(futs):
            r = futs[fut]
            try:
                r["blind_check"] = fut.result() or {}
            except Exception as e:
                tqdm.tqdm.write(f"  error on {r.get('source_pmcid')}: {e}")
                r["blind_check"] = {}
            bar.update(1)
    bar.close()

    fails = {"circular": [], "contradicted": [], "stem_names": [], "giveaway": []}
    giveaway_gates = bool(cfg.get("giveaway_finding_gates"))
    for r in rows:
        bc = r.get("blind_check")
        if not bc:
            continue
        bad = []
        if bc.get("circular") is True:
            bad.append("CIRCULAR"); fails["circular"].append(r)
        if bc.get("contradicted_by_stem") is True:
            bad.append("CONTRADICTED"); fails["contradicted"].append(r)
        if bc.get("token_limit"):
            # Never let an item through unchecked.
            bad.append("BLIND_TOKEN_LIMIT")
        if bc.get("stem_names_an_option") is True:
            bad.append("STEM_NAMES_OPTION"); fails["stem_names"].append(r)
        if giveaway_gates and bc.get("giveaway_finding") is True:
            bad.append("GIVEAWAY_FINDING"); fails["giveaway"].append(r)
        if bad:
            r["flags"] = [f for f in r.get("flags", []) if f not in bad] + bad
            r["pair_kept"] = False
            r["diagnosis_kept"] = False

        # Advisory only. Both describe how faithfully the vignette reads as a real
        # encounter rather than whether the key is sound, and both were raised by
        # a reviewing gastroenterologist rather than guessed at, so they are
        # surfaced for the physician review to weigh instead of auto-dropping.
        # Guard the prompt rule in code as well: 6 of the first 21 flags named the
        # Q2 key, which the vignette is built to withhold.
        missing = (bc.get("missing_expected_workup") or "").strip()
        if missing:
            key_text = (r["investigation_item"].get("correct_answer_text") or "")
            words = lambda t: {w for w in re.findall(r"[a-z]{5,}", t.lower())}
            if words(missing) & words(key_text):
                bc["missing_expected_workup_suppressed"] = missing
                bc["missing_expected_workup"] = ""
                missing = ""

        # answerable_from_vignette is deliberately NOT a gate: it's the same
        # model judging whether IT could solve the item without the source,
        # which conflates "the vignette is missing information" with "this
        # model's reasoning fell short" -- and this pool's own base-arm
        # accuracy (70.2%, WITH the source available) shows that gap is real,
        # not hypothetical. A wrong call here is low-cost either way (yield
        # loss if reinstated, silent corruption if trusted), so it is
        # surfaced for physician review instead of auto-dropping, same as the
        # other two advisory checks below.
        advisory = []
        if bc.get("answerable_from_vignette") is False:
            advisory.append("UNANSWERABLE")
        if bc.get("workup_sequence_plausible") is False:
            advisory.append("ODD_WORKUP_SEQUENCE")
        if missing:
            advisory.append("MISSING_EXPECTED_LABS")
        if not giveaway_gates and bc.get("giveaway_finding") is True:
            advisory.append("GIVEAWAY_FINDING")
        if advisory:
            r["flags"] = [f for f in r.get("flags", []) if f not in advisory] + advisory

    kept = sum(r["pair_kept"] for r in rows)
    print(f"\ncircular (needs Q2's test) : {len(fails['circular'])}")
    print(f"contradicted by the stem   : {len(fails['contradicted'])}")
    print(f"stem names an option       : {len(fails['stem_names'])}")
    unanswerable = [r for r in rows if "UNANSWERABLE" in r.get("flags", [])]
    odd = [r for r in rows if "ODD_WORKUP_SEQUENCE" in r.get("flags", [])]
    miss = [r for r in rows if "MISSING_EXPECTED_LABS" in r.get("flags", [])]
    print(f"[advisory] unanswerable from vignette: {len(unanswerable)}")
    print(f"[advisory] odd workup order: {len(odd)}")
    print(f"[advisory] missing key labs: {len(miss)}")
    if cfg.get("check_giveaway_finding"):
        give = [r for r in rows if "GIVEAWAY_FINDING" in r.get("flags", [])]
        print(f"[{'gate' if giveaway_gates else 'advisory'}] giveaway finding: {len(give)}")
    print(f"pair_kept after this pass  : {kept}")

    shown = {id(r) for r in fails["circular"][:5]}
    for r in fails["circular"][:5]:
        bc = r["blind_check"]
        print(f"   {r['source_pmcid']:<14} {(r['diagnosis_item']['correct_answer_text'] or '')[:46]}"
              f" | {str(bc.get('reason'))[:70]}")

    if args.dry_run:
        print("\n(dry run, nothing written)")
        return
    out = Path(args.output or args.input)
    with out.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
