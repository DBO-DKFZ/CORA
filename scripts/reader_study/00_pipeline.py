"""
Run one arm of a reader study through the pipeline, and report where it stands.

One arm config (configs/reader_study/arms/*.yaml) holds everything an arm needs;
this runner calls the existing step scripts with the right folders and flags,
so nothing has to be retyped per step. Each stage writes its own folder under
the arm's workdir and never edits an earlier one:

    <workdir>/1_sampled/       01 sample  (+ 01b PubMed cases, + 01c Q2 -- ranking arm)
    <workdir>/2_spellchecked/  02 spelling/grammar
    <workdir>/3_highlighted/   03 source highlighting (+ 03b fallback model for sources left unmarked)
    <workdir>/4_final/         04 question bolding; 06b source_names.json, 05 PDFs, 06 file_urls.json go here too
    <workdir>/logs/            one log per stage run
    <workdir>/.cache/          LLM reply caches (survive redoing a stage)

Usage (one step at a time):
    python scripts/reader_study/00_pipeline.py <arm.yaml> status         # what's done, what's next
    python scripts/reader_study/00_pipeline.py <arm.yaml> next           # run the next step, then stop
    python scripts/reader_study/00_pipeline.py <arm.yaml> redo <step>    # redo a step (deletes it and every later step)

The arm config can also be passed as --config <arm.yaml>, before or after the command.
Steps: sample, spelling, highlight, bold, names, render, upload, form.
(names is skipped for arms without a `source_names:` block.)

Nothing costly or public happens without a yes:
  - steps that call an LLM (sample cleaning, spelling, highlight, bold) say
    which model and how many items, then ask before running;
  - sample and form show a free preview (dry run) first;
  - form asks "Create the live Jotforms?" after its preview;
  - redo always asks, and lists what it will delete.
"""

import argparse
import json
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent

STAGES = ["sample", "spelling", "highlight", "bold", "names", "render", "upload", "form"]
STAGE_DIRS = {"sample": "1_sampled", "spelling": "2_spellchecked", "highlight": "3_highlighted", "bold": "4_final"}
FOLDER_STAGES = list(STAGE_DIRS)            # stages that own a folder
RESUMABLE = {"spelling", "highlight", "bold"}  # their scripts pick up where a failed run stopped
PREVIEWED = {"sample", "form"}             # free dry run shown before asking
FORMS_MARKER = "forms_created.txt"          # written in the workdir after live forms are built

FORM_SCRIPTS = {"mcq": "07_create_jotform_survey.py", "ranking": "07_create_jotform_survey_ranking.py"}


# ── Arm config ─────────────────────────────────────────────────────────────────

class Arm:
    def __init__(self, path: str):
        self.path = Path(path)
        cfg = yaml.safe_load(self.path.read_text(encoding="utf-8"))
        self.name = cfg["arm"]
        self.specialty = cfg["specialty"]
        self.workdir = REPO_ROOT / cfg["workdir"]
        self.sample_config = REPO_ROOT / cfg["sample"]["config"]
        sc = yaml.safe_load(self.sample_config.read_text(encoding="utf-8"))
        self.n_groups = sc["n_groups"]
        self.clean_model = f"{sc.get('provider', '?')}/{sc.get('model', '?')}"
        self.pubmed = cfg.get("pubmed")
        if sc.get("fixed_groups") and self.pubmed:
            # 01 already places the hand-picked PubMed cases; 01b would add random ones on top.
            raise SystemExit(f"{self.sample_config.name} uses fixed_groups, so remove the `pubmed:` block from "
                             f"{self.path.name} (list PubMed cases in the picks file, pubmed_input_csv in the sample config)")
        self.cases_per_group = sc["n_correct"] + sc["n_incorrect"] + (
            self.pubmed["n_correct"] + self.pubmed["n_incorrect"] if self.pubmed else 0)
        self.incorrect_per_group = sc["n_incorrect"] + (self.pubmed["n_incorrect"] if self.pubmed else 0)
        inv = cfg.get("investigation") or False
        self.investigation = inv if isinstance(inv, dict) else ({} if inv else None)
        self.highlight = cfg["highlight"]
        self.rehighlight = cfg.get("rehighlight")   # fallback model for sources 03 leaves unmarked
        self.source_names = cfg.get("source_names")  # show each cited source's document in the form
        # the results CSVs the cases were sampled from (06b looks up their raw retrieved text)
        self.results_csvs = [REPO_ROOT / sc["input_csv"]] + ([REPO_ROOT / self.pubmed["input_csv"]]
                                                             if self.pubmed and self.pubmed.get("input_csv") else [])
        if sc.get("pubmed_input_csv"):          # hand-picked PubMed cases (fixed_groups)
            self.results_csvs.append(REPO_ROOT / sc["pubmed_input_csv"])
        self.remote_prefix = cfg["upload"]["remote_prefix"]
        self.form = cfg["form"]
        if self.form["type"] not in FORM_SCRIPTS:
            raise SystemExit(f"form.type must be one of {sorted(FORM_SCRIPTS)}")

    def stage_dir(self, stage: str) -> Path:
        return self.workdir / STAGE_DIRS.get(stage, "4_final")

    @property
    def final(self) -> Path:
        return self.workdir / "4_final"


# ── Reading stage folders ─────────────────────────────────────────────────────

def load_groups(folder: Path) -> dict[str, list[dict]]:
    return {p.parent.name: json.loads(p.read_text(encoding="utf-8"))
            for p in sorted(folder.glob("group_*/group_*.json"))}


def ids_by_group(groups: dict[str, list[dict]]) -> dict[str, set]:
    return {g: {str(c["question_id"]) for c in cases} for g, cases in groups.items()}


def strip_bold(q: str) -> str:
    return q.replace("<strong>", "").replace("</strong>", "")


def expected_pdfs(groups: dict[str, list[dict]]) -> set[str]:
    return {f"{g}/case_{c['case_index']:02d}_source_{s['document_id']}"
            for g, cases in groups.items() for c in cases for s in c["used_sources"]}


# ── Status ────────────────────────────────────────────────────────────────────

def check(arm: Arm) -> dict[str, tuple[bool, str, list[str]]]:
    """Per stage: (done, one-line summary, problems)."""
    out: dict[str, tuple[bool, str, list[str]]] = {}
    g = {st: load_groups(arm.stage_dir(st)) if arm.stage_dir(st).exists() else {} for st in FOLDER_STAGES}

    # sample
    s, probs = g["sample"], []
    if not s:
        out["sample"] = (False, "not run", [])
    else:
        sizes = {name: len(cases) for name, cases in s.items()}
        n_inc = sum(1 for cases in s.values() for c in cases if not c["llm_is_correct"])
        if len(s) != arm.n_groups:
            probs.append(f"{len(s)} groups, config says {arm.n_groups}")
        wrong = {k: v for k, v in sizes.items() if v != arm.cases_per_group}
        if wrong:
            probs.append(f"expected {arm.cases_per_group} cases per group, got {wrong}")
        if arm.investigation is not None:
            no_q2 = [f"{name}/{c['case_index']}" for name, cases in s.items() for c in cases if "investigation" not in c]
            if no_q2:
                probs.append(f"{len(no_q2)} case(s) missing Q2 (01c not run?): {no_q2[:3]}")
        junk = sum(1 for cases in s.values() for c in cases for src in c["used_sources"]
                   if re.search(r"<details>|```mermaid|\[\[(?:FIG|TABLE)_\d+\]\]", src["text"]))
        if junk:
            probs.append(f"{junk} source(s) still carry figure debris (<details>/mermaid/placeholder)")
        extra = ", Q2 attached" if arm.investigation is not None and not any("Q2" in p for p in probs) else ""
        out["sample"] = (not probs, f"{len(s)} groups x {sorted(set(sizes.values()))} cases, "
                                    f"{n_inc} AI-incorrect{extra}", probs)

    # spelling / highlight / bold: same cases as the stage before, plus their own checks
    prev = "sample"
    for st in ["spelling", "highlight", "bold"]:
        cur, probs = g[st], []
        if not cur:
            out[st] = (False, "not run", [])
            prev = st
            continue
        if ids_by_group(cur) != ids_by_group(g[prev]):
            probs.append(f"cases differ from {STAGE_DIRS[prev]} (incomplete run, or an earlier stage was redone)")
        summary = f"{len(cur)} groups"
        if st == "spelling":
            log = arm.stage_dir("spelling") / "spelling_edits_log.json"
            n = len(json.loads(log.read_text())) if log.exists() else 0
            summary += f", {n} question(s) edited"
        elif st == "highlight":
            srcs = [src["text"] for cases in cur.values() for c in cases for src in c["used_sources"]]
            marked = sum(1 for t in srcs if "<mark>" in t)
            bad = sum(1 for t in srcs for m in re.findall(r"<mark>(.*?)</mark>", t, re.S)
                      if re.search(r"<t[drh]\b|<table|!\[", m))
            summary += f", {marked}/{len(srcs)} sources highlighted"
            if arm.rehighlight:
                log_path = arm.stage_dir("highlight") / "rehighlight_log.json"
                tried = ({(e["question_id"], e["document_id"]) for e in json.loads(log_path.read_text())}
                         if log_path.exists() else set())
                untried = sum(1 for cases in cur.values() for c in cases for src in c["used_sources"]
                              if "<mark>" not in src["text"] and (c["question_id"], src["document_id"]) not in tried)
                if untried:
                    probs.append(f"{untried} unmarked source(s) not yet retried with the fallback model (03b)")
                elif marked < len(srcs):
                    summary += f" ({len(srcs) - marked} still unmarked after the fallback model)"
            if bad:
                probs.append(f"{bad} highlight(s) wrap an image or table")
        elif st == "bold":
            unbolded = sum(1 for cases in cur.values() for c in cases if "<strong>" not in c["question"])
            summary += f", {sum(len(v) for v in cur.values()) - unbolded} questions bolded"
            if unbolded:
                probs.append(f"{unbolded} question(s) not bolded")
        # the question text must not change after spelling (only tags may be added)
        if st in ("highlight", "bold") and g["spelling"]:
            ref = {str(c["question_id"]): c["question"] for cases in g["spelling"].values() for c in cases}
            changed = [str(c["question_id"]) for cases in cur.values() for c in cases
                       if strip_bold(c["question"]) != ref.get(str(c["question_id"]), strip_bold(c["question"]))]
            if changed:
                probs.append(f"{len(changed)} question(s) changed text since spelling: {changed[:3]}")
        out[st] = (not probs, summary, probs)
        prev = st

    # names / render / upload read 4_final
    final = g["bold"]
    names_path = arm.final / "source_names.json"
    if not arm.source_names:
        out["names"] = (True, "not used (no source_names in the arm config)", [])
    elif not final:
        out["names"] = (False, "waiting for bold", [])
    elif not names_path.exists():
        out["names"] = (False, "not run", [])
    else:
        want, named = expected_pdfs(final), set(json.loads(names_path.read_text()))
        out["names"] = (want <= named, f"{len(want & named)}/{len(want)} sources named",
                        [f"{len(want - named)} source(s) without a name"] if want - named else [])
    if not final:
        out["render"] = (False, "waiting for bold", [])
        out["upload"] = (False, "waiting for render", [])
    else:
        want = expected_pdfs(final)
        have = {f"{p.parent.name}/{p.stem}" for p in arm.final.glob("group_*/case_*_source_*.pdf")}
        missing = want - have
        out["render"] = (not missing, f"{len(have & want)}/{len(want)} source PDFs",
                         [f"{len(missing)} PDF(s) missing: {sorted(missing)[:3]}"] if missing else [])
        urls_path = arm.final / "file_urls.json"
        urls = json.loads(urls_path.read_text()) if urls_path.exists() else {}
        no_url = want - set(urls)
        out["upload"] = (bool(urls) and not no_url and not missing,
                         f"{len(want & set(urls))}/{len(want)} PDFs have a URL" if urls else "not run",
                         [f"{len(no_url)} PDF(s) without a URL"] if urls and no_url else [])
    marker = arm.workdir / FORMS_MARKER
    out["form"] = ((True, marker.read_text().strip() + " (links in logs/form.log)", [])
                   if marker.exists() else (False, "not run", []))
    return out


def next_pending(arm: Arm) -> str | None:
    status = check(arm)
    return next((st for st in STAGES if not status[st][0]), None)


def print_status(arm: Arm) -> None:
    status = check(arm)
    rel = arm.workdir.relative_to(REPO_ROOT)
    print(f"Arm: {arm.name} ({arm.specialty}) — {rel}")
    print(f"     {arm.n_groups} groups x {arm.cases_per_group} cases expected "
          f"({arm.incorrect_per_group} AI-incorrect per group)\n")
    for st in STAGES:
        done, summary, probs = status[st]
        folder = STAGE_DIRS.get(st, "4_final" if st in ("names", "render", "upload") else "")
        print(f"  {'✓' if done else '·'} {st:10s} {folder:15s} {summary}")
        for p in probs:
            print(f"      ! {p}")
    print_next(arm)


def print_next(arm: Arm) -> None:
    nxt = next_pending(arm)
    if nxt is None:
        print("\nAll steps done.")
    else:
        print(f"\nNext: {nxt}  ->  python {Path(__file__).relative_to(REPO_ROOT)} {arm.path} next")


# ── Running ───────────────────────────────────────────────────────────────────

def py(script: str, *args) -> list[str]:
    return [sys.executable, str(HERE / script), *[str(a) for a in args]]


def commands(arm: Arm, stage: str, dry: bool) -> list[list[str]]:
    d = ["--dry-run"] if dry else []
    out = arm.stage_dir(stage)
    if stage == "sample":
        cmds = [py("01_sample_questions.py", "--config", arm.sample_config, "--output-dir", out, *d)]
        if arm.pubmed:
            p = arm.pubmed
            cmds.append(py(
                "01b_ranking_add_pubmed_cases.py",
                "--n-groups", arm.n_groups, "--n-correct", p["n_correct"], "--n-incorrect", p["n_incorrect"],
                "--output-dir", arm.workdir / ".pubmed_only",
                *(["--input-csv", REPO_ROOT / p["input_csv"]] if p.get("input_csv") else []),
                *(["--exclude-ids-from", *p["exclude_ids_from"]] if p.get("exclude_ids_from") else []),
                *([] if dry else ["--merge-into", out]), *d,
            ))
        if arm.investigation is not None and not dry:
            inv = arm.investigation
            cmds.append(py(
                "01c_ranking_add_investigation.py", "--manifests-dir", out,
                *(["--medqa-paired", REPO_ROOT / inv["medqa_paired"]] if inv.get("medqa_paired") else []),
                *(["--pubmed-paired", REPO_ROOT / inv["pubmed_paired"]] if inv.get("pubmed_paired") else []),
            ))
        return cmds
    if stage == "spelling":
        return [py("02_fix_spelling.py", "--input-dir", arm.stage_dir("sample"), "--output-dir", out,
                   "--cache-dir", arm.workdir / ".cache", *d)]
    if stage == "highlight":
        cfg_path = arm.workdir / ".configs" / "highlight.yaml"
        cfg_path.parent.mkdir(parents=True, exist_ok=True)
        cfg_path.write_text(yaml.safe_dump({
            "input_dir": str(arm.stage_dir("spelling")), "output_dir": str(out), **arm.highlight,
        }, sort_keys=False), encoding="utf-8")
        cmds = [py("03_doc_highlighting.py", "--config", cfg_path)]
        if arm.rehighlight:
            rh = arm.rehighlight
            cmds.append(py(
                "03b_rehighlight_unmarked.py", "--workdir", arm.workdir,
                "--provider", rh["provider"], "--model", rh["model"],
                *(["--local-base-url", rh["local_base_url"]] if rh.get("local_base_url") else []),
                *(["--max-tokens", rh["max_tokens"]] if rh.get("max_tokens") else []),
            ))
        return cmds
    if stage == "bold":
        return [py("04_question_highlighting.py", "--input-dir", arm.stage_dir("highlight"), "--output-dir", out)]
    if stage == "names":
        sn = arm.source_names
        csvs = [a for c in arm.results_csvs for a in ("--results-csv", c)]
        return [py("06b_source_names.py", "--input-dir", arm.final, *csvs,
                   "--chroma-path", REPO_ROOT / sn["chroma_path"], "--names-file", REPO_ROOT / sn["names_file"])]
    if stage == "render":
        return [py("05_render_docs.py", "--input-dir", arm.final)]
    if stage == "upload":
        return [py("06_upload_files.py", "--input-dir", arm.final, "--remote-prefix", arm.remote_prefix)]
    if stage == "form":
        extra = ["--template-form", arm.form["template_form"]] if arm.form["type"] == "ranking" else []
        if arm.form.get("theme_form"):
            extra += ["--theme-form", arm.form["theme_form"]]
        return [py(FORM_SCRIPTS[arm.form["type"]], "--input-dir", arm.final, "--specialty", arm.specialty, *extra, *d)]
    raise ValueError(stage)


def run_logged(cmd: list[str], log_path: Path) -> int:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "a", encoding="utf-8") as log:
        log.write(f"\n=== {time.strftime('%Y-%m-%d %H:%M:%S')}  {' '.join(cmd)}\n")
        proc = subprocess.Popen(cmd, cwd=REPO_ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, bufsize=1)
        for line in proc.stdout:
            sys.stdout.write(line)
            log.write(line)
        return proc.wait()


def confirm(question: str) -> bool:
    try:
        return input(f"\n{question} [y/N] ").strip().lower() in ("y", "yes")
    except EOFError:            # not a terminal: never assume yes
        return False


def count_items(arm: Arm, folder_stage: str, sources: bool = False) -> int:
    groups = load_groups(arm.stage_dir(folder_stage))
    return sum(len(c["used_sources"]) if sources else 1 for cases in groups.values() for c in cases)


def llm_description(arm: Arm, stage: str) -> str | None:
    """What an LLM step will do, for the confirmation prompt. None if the step has no LLM call."""
    if stage == "sample":
        return f"Clean the sampled sources with {arm.clean_model} (cached replies are free)."
    if stage == "spelling":
        return f"Fix spelling/grammar in {count_items(arm, 'sample')} questions with gpt-5 (cached replies are free)."
    if stage == "highlight":
        h = arm.highlight
        desc = f"Highlight {count_items(arm, 'spelling', sources=True)} sources with {h['provider']}/{h['model']}."
        if arm.rehighlight:
            rh = arm.rehighlight
            desc += f" Then retry any left unmarked with {rh['provider']}/{rh['model']}."
        return desc
    if stage == "bold":
        return f"Bold key phrases in {count_items(arm, 'highlight')} questions with gpt-5.4."
    return None


def deletions(arm: Arm, stage: str) -> list[Path]:
    """What redoing this stage throws away: its output and everything built from it."""
    out: list[Path] = []
    if stage in FOLDER_STAGES:
        out += [arm.stage_dir(st) for st in FOLDER_STAGES[FOLDER_STAGES.index(stage):]]
        if stage == "sample":
            out.append(arm.workdir / ".pubmed_only")
    if stage == "names":
        out.append(arm.final / "source_names.json")
    if stage in ("render", "upload"):
        out.append(arm.final / "file_urls.json")     # upload skips files already listed there
    if stage != "form":
        out.append(arm.workdir / FORMS_MARKER)       # forms built from old files are out of date
    return [p for p in out if p.exists()]


def run_commands(arm: Arm, stage: str, dry: bool) -> None:
    log = arm.workdir / "logs" / f"{stage}.log"
    for cmd in commands(arm, stage, dry):
        code = run_logged(cmd, log)
        if code != 0:
            raise SystemExit(f"\n'{stage}' failed (exit {code}): {Path(cmd[1]).name}. "
                             f"Log: {log.relative_to(REPO_ROOT)}")


def do_stage(arm: Arm, stage: str, redo: bool) -> None:
    print(f"\n{'=' * 70}\n  {arm.name}: {'redo ' if redo else ''}{stage}\n{'=' * 70}")
    status = check(arm)
    i = STAGES.index(stage)
    if stage == "names" and not arm.source_names:
        raise SystemExit("This arm config has no source_names block, so there is nothing to name.")
    if i > 0 and not status[STAGES[i - 1]][0]:
        raise SystemExit(f"'{STAGES[i - 1]}' isn't done yet -- run it first (see `status`).")

    resuming = False
    if not redo and stage in STAGE_DIRS and arm.stage_dir(stage).exists():
        if stage not in RESUMABLE:
            raise SystemExit(f"{arm.stage_dir(stage).relative_to(REPO_ROOT)} exists but is incomplete, and "
                             f"'{stage}' can't resume. Use: redo {stage}")
        resuming = True

    if stage in PREVIEWED:
        print("  Preview (dry run, nothing written or created):\n")
        run_commands(arm, stage, dry=True)

    gone = deletions(arm, stage) if redo else []
    lines = []
    if gone:
        lines.append("This deletes:\n" + "\n".join(f"    {p.relative_to(REPO_ROOT)}" for p in gone))
    if stage == "form":
        n = arm.n_groups
        lines.append(f"Create {n} live Jotform{'s' if n != 1 else ''} ({arm.form['type']} arm)?")
        if redo and status["form"][0]:
            lines.append("The forms made earlier stay live in Jotform; delete them there by hand.")
    elif (desc := llm_description(arm, stage)):
        lines.append(desc + (" Resumes where the last run stopped." if resuming else ""))
    if redo and not lines:
        lines.append(f"Redo {stage}?")
    if lines and not confirm("\n".join(lines) + "\nContinue?"):
        print("Stopped. Nothing changed.")
        return

    for p in gone:
        print(f"  removing {p.relative_to(REPO_ROOT)}")
        shutil.rmtree(p) if p.is_dir() else p.unlink()
    if stage == "render" and (arm.final / "file_urls.json").exists():
        # New PDFs make the uploaded ones stale; re-uploading overwrites the same R2 keys.
        (arm.final / "file_urls.json").unlink()
        print("  removed 4_final/file_urls.json -- upload will redo every file")

    run_commands(arm, stage, dry=False)

    if stage == "form":
        (arm.workdir / FORMS_MARKER).write_text(f"created {time.strftime('%Y-%m-%d %H:%M')}\n")
        print("\n  ✓ form: created (links in logs/form.log)")
    else:
        done, summary, probs = check(arm)[stage]
        print(f"\n  {'✓' if done else '!'} {stage}: {summary}")
        for p in probs:
            print(f"      ! {p}")
        if not done:
            raise SystemExit(f"'{stage}' finished but its checks didn't pass -- see above.")
    print_next(arm)


def main() -> None:
    ap = argparse.ArgumentParser(description="Run a reader-study arm through the pipeline, one step at a time.")
    # The arm config can be given bare (00_pipeline.py <arm.yaml> next) or with
    # --config like the step scripts, before or after the command.
    ap.add_argument("--config", help="arm config (can also be given bare, before the command)")
    cfg_flag = argparse.ArgumentParser(add_help=False)
    cfg_flag.add_argument("--config", default=argparse.SUPPRESS, help="arm config")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("status", parents=[cfg_flag], help="Show what's done, what's next, and any problems")
    sub.add_parser("next", parents=[cfg_flag], help="Run the next step, then stop")
    r = sub.add_parser("redo", parents=[cfg_flag], help="Redo a step (deletes it and every later step)")
    r.add_argument("step", choices=STAGES)
    argv = sys.argv[1:]
    if argv and not argv[0].startswith("-") and argv[0] not in ("status", "next", "redo"):
        argv = ["--config", argv[0], *argv[1:]]     # bare config -> --config
    args = ap.parse_args(argv)
    if not args.config:
        ap.error("an arm config is required (bare or --config)")
    config = args.config

    arm = Arm(config)
    if args.cmd == "status":
        print_status(arm)
    elif args.cmd == "next":
        stage = next_pending(arm)
        if stage is None:
            print("All steps done. To change something, use: redo <step>")
            return
        do_stage(arm, stage, redo=False)
    else:
        do_stage(arm, args.step, redo=True)


if __name__ == "__main__":
    main()
