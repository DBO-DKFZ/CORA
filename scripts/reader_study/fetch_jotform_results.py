"""
Fetch reader-study submissions from the Jotform API and rerun combine_results.py,
so new responses no longer need a manual CSV download.

For each arm, the live forms are found by title, the same titles the 07 scripts
give them ("GastroLLM Study — group_01", "GastroLLM Ranking Study — group_01").
Tutorial and test forms don't match. Each form's submissions are written to
results/<specialty>/reader_study/<arm>/<specialty>_<arm>_group_NN.csv (named
after the arm config, e.g. gastroenterology_ranking_group_01.csv), in the same layout
as Jotform's own CSV download: "Submission Date", then every input field in form
order, each cell holding the answer as Jotform prints it. Checked 2026-10-06
against all four gastro downloads (3 MCQ, 1 ranking): every header and cell matched.

Every run rewrites each file from the full submission list, so a submission
deleted in Jotform also drops out here. combine_results.py is rerun only for arms
whose files changed (or always, with --combine-always).

combine_results.py reads every export CSV in the folder, so a manual download
next to these files would count its participants twice. If one is found, the arm
is not combined; move the manual file into a subfolder (e.g. manual_downloads/).

Usage:
  # every arm in configs/reader_study/arms/
  python scripts/reader_study/fetch_jotform_results.py

  # chosen arms only
  python scripts/reader_study/fetch_jotform_results.py \
      --arm-config configs/reader_study/arms/gastroenterology_mcq.yaml
"""

import argparse
import csv
import io
import re
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "item_generation" / "common" / "review"))
import jotform_api as jf  # noqa: E402

ARMS_DIR = REPO_ROOT / "configs" / "reader_study" / "arms"
COMBINE = REPO_ROOT / "scripts" / "reader_study" / "combine_results.py"

# Title tag per specialty, as in SPECIALTIES in 07_create_jotform_survey.py.
TAGS = {"dermatology": "Derma", "gastroenterology": "Gastro", "urology": "Uro", "ophthalmology": "Ophtho"}
# Title middle per form type, as in the two 07 scripts.
TITLE_KIND = {"mcq": "Study", "ranking": "Ranking Study"}

# Layout-only fields, which Jotform's CSV download leaves out.
NON_INPUT = {"control_text", "control_head", "control_pagebreak", "control_button",
             "control_image", "control_divider", "control_collapse"}

def out_name(cfg: dict, group: str) -> str:
    """gastroenterology_ranking_group_01.csv: the arm config's name plus the group."""
    return f"{cfg['specialty']}_{cfg['arm']}_{group}.csv"


def arm_forms(cfg: dict, all_forms: list[dict]) -> dict[str, str]:
    """{'group_01': form_id, ...} for the arm's live forms."""
    title = f"{TAGS[cfg['specialty']]}LLM {TITLE_KIND[cfg['form']['type']]}"
    pattern = re.compile(rf"^{re.escape(title)} — (group_\d+)$")
    out = {}
    for f in all_forms:
        m = pattern.match(f["title"].strip())
        if m and f["status"] in ("ENABLED", "DISABLED"):
            if m.group(1) in out:
                raise RuntimeError(f"Two live forms titled {f['title']!r}: {out[m.group(1)]}, {f['id']}")
            out[m.group(1)] = str(f["id"])
    return dict(sorted(out.items()))


def cell(answer: dict) -> str:
    v = answer.get("prettyFormat", answer.get("answer"))
    if v is None:
        return ""
    if isinstance(v, list):
        return "\n".join(map(str, v))
    return str(v)


def export_csv(form_id: str) -> tuple[str, int]:
    """The form's active submissions as Jotform's CSV download would give them."""
    questions = sorted(jf.list_questions(form_id).values(), key=lambda q: int(q["order"]))
    fields = [q for q in questions if q["type"] not in NON_INPUT]
    subs = jf.api("GET", f"/form/{form_id}/submissions",
                  params={"limit": 1000, "orderby": "created_at"})
    if len(subs) >= 1000:
        raise RuntimeError(f"Form {form_id} has 1000+ submissions; add paging")
    subs = sorted((s for s in subs if s["status"] == "ACTIVE"), key=lambda s: s["created_at"])

    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(["Submission Date"] + [q["text"] for q in fields])
    for s in subs:
        d = datetime.strptime(s["created_at"], "%Y-%m-%d %H:%M:%S")
        w.writerow([f"{d:%b} {d.day}, {d.year}"]
                   + [cell(s["answers"].get(str(q["qid"]), {})) for q in fields])
    return buf.getvalue(), len(subs)


def is_export(path: Path) -> bool:
    with open(path, encoding="utf-8-sig") as f:
        return next(csv.reader(f), [None])[:1] == ["Submission Date"]


def fetch_arm(arm_config: Path, all_forms: list[dict]) -> bool:
    """Write the arm's CSVs; True if any file changed."""
    cfg = yaml.safe_load(arm_config.read_text())
    results_dir = REPO_ROOT / "results" / cfg["specialty"] / "reader_study" / cfg["arm"]
    forms = arm_forms(cfg, all_forms)
    print(f"\n{cfg['specialty']} / {cfg['arm']}: {len(forms)} live form(s)")
    if not forms:
        return False

    results_dir.mkdir(parents=True, exist_ok=True)
    changed = False
    for group, form_id in forms.items():
        text, n = export_csv(form_id)
        out = results_dir / out_name(cfg, group)
        old = out.read_text(encoding="utf-8") if out.exists() else None
        n_old = max(0, len(list(csv.reader(io.StringIO(old)))) - 1) if old else 0
        if n == 0:
            if old is not None:
                out.unlink()
                changed = True
                print(f"  {group} ({form_id}): no submissions left, removed {out.name}")
            continue
        if text != old:
            out.write_text(text, encoding="utf-8")
            changed = True
        print(f"  {group} ({form_id}): {n} submission(s)"
              + (f", {n - n_old:+d} since last fetch" if n != n_old else "")
              + ("" if text != old else ", unchanged"))
    return changed


def combine(arm_config: Path) -> bool:
    cfg = yaml.safe_load(arm_config.read_text())
    results_dir = REPO_ROOT / "results" / cfg["specialty"] / "reader_study" / cfg["arm"]
    exports = [p for p in sorted(results_dir.glob("*.csv")) if is_export(p)]
    fetched = re.compile(rf"{re.escape(cfg['specialty'])}_{re.escape(cfg['arm'])}_group_\d+\.csv")
    others = [p.name for p in exports if not fetched.fullmatch(p.name)]
    if others:
        print(f"  NOT combining {cfg['arm']}: other export CSVs in {results_dir} would "
              f"double-count participants: {others}")
        return False
    if not exports:
        return True
    print(f"  Combining {cfg['specialty']} / {cfg['arm']}")
    return subprocess.run([sys.executable, str(COMBINE), "--arm-config", str(arm_config)],
                          cwd=REPO_ROOT).returncode == 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm-config", type=Path, action="append",
                    help="Arm config(s) to fetch (repeatable). Default: every file in configs/reader_study/arms/")
    ap.add_argument("--combine-always", action="store_true",
                    help="Rerun combine_results.py even when no file changed")
    args = ap.parse_args()
    arm_configs = args.arm_config or sorted(ARMS_DIR.glob("*.yaml"))

    print(f"=== {datetime.now():%Y-%m-%d %H:%M} ===")
    all_forms = jf.api("GET", "/user/forms", params={"limit": 1000})
    ok = True
    for arm_config in arm_configs:
        if fetch_arm(arm_config, all_forms) or args.combine_always:
            ok &= combine(arm_config)
    print(f"\nAPI calls left today: {jf.limit_left}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
