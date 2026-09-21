"""
Supplementary table: reader-study physician characteristics.

Reports role, board certification, post-residency experience band, and
geographic region for the 45 physicians who completed the study, together with
per-stratum unaided and post-LLM accuracy so readers can see how the strata sit
relative to one another.

Two sources, and they do NOT join:
  responses.csv  -- role / experience / accuracy, keyed on PID.
  affiliations.txt -- collected outside Jotform and NOT keyed to PID, so the
    geography block is a marginal distribution only. 42 of 45 completers
    supplied an affiliation.

Board certification and the AI-tool attestation are dropped by
combine_results.py, so they are re-read from the raw Jotform exports.

Usage:
  python scripts/reader_study/table_participant_characteristics.py \
      --responses    results/dermatology/reader_study/responses.csv \
      --raw_glob     'results/dermatology/reader_study/DermaLLM_Study_*.csv' \
      --affiliations results/dermatology/reader_study/affiliations.txt \
      --out          results/dermatology/reader_study/table_participant_characteristics
"""

import argparse
import collections
import csv
import glob
from pathlib import Path

import numpy as np
import pandas as pd

# Raw Jotform lead columns (see combine_results.LEAD_COLS).
COL_PID = 1
COL_ROLE = 2
COL_BOARD = 5

# Experience bands in ascending order. Residents and the non-dermatology
# specialist leave the post-residency item blank -- that is a skip, not a
# missing value, so it gets its own row rather than being imputed.
BANDS = ["< 1 year", "1-3 years", "4-9 years", "10+ years"]
BAND_NA = "Not applicable (in training or non-dermatology specialty)"

# Participant-written country strings -> canonical name.
CANON = {"Macedonia": "North Macedonia",
         "Republic of North Macedonia": "North Macedonia"}

REGION = {
    "Germany": "Europe", "Austria": "Europe", "Belgium": "Europe",
    "Bulgaria": "Europe", "Croatia": "Europe", "Finland": "Europe",
    "Greece": "Europe", "Hungary": "Europe", "Latvia": "Europe",
    "North Macedonia": "Europe", "Poland": "Europe", "Sweden": "Europe",
    "Switzerland": "Europe",
    "Lebanon": "Western Asia", "Turkey": "Western Asia",
    "Argentina": "Latin America", "Brazil": "Latin America",
    "Chile": "Latin America", "Costa Rica": "Latin America",
    "Mexico": "Latin America",
    "Nigeria": "Sub-Saharan Africa",
}
REGION_ORDER = ["Europe", "Latin America", "Western Asia", "Sub-Saharan Africa"]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--responses", default="results/dermatology/reader_study/responses.csv")
    p.add_argument("--raw_glob",
                   default="results/dermatology/reader_study/DermaLLM_Study_*.csv")
    p.add_argument("--affiliations",
                   default="results/dermatology/reader_study/affiliations.txt")
    p.add_argument("--out",
                   default="results/dermatology/reader_study/table_participant_characteristics")
    return p.parse_args()


def read_board_certification(pattern):
    """PID -> board-certification answer, from the raw Jotform exports.

    The item is conditional on role == Dermatologist, so residents and the
    non-dermatology specialist have it blank; that maps to 'n/a'.
    """
    out = {}
    for path in sorted(glob.glob(pattern)):
        with open(path, encoding="utf-8-sig", newline="") as fh:
            rows = list(csv.reader(fh))
        for row in rows[1:]:
            if not row or not row[COL_PID].strip():
                continue
            out[row[COL_PID].strip()] = row[COL_BOARD].strip() or "n/a"
    return out


def per_physician(responses_csv, board):
    """One row per physician: role, band, board cert, accuracy."""
    d = pd.read_csv(responses_csv)
    p = (d.groupby("pid")
           .agg(role=("role", "first"),
                band=("years_experience", "first"),
                n_questions=("question_id", "count"),
                initial=("initial_correct", "mean"),
                final=("final_correct", "mean"),
                changed=("changed_answer", "mean"))
           .reset_index())
    # 'None' is the literal string combine_results writes for an empty band.
    p["band"] = p["band"].where(p["band"].isin(BANDS), BAND_NA)
    p["board"] = p["pid"].map(board).fillna("n/a")
    return d, p


def pct(k, n):
    return f"{k} ({100 * k / n:.1f}%)"


def acc(sub, col):
    """Mean per-physician accuracy (SD) for a stratum.

    Averaged across physicians, not pooled across responses: every physician
    answered exactly 16 questions, so the two coincide here, but the
    physician-level SD is what a reader wants to see.
    """
    if sub.empty:
        return "--"
    v = sub[col].to_numpy()
    sd = f" ({100 * v.std(ddof=1):.1f})" if len(v) > 1 else ""
    return f"{100 * v.mean():.1f}{sd}"


def build_rows(d, p, countries):
    n = len(p)
    rows = []

    def block(title):
        rows.append({"characteristic": title, "value": "", "n": "",
                     "questions": "", "initial": "", "final": "",
                     "changed": ""})

    def stratum(label, sub, indent=True):
        rows.append({
            "characteristic": ("  " if indent else "") + label,
            "value": pct(len(sub), n),
            "n": len(sub),
            "questions": int(sub["n_questions"].sum()),
            "initial": acc(sub, "initial"),
            "final": acc(sub, "final"),
            "changed": acc(sub, "changed"),
        })

    block("Role")
    for role in ["Dermatologist", "Dermatology resident", "rheumatologist"]:
        label = ("Rheumatologist (non-dermatology specialist)"
                 if role == "rheumatologist" else role)
        stratum(label, p[p["role"] == role])

    block("Board certified in dermatology")
    for ans, label in [("Yes", "Yes"), ("No", "No"),
                       ("n/a", "Item not shown (resident or non-dermatologist)")]:
        stratum(label, p[p["board"] == ans])

    block("Years in practice after completing residency")
    for band in BANDS + [BAND_NA]:
        stratum(band, p[p["band"] == band])

    # Percentages here use the full n, not the number who reported an
    # affiliation, so every block in the table shares one denominator and the
    # region rows sum to 100% with 'Not reported' included.
    block("Region of affiliation")
    n_affil = sum(countries.values())
    for region in REGION_ORDER + ["Not reported"]:
        k = (n - n_affil if region == "Not reported" else
             sum(v for c, v in countries.items() if REGION.get(c) == region))
        rows.append({"characteristic": "  " + region, "value": pct(k, n),
                     "n": k, "questions": "", "initial": "",
                     "final": "", "changed": ""})

    block("All physicians")
    stratum("Overall", p, indent=False)
    return pd.DataFrame(rows)


HEADERS = ["Characteristic", "Physicians, n (%)", "Responses, n",
           "Unaided accuracy, % (SD)", "Post-LLM accuracy, % (SD)",
           "Answers revised, % (SD)"]
KEYS = ["characteristic", "value", "questions", "initial", "final", "changed"]


def to_markdown(df, countries, n, n_affil):
    lines = ["| " + " | ".join(HEADERS) + " |",
             "|" + "|".join(["---"] + [":--:"] * 5) + "|"]
    for _, r in df.iterrows():
        cells = [str(r[k]) for k in KEYS]
        if cells[1] == "":  # block heading -> bold, spans nothing
            cells[0] = f"**{cells[0]}**"
        lines.append("| " + " | ".join(cells) + " |")
    lines.append("")
    lines.append(footnote(countries, n, n_affil))
    return "\n".join(lines)


def to_latex(df, countries, n, n_affil):
    esc = lambda s: str(s).replace("%", r"\%").replace("<", r"$<$")
    out = [r"\begin{table}[t]", r"\centering", r"\small",
           r"\caption{Characteristics of the %d physicians who completed the "
           r"reader study.}" % n,
           r"\label{tab:participant-characteristics}",
           r"\begin{tabular}{lccccc}", r"\toprule",
           " & ".join(esc(h) for h in HEADERS) + r" \\", r"\midrule"]
    for _, r in df.iterrows():
        cells = [esc(r[k]) for k in KEYS]
        if r["value"] == "":
            out.append(r"\multicolumn{6}{l}{\textit{%s}} \\" % cells[0])
            continue
        cells[0] = r"\quad " + cells[0].strip()
        out.append(" & ".join(cells) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}",
            r"\begin{flushleft}\footnotesize",
            esc(footnote(countries, n, n_affil)),
            r"\end{flushleft}", r"\end{table}"]
    return "\n".join(out)


def footnote(countries, n, n_affil):
    listed = ", ".join(f"{c} ({v})" for c, v in
                       sorted(countries.items(), key=lambda kv: (-kv[1], kv[0])))
    return (
        f"Each physician answered 16 questions ({16 * n} responses in total, no "
        f"missing answers). Unaided accuracy is the physician's first answer, "
        f"recorded before the LLM answer and its citations were shown; post-LLM "
        f"accuracy is the final answer after seeing them; answers revised is the "
        f"proportion of questions on which the final answer differed from the "
        f"first. Accuracies are means across physicians within the stratum, with "
        f"the between-physician SD in parentheses (omitted for single-physician "
        f"strata). The post-residency experience item was shown only to "
        f"physicians reporting a completed dermatology residency. A general-"
        f"practice experience item was also fielded, but no completer reported "
        f"general practice, so no GP stratum is reported. Affiliations were "
        f"collected outside the survey platform and are not keyed to "
        f"participant ID, so the region block is a marginal distribution that "
        f"cannot be cross-tabulated with accuracy; {n_affil} of {n} completers "
        f"supplied an affiliation, spanning {len(countries)} countries: "
        f"{listed}."
    )


def main():
    a = parse_args()

    board = read_board_certification(a.raw_glob)
    d, p = per_physician(a.responses, board)

    counts = collections.Counter()
    for line in Path(a.affiliations).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        # A few participants gave two affiliations joined by ' AND '; the
        # participant is counted once, under the first.
        country = line.split(" AND ")[0].rsplit(",", 1)[-1].strip()
        counts[CANON.get(country, country)] += 1

    unknown = set(counts) - set(REGION)
    if unknown:
        raise SystemExit(f"No region mapping for: {sorted(unknown)}")

    table = build_rows(d, p, counts)
    n, n_affil = len(p), sum(counts.values())

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out.with_suffix(".csv"), index=False)
    out.with_suffix(".md").write_text(to_markdown(table, counts, n, n_affil),
                                     encoding="utf-8")
    out.with_suffix(".tex").write_text(to_latex(table, counts, n, n_affil),
                                       encoding="utf-8")

    print(to_markdown(table, counts, n, n_affil))
    print(f"\nwrote {out.with_suffix('.csv')}, {out.with_suffix('.md')}, "
          f"{out.with_suffix('.tex')}")


if __name__ == "__main__":
    main()
