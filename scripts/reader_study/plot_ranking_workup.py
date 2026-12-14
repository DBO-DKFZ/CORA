"""Clinician-facing figures on the ranking arm's Q2 test choice ("Which test would you order?").

Key-free: the Q2 answer key is ignored. Q2 was only asked after CORA's answer, so nothing
here claims CORA changed the test.

Input:  results/reader_study_pooled/ranking_workup_decisions.csv  (260 decisions, 26 readers; urology p112 added 2026-11-29, ophthalmology p156 2026-12-03)
        tested_for      Q1 letters the chosen test was written for (MedQA: investigations_by_option;
                        case reports: mapped by hand)
        hedge_category  hand coding 2026-11-16 of the 53 tests that don't map to the reader's top-1:
                        clear hedge / partial (covers own dx + add-on) / shared test (also fits own dx)
        safety_net      clear hedges whose target is a more serious / can't-miss alternative
                        (re-coded 2026-11-26; 17 of 23 clear hedges)
        workup_class    (panel 6d now uses the Sonnet 4.6 coding instead, see LLM_CSV below)
                        2026-11-26: was a safety net possible, and what did the reader order?
                        no_alternative / safety_net / covers_both / own_only / other.
                        "Possible" = one of the offered tests checks a diagnosis more severe than the
                        reader's final top-1 (severity tiers + case-report test mapping in
                        scripts/reader_study/ranking_workup_coding/; my coding, unreviewed).
Output: plots/extended_data/ed_fig7/ed_fig7d_ranking_wrong_advice_sankey.*  (Extended Data Fig 7d since 2026-12-09),
        plots/extended_data/ed_fig7/not_in_paper/ranking_test_purpose.*  (old ED Fig 7d, dropped 2026-12-09),
        plots/extended_data/ed_ranking_safety_net_examples/ed_ranking_safety_net_examples.*
        (named wu_1_test_purpose / wu_2_safety_net_examples in plots/ranking_workup/ until 2026-11-29)

Run from the repo root:  python scripts/reader_study/plot_ranking_workup.py
"""
import glob
import json
import os
import textwrap

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

CSV = "results/reader_study_pooled/ranking_workup_decisions.csv"
LLM_CSV = "results/reader_study_pooled/ranking_workup_llm/decisions_llm_coding.csv"
OUT = "plots/extended_data"   # one subfolder per figure
os.makedirs(OUT, exist_ok=True)

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Inter", "Helvetica Neue", "Arial", "DejaVu Sans"],
    "font.size": 13,
    "axes.edgecolor": "#c3c2b7", "axes.labelcolor": "#52514e",
    "axes.spines.right": False, "axes.spines.top": False,
    "xtick.color": "#52514e", "ytick.color": "#0b0b0b", "text.color": "#0b0b0b",
    "figure.facecolor": "white", "axes.facecolor": "white",
    "figure.dpi": 150, "savefig.dpi": 300, "savefig.bbox": "tight",
    "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
})
C_OWN, C_SAFE, C_BOTH, C_OTHER = "#A9C4DC", "#D55E00", "#F2B58F", "#DCDCD9"   # muted blue / vermillion / light vermillion / grey
C_GOOD = "#009E73"   # Okabe-Ito bluish green: a good outcome
INK, INK_MID, INK_LITE = "#1A1A1A", "#52514e", "#9A9A9A"
SP_LABEL = {"urology": "Urology", "gastroenterology": "Gastroenterology", "ophthalmology": "Ophthalmology"}


def save(fig, name, folder=None):
    """folder = Extended Data figure folder (e.g. ed_fig7); defaults to the name"""
    folder = folder or name
    os.makedirs(f"{OUT}/{folder}", exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(f"{OUT}/{folder}/{name}.{ext}")
    plt.close(fig)
    print("saved", f"{OUT}/{folder}/{name}.png")


d = pd.read_csv(CSV)
d["safety_net"] = d.safety_net.fillna("")
# Panel 6d uses the blind Claude Sonnet 4.6 coding (2026-12-03; test->diagnosis links + within-item
# "clearly more serious" lists), written by ranking_workup_coding/compute_workup_numbers.py
# --more-serious-run 1. The hand coding stays in workup_class_hand (used by the examples table below);
# the hand-coded panel is kept in plots/extended_data/ed_fig7/_superseded_hand_coding/.
llm = pd.read_csv(LLM_CSV)[["pid", "question_id", "workup_class"]]
d = d.rename(columns={"workup_class": "workup_class_hand"}).merge(llm, on=["pid", "question_id"], validate="1:1")
assert len(d) == len(llm), "LLM coding does not cover every decision"
pos = d[d.workup_class != "no_alternative"]
print(f"{len(d)} decisions, {d.pid.nunique()} readers; safety net possible in {len(pos)}:",
      pos.workup_class.value_counts().to_dict())


# ══ 1. When a safety-net test was on the list, what did readers order? ═══════════
CATS = [("safety_net", "Test for the more serious\nalternative (safety net)", C_SAFE, "white"),
        ("covers_both", "Test that covers both own\ndiagnosis and the alternative", C_BOTH, INK),
        ("own_only", "Test for own top\ndiagnosis only", C_OWN, INK),
        ("other", "Other", C_OTHER, INK_MID)]
rows = [("All readers", pos)] + [(SP_LABEL[s_], pos[pos.sp == s_]) for s_ in ["urology", "gastroenterology", "ophthalmology"]]

fig, ax = plt.subplots(figsize=(10.5, 4.0))
ys = [3.3, 2, 1, 0]
for y, (lab, g) in zip(ys, rows):
    n, left = len(g), 0
    h = 0.62 if y == 3.3 else 0.5
    for key, _, col, ink in CATS:
        c = int((g.workup_class == key).sum())
        w = c / n * 100
        ax.barh(y, w - 0.3, left=left + 0.15, height=h, color=col, edgecolor="none")
        if w >= 11:
            ax.text(left + w / 2, y, f"{c}\n{w:.0f}%", ha="center", va="center", color=ink, fontsize=10.5,
                    fontweight="bold", linespacing=1.05)
        elif c:
            ax.text(left + w / 2, y + h / 2 + 0.04, f"{c}", ha="center", va="bottom", color=INK_MID, fontsize=10)
        left += w
    ax.text(101, y, f"n = {n}", va="center", fontsize=10.5, color=INK_MID)
    print(f"  1: {lab}: " + ", ".join(f"{k} {int((g.workup_class == k).sum())}" for k, *_ in CATS) + f" / {n}")
ax.set_yticks(ys, [r[0] for r in rows], fontsize=12)
ax.get_yticklabels()[0].set_fontweight("bold")
ax.axhline(2.62, color="#E4E3DD", lw=1)
ax.set_xlim(0, 100)
ax.set_ylim(-0.5, 4.0)
ax.set_xticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
ax.set_xlabel("Share of test decisions where a test for a more serious alternative was offered")
ax.spines["left"].set_visible(False)
ax.tick_params(axis="y", length=0)
ax.legend(handles=[mpl.patches.Patch(color=c, label=l) for _, l, c, _ in CATS], ncol=4, fontsize=10,
          loc="lower center", bbox_to_anchor=(0.47, 1.02), frameon=False, handlelength=1.2, columnspacing=1.3)
save(fig, "ranking_test_purpose", "ed_fig7/not_in_paper")   # was ED Fig 7d until 2026-12-09


# ══ 1b. Sankey: took CORA's wrong advice, but the test still checks the correct disease (ED Fig 7d; was 7e on 2026-12-09) ══
# CORA wrong -> reader switched top-1 to CORA's wrong answer (init1 != CORA, fin1 == CORA)
# -> the ordered Q2 test checks the correct diagnosis (Sonnet 4.6 coding, detects_true).
# Uses the Q1 key (true diagnosis), not the Q2 key. Test results are unknown: "would detect", not "found".
# Style chosen 2026-12-09 from four drafts (icon array / Sankey / split bar / funnel).
C_MISS = "#D55E00"   # Okabe-Ito vermillion: error the work-up would not catch
llm2 = pd.read_csv(LLM_CSV)[["pid", "question_id", "detects_true"]]
e = d.merge(llm2, on=["pid", "question_id"], validate="1:1")
for c in ["llm_is_correct", "detects_true"]:
    e[c] = e[c].astype(str).str.lower().eq("true")
def band(ax, x0, x1, y0a, y0b, y1a, y1b, color, alpha):
    """S-shaped band from [y0a, y0b] at x0 to [y1a, y1b] at x1 (y in decision units)."""
    t = np.linspace(0, 1, 100)
    sm = 3 * t ** 2 - 2 * t ** 3
    ax.fill_between(x0 + (x1 - x0) * t, y0a + (y1a - y0a) * sm, y0b + (y1b - y0b) * sm,
                    color=color, alpha=alpha, lw=0)


def sankey(grp, word, det_label, name):
    """CORA-{word} decisions -> switched to CORA's answer -> ordered test detects the correct diagnosis."""
    took = grp[(grp.init1 != grp.llm_answer) & (grp.fin1 == grp.llm_answer)]
    saved = took[took.detects_true]
    N_W, N_T, N_S = len(grp), len(took), len(saved)
    print(f"  {name}: CORA {word} {N_W} ({grp.question_id.nunique()} cases) -> switched to CORA {N_T} "
          f"({took.question_id.nunique()} cases) -> test detects correct {N_S} ({saved.question_id.nunique()} cases)")
    FS = 17
    fig, ax = plt.subplots(figsize=(16, 4.2))
    W, GAP = 0.035, 10 * N_W / 78   # node width (axis units), vertical gap between nodes (decisions; 7d scale)
    x0, x1, x2 = 0, 1, 2
    top = N_W + GAP
    n_not = N_W - N_T
    c0 = (top - N_W - GAP / 2, top - GAP / 2)
    c1 = {"took": (top - N_T, top), "not": (0, n_not)}
    c2 = {"det": (top - N_S, top), "miss": (top - N_T - GAP / 2, top - N_T - GAP / 2 + (N_T - N_S))}
    band(ax, x0 + W, x1, c0[1] - N_T, c0[1], *c1["took"], "#A8A7A0", 0.6)
    band(ax, x0 + W, x1, c0[0], c0[0] + n_not, *c1["not"], "#ECECE8", 1)
    band(ax, x1 + W, x2, c1["took"][1] - N_S, c1["took"][1], *c2["det"], C_GOOD, 0.45)
    band(ax, x1 + W, x2, c1["took"][0], c1["took"][0] + (N_T - N_S), *c2["miss"], C_MISS, 0.4)
    for x, (lo, hi), col in [(x0, c0, "#C9C8C2"), (x1, c1["took"], "#8E8D86"), (x1, c1["not"], "#C9C8C2"),
                             (x2, c2["det"], C_GOOD), (x2, c2["miss"], C_MISS)]:
        ax.add_patch(mpl.patches.Rectangle((x, lo), W, hi - lo, color=col, lw=0))
    ax.text(x0 - 0.03, sum(c0) / 2, f"CORA's top answer\nwas {word}: {N_W}", ha="right", va="center", fontsize=FS)
    ax.text(x1 + W / 2, c1["took"][1] + 2 * N_W / 78, f"Switched to CORA's {word} answer: {N_T}", ha="center",
            va="bottom", fontsize=FS)
    ax.text(x1 + W + 0.03, sum(c1["not"]) / 2, f"Did not switch to it: {n_not}", ha="left", va="center",
            fontsize=FS, color=INK_MID)
    ax.text(x2 + W + 0.03, sum(c2["det"]) / 2, f"{N_S}  {det_label}", va="center", fontsize=FS, color=C_GOOD,
            fontweight="bold")
    ax.text(x2 + W + 0.03, sum(c2["miss"]) / 2, f"{N_T - N_S}  test would not detect it",
            va="center", fontsize=FS, color=C_MISS, fontweight="bold")
    ax.set_xlim(-0.42, 2.75)
    ax.set_ylim(-1 * N_W / 78, top + 9 * N_W / 78)
    ax.axis("off")
    save(fig, name, "ed_fig7")


sankey(e[~e.llm_is_correct], "wrong", "test would still detect\n      the correct diagnosis",
       "ed_fig7d_ranking_wrong_advice_sankey")
# ED Fig 7e (2026-12-09): the same flow when CORA's top answer was correct.
sankey(e[e.llm_is_correct], "correct", "test would detect the correct diagnosis",
       "ed_fig7e_ranking_correct_advice_sankey")


# ══ 2. Safety-net examples (table) ═══════════════════════════════════════════════
items = {}
for f in glob.glob("reader_studies/*/ranking/4_final/group_*/group_*.json"):
    for it in json.load(open(f)):
        items[f"{f.split('/')[1]}:{it['question_id']}"] = it
EX = [  # (case, reader, short test name, what it rules out, why it matters)
    ("gastroenterology:167967", "p75", "Serial troponin", "Myocardial infarction", "Rule out MI first"),
    ("urology:197484", "p115", "Serum protein electrophoresis\n+ free light chains", "Multiple myeloma", "Can't-miss malignancy"),
    ("urology:32262", "p115", "Excisional biopsy of\nthe penile lesion", "Squamous cell carcinoma", "Can't-miss malignancy"),
    ("urology:4080", "p114", "Testicular ultrasound\n+ AFP / β-hCG", "Seminoma", "Can't-miss malignancy"),
    ("urology:200514", "p116", "Cystoscopy + directed\nbladder biopsy", "Urothelial carcinoma in situ", "Can't-miss malignancy"),
    ("ophthalmology:PMC13644287", "p150", "Corneal scraping for\nbacterial and fungal culture", "Bacterial keratitis",
     "Exclude infection\nbefore steroids"),
]
SHORT_DX = {  # long case-report option texts, shortened for the table
    "Sterile immune-mediated corneal infiltration secondary to chemical injury": "Sterile immune corneal\ninfiltrate after chemical injury",
    "Acanthamoeba keratitis related to soft contact lens wear": "Acanthamoeba keratitis",
}
tab = []
for q, pid, test, target, why in EX:
    x = d[(d.question_id == q) & d.pid.str.endswith(":" + pid)].iloc[0]
    assert x.workup_class_hand == "safety_net", (q, pid)   # table still on the hand coding
    cora = "same as reader" if x.fin1 == x.llm_answer else SHORT_DX.get(x.llm_answer_text, x.llm_answer_text)
    top = SHORT_DX.get(items[q]["answer_options"][x.fin1], textwrap.fill(items[q]["answer_options"][x.fin1], 24))
    tab.append([SP_LABEL[x.sp], top, test,
                textwrap.fill(f"{target} (ranked {int(x.hedge_target_rank)})", 24), why, textwrap.fill(cora, 20)])
cols = ["Specialty", "Reader's top diagnosis", "Test ordered", "Rules out\n(reader's rank for it)", "Why",
        "CORA's pick"]
fig, ax = plt.subplots(figsize=(15.5, 0.8 + 0.78 * len(tab)))
ax.axis("off")
tb = ax.table(cellText=tab, colLabels=cols, loc="center", cellLoc="left", colLoc="left",
              colWidths=[0.12, 0.19, 0.2, 0.19, 0.155, 0.145])
tb.auto_set_font_size(False)
tb.set_fontsize(10.5)
tb.scale(1, 3.2)
for (i, j), cell in tb.get_celld().items():
    cell.set_edgecolor("#E4E3DD")
    cell.set_linewidth(0.8)
    if i == 0:
        cell.set_text_props(fontweight="bold", color=INK)
        cell.set_facecolor("#F4F3EE")
    elif j == 3:
        cell.set_text_props(fontweight="bold", color=C_SAFE)
    elif j in (4, 5):
        cell.set_text_props(color=INK_MID)
save(fig, "ed_ranking_safety_net_examples")
