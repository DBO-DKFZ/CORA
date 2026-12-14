"""
Fig 1c: disease-category make-up of the reader-study items, all four specialties.

Inner ring = specialty, outer ring = disease category; arc length is proportional to
the number of items. Items are the ones physicians actually answered, matching Fig 1d:
  MCQ arm       unique (specialty, question_id) in
                results/reader_study_pooled/pooled_mcq_all4_responses.csv
                (disease_category is a column there)
  ranking arm   unique question_ids in results/<sp>/reader_study/ranking/*_responses.csv,
                categorised via results/<sp>/question_categories_cleaned.csv (MedQA) or
                results/reader_study_pooled/case_report_categories.csv (PMC case reports)
The two arms share no question_ids (checked at run time).

Readability for print:
  * drawn at final size (FIG_W x FIG_H inches), so font sizes are printed sizes (>= 7 pt)
  * categories under MERGE_BELOW of their specialty are folded into "Other"
  * short sentence-case labels (SHORT)
  * labels horizontal, stacked in a column either side of the ring, with leader lines

disease_category is an LLM label (categorize_questions.py); case reports are hand-labelled.

Writes PNG + PDF + SVG to plots/final/fig1c_reader_study_items_sunburst.

Usage:
  python scripts/reader_study/plot_fig1c_item_sunburst.py
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Wedge

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "plots/final/fig1c_reader_study_items_sunburst"

plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42, "svg.fonttype": "none"})

FIG_W, FIG_H = 5.8, 3.3
FS_CAT, FS_SPEC, FS_CENTER = 7.0, 7.0, 7.5
MERGE_BELOW = 0.035          # fraction of the specialty's items

# ring radii (inches)
R_HOLE, R_SPEC, R_CAT = 0.80, 1.22, 1.44
SPEC_GAP_DEG, EDGE_LW = 1.6, 0.8
LABEL_DX = 0.24              # label column sits this far outside the ring
MIN_SEP = 0.128              # min vertical distance between labels (inches)
INK, LEADER = "#1b2330", "#475569"


def mix(a, b, t):
    a = np.array([int(a[i:i + 2], 16) for i in (1, 3, 5)])
    b = np.array([int(b[i:i + 2], 16) for i in (1, 3, 5)])
    return "#" + "".join(f"{int(round(v)):02x}" for v in a * (1 - t) + b * t)


def pal(base):  # Okabe-Ito hue; dark for text, light for the category ring
    return dict(mid=base, dark=mix(base, "#000000", 0.40), light=mix(base, "#ffffff", 0.62))


# (display name, key in data, palette), drawn counter-clockwise with dermatology centred
# at 12 o'clock. Order puts the specialties with many narrow slices (ophthalmology,
# gastroenterology) at the sides, so the label columns left and right are about even.
SPECIALTIES = [
    ("Dermatology", "dermatology", pal("#CC79A7")),
    ("Ophthalmology", "ophthalmology", pal("#0072B2")),
    ("Urology", "urology", pal("#009E73")),
    ("Gastroenterology", "gastroenterology", pal("#E69F00")),
]

SHORT = {
    "Genetic Rare": "Genetic / rare", "Metabolic Systemic": "Metabolic / systemic",
    "Hair Nail": "Hair / nail",
    "Gi Bleeding Vascular": "GI bleeding", "Gi Infection": "GI infection",
    "Small Bowel Malabsorption": "Small bowel", "Inflammatory Bowel Disease": "IBD",
    "Cornea External": "Cornea / external", "Retina Vitreous": "Retina / vitreous",
    "Oculoplastics Orbit": "Oculoplastics / orbit", "Uveitis Inflammatory": "Uveitis",
    "Lens Cataract": "Lens / cataract", "Refractive Optics": "Refractive",
    "Urologic Oncology": "Uro-oncology", "Male Reproductive": "Male reproductive",
    "Urologic Infection": "Infection", "Voiding Dysfunction Pelvic Floor": "Voiding / pelvic floor",
    "Trauma Reconstructive": "Trauma / reconstructive", "Bph Luts": "BPH / LUTS",
    "Sexually Transmitted Infection": "STI", "Renal Upper Tract": "Renal / upper tract",
    "Congenital Developmental": "Congenital",
}


def short(c):
    return SHORT.get(c, c[:1].upper() + c[1:].lower())


# ---------------- data ----------------
def load():
    mcq = pd.read_csv(ROOT / "results/reader_study_pooled/pooled_mcq_all4_responses.csv",
                      dtype={"question_id": str}).drop_duplicates(["specialty", "question_id"])
    case_cats = pd.read_csv(ROOT / "results/reader_study_pooled/case_report_categories.csv", dtype=str)
    out = {}
    for name, key, _ in SPECIALTIES:
        m = mcq[mcq.specialty == name][["question_id", "disease_category"]]
        assert m.disease_category.notna().all()
        parts = [m]
        p = ROOT / f"results/{key}/reader_study/ranking/{key}_ranking_responses.csv"
        if p.exists():
            r = pd.read_csv(p, dtype={"question_id": str}).drop_duplicates("question_id")
            assert not set(r.question_id) & set(m.question_id), f"{name}: arms overlap"
            c = pd.read_csv(ROOT / f"results/{key}/question_categories_cleaned.csv",
                            dtype={"question_id": str})
            c = c[c.disease_subcategory.notna()][["question_id", "disease_category"]]
            c = pd.concat([c, case_cats[case_cats.specialty == key][["question_id", "disease_category"]]])
            r = r[["question_id"]].merge(c.drop_duplicates("question_id"), on="question_id", how="left")
            assert r.disease_category.notna().all(), f"{name}: uncategorised ranking items"
            parts.append(r)
        d = pd.concat(parts)
        vc = d.disease_category.value_counts()
        small = vc[(vc / len(d) < MERGE_BELOW) & (vc.index != "Other")]
        merged = vc.drop(small.index)
        if len(small):
            merged["Other"] = merged.get("Other", 0) + small.sum()
        cats = sorted(((c, int(n)) for c, n in merged.items()), key=lambda x: (x[0] == "Other", -x[1]))
        out[name] = cats
        print(f"{name:<17} n={len(d):>3}  merged into Other: "
              f"{', '.join(f'{c} ({n})' for c, n in small.items()) or '-'}")
    return out


# ---------------- drawing ----------------
def pol(r, deg):
    t = np.radians(deg)
    return np.cos(t) * r, np.sin(t) * r


def luminance(h):
    c = np.array([int(h[i:i + 2], 16) / 255 for i in (1, 3, 5)])
    c = np.where(c <= 0.03928, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    return float(c @ [0.2126, 0.7152, 0.0722])


def spread(ys, lo, hi, sep):
    """Push sorted label y-positions apart to >= sep, keeping them inside [lo, hi]."""
    ys = np.array(ys, float)
    order = np.argsort(-ys)                    # top to bottom
    y = ys[order].copy()
    for _ in range(200):
        for i in range(1, len(y)):             # downward pass
            y[i] = min(y[i], y[i - 1] - sep)
        y[-1] = max(y[-1], lo)
        for i in range(len(y) - 2, -1, -1):   # upward pass
            y[i] = max(y[i], y[i + 1] + sep)
        y[0] = min(y[0], hi)
    out = np.empty_like(y)
    out[order] = y
    return out


def main():
    tree = load()
    spec_n = {s: sum(n for _, n in cats) for s, cats in tree.items()}
    total = sum(spec_n.values())
    deg_per = (360 - SPEC_GAP_DEG * len(tree)) / total

    fig = plt.figure(figsize=(FIG_W, FIG_H))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(-FIG_W / 2, FIG_W / 2); ax.set_ylim(-FIG_H / 2, FIG_H / 2)
    ax.set_aspect("equal"); ax.axis("off")

    ax.text(0, 0, f"Reader-study\nitems\nn = {total}", ha="center", va="center",
            fontsize=FS_CENTER, color=INK, linespacing=1.25)

    labels = []      # (side, true angle, text, colour)
    a = 90 - spec_n["Dermatology"] * deg_per / 2
    for name, _, p in SPECIALTIES:
        s0 = a
        for c, n in tree[name]:
            a1 = a + n * deg_per
            ax.add_patch(Wedge((0, 0), R_CAT, a, a1, width=R_CAT - R_SPEC, fc=p["light"],
                               ec="white", lw=EDGE_LW))
            labels.append(((a + a1) / 2, short(c), p["dark"]))
            a = a1
        ax.add_patch(Wedge((0, 0), R_SPEC, s0, a, width=R_SPEC - R_HOLE, fc=p["mid"],
                           ec="white", lw=EDGE_LW))
        mid = (s0 + a) / 2
        d = mid % 360
        rot = d - 90 if 0 <= d <= 180 else d + 90
        x, y = pol((R_HOLE + R_SPEC) / 2, mid)
        shown = {"Ophthalmology": "Ophthal-\nmology"}.get(name, name)   # narrow arc
        ax.text(x, y, f"{shown}\nn = {spec_n[name]}", ha="center", va="center", rotation=rot,
                rotation_mode="anchor", fontsize=FS_SPEC, fontweight="bold", linespacing=1.15,
                color="white" if luminance(p["mid"]) < 0.35 else INK)
        a += SPEC_GAP_DEG

    # outer labels: two columns, left and right of the ring
    lim = FIG_H / 2 - 0.08
    for side in (1, -1):
        sel = [l for l in labels if np.sign(np.cos(np.radians(l[0]))) == side]
        ys = spread([np.sin(np.radians(t)) * (R_CAT + 0.10) for t, _, _ in sel], -lim, lim, MIN_SEP)
        xl = side * (R_CAT + LABEL_DX)
        for (t, txt, col), yl in zip(sel, ys):
            x0, y0 = pol(R_CAT + 0.015, t)
            x1, y1 = pol(R_CAT + 0.09, t)
            ax.plot([x0, x1, xl - side * 0.04], [y0, y1, yl], color=LEADER, lw=0.5,
                    solid_capstyle="round")
            ax.text(xl, yl, txt, ha="left" if side > 0 else "right", va="center",
                    fontsize=FS_CAT, color=col)

    for ext in ("png", "pdf", "svg"):
        fig.savefig(OUT.with_suffix(f".{ext}"), dpi=600 if ext == "png" else None)
    plt.close(fig)
    print("wrote", OUT.with_suffix(".{png,pdf,svg}"))


if __name__ == "__main__":
    main()
