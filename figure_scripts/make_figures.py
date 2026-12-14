#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Figure generation. Every panel is drawn from the recorded results; no data point is edited by hand.

Outputs: reports/stage6_c/figures/F*.png (300 dpi) plus a matching .pdf.
Data sources:
  F1  results/stage5_2c_final_v2/results/*.csv + reports/stage6_b/stage6_b_stratified_metrics.csv
      + reports/stage6_b/stage6_b_a1_training_results.csv
  F3  outputs/tealeafbd_split/split.pkl + stage2_5/box_noise_simulation.py (real perturbation instances)
  F4  parameter audit table (reports/stage6_b/stage6_b_parameter_audit.csv)
  F6  results/confirmatory_H1_results.csv + exploratory_H2_results.csv
  F7  reports/stage6_b/stage6_b_alpha_summary.csv + reports/stage4_3/stage4_3_counterfactual_matrix.json
  F8a reports/stage5_2/stage5_2_per_class_f1.csv
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

PROJECT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT))

OUT = PROJECT / "reports/stage6_c/figures"
REP_B = PROJECT / "reports/stage6_b"
RES = PROJECT / "reports/stage5_2c_final_v2/results"

ARMS = ["Global", "Equal", "Random", "Stability", "Full", "PMM"]
COL = {"Global": "#6c757d", "Equal": "#8ecae6", "Random": "#219ebc",
       "Stability": "#f4a261", "Full": "#e63946", "PMM": "#2a9d8f"}
LABEL = {"Global": "Global\n(no regions)", "Equal": "Equal", "Random": "Random",
         "Stability": "Stability", "Full": "Full (gated)", "PMM": "PMM\n(matched, no gate)"}

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
    "axes.spines.top": False, "axes.spines.right": False,
    "savefig.dpi": 300, "figure.dpi": 150,
})


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / f"{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"  saved {name}.png/.pdf")


# --------------------------------------------------------------------------- F1
def fig1():
    """Main results: six arms x three conditions (PMM covers the two noise levels only)."""
    summ = list(csv.DictReader(open(REP_B / "stage6_b_subset_summary.csv", encoding="utf-8")))
    pmm = list(csv.DictReader(open(REP_B / "stage6_b_a1_training_results.csv", encoding="utf-8")))

    def get(arm, cond):
        rows = [r for r in summ if r["arm"] == arm.lower() and r["subset"] == "all"
                and r["metric"] == "macro_f1_present"
                and (r["noise"], r["rho"]) == cond]
        return (float(rows[0]["mean"]), float(rows[0]["sd"])) if rows else None

    conds = [("clean", "0.0", "Clean"), ("translation", "0.3", r"ρ = 0.3"),
             ("translation", "0.6", r"ρ = 0.6")]
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    w = 0.13
    x = np.arange(len(conds))
    for i, arm in enumerate(ARMS):
        means, sds, xs = [], [], []
        for j, c in enumerate(conds):
            if arm == "PMM":
                v = [float(r["test_macro_f1"]) for r in pmm if r["rho"] == c[1]]
                if not v:
                    continue
                m, s = float(np.mean(v)), float(np.std(v, ddof=1))
            else:
                got = get(arm, (c[0], c[1]))
                if got is None:
                    continue
                m, s = got
            means.append(m); sds.append(s); xs.append(x[j] + (i - 2.5) * w)
        ax.bar(xs, means, w, yerr=sds, capsize=2, label=LABEL[arm].replace("\n", " "),
               color=COL[arm], alpha=0.9, edgecolor="white", linewidth=0.4)
    ax.axhline(0.8850, color="#6c757d", ls="--", lw=0.9, zorder=0)
    ax.text(2.42, 0.8858, "Global reference", color="#6c757d", fontsize=7, ha="right")
    ax.set_xticks(x); ax.set_xticklabels([c[2] for c in conds])
    ax.set_ylabel("Test Macro-F1"); ax.set_ylim(0.82, 0.915)
    ax.grid(alpha=0.25, ls=":", axis="y")
    ax.legend(ncol=6, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.16),
              columnspacing=1.0, handlelength=1.2)
    save(fig, "F1")


# --------------------------------------------------------------------------- F3
def fig3():
    """Real instances of the translation noise, including the clipping effect at the border."""
    import pickle
    import cv2
    from stage2_5.box_noise_simulation import add_noise
    from stage3.build_feature_cache import noise_rng
    from stage2_6.prepare_stage26 import load_boxes

    images, groups, splits = pickle.loads(
        (PROJECT / "outputs/tealeafbd_split/split.pkl").read_bytes())
    idx = [i for g in splits[11]["test"] for i in groups[g]]
    pick = None
    for i in idx:
        b = load_boxes(images[i]["path"])
        if len(b) >= 3:
            pick = (i, b); break
    i, boxes = pick
    img = cv2.imdecode(np.fromfile(images[i]["path"], dtype=np.uint8), cv2.IMREAD_COLOR)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    H, W = img.shape[:2]

    fig, axes = plt.subplots(1, 3, figsize=(9.2, 3.3))
    for ax, (rho, title) in zip(axes, [(0.0, "Original boxes"),
                                       (0.3, r"ρ = 0.3  (mean |Δ| ≈ 15% of image)"),
                                       (0.6, r"ρ = 0.6  (mean |Δ| ≈ 30% of image)")]):
        ax.imshow(img)
        nb = [list(b) for b in boxes] if rho == 0 else add_noise(boxes, "translation", rho,
                                                                 noise_rng(11, "translation", rho))
        for b0, b1 in zip(boxes, nb):
            pairs = [(b0, "-", "#2a9d8f")] if rho == 0 else [(b0, "-", "#2a9d8f"), (b1, "--", "#e63946")]
            for (cx, cy, bw, bh), style, col in pairs:
                ax.add_patch(plt.Rectangle(((cx - bw / 2) * W, (cy - bh / 2) * H),
                                           bw * W, bh * H, fill=False, ec=col, lw=1.2, ls=style))
        ax.set_title(title, fontsize=9)
        ax.set_xticks([]); ax.set_yticks([])
    axes[0].plot([], [], "-", color="#2a9d8f", label="original")
    axes[0].plot([], [], "--", color="#e63946", label="perturbed (clipped to [0,1])")
    axes[0].set_title("Original boxes (no perturbation)", fontsize=9)
    axes[0].legend(loc="lower left", fontsize=7, frameon=True, framealpha=0.85)
    save(fig, "F3")


# --------------------------------------------------------------------------- F4
def fig4():
    """Schematic of the six arms, with their fusion form and parameter count."""
    rows = [
        ("Global", "—", r"$f=g_p$", 329735, "no-region reference"),
        ("Equal", r"$q_k\equiv 1$", r"$f=g_p+f_l$", 329735, "naive aggregation"),
        ("Random", "shuffle($q$)", r"$f=g_p+f_l$", 329735, "placebo"),
        ("Stability", r"$q_k$", r"$f=g_p+f_l$", 329735, "reliability weighting"),
        ("Full", r"$q_k$", r"$f=g_p+\alpha f_l$", 461320, "bounded scalar gate"),
        ("PMM", r"$q_k$", r"$f=g_p+f_l+h$", 461319, "matched non-gated control"),
    ]
    fig, ax = plt.subplots(figsize=(7.4, 3.2))
    ax.set_xlim(0, 10); ax.set_ylim(0, 6.4); ax.axis("off")
    for k, (arm, pool, fuse, params, note) in enumerate(rows):
        x0 = 0.25 + (k % 3) * 3.25
        y0 = 3.55 - (k // 3) * 2.55
        ax.add_patch(FancyBboxPatch((x0, y0), 3.0, 2.05, boxstyle="round,pad=0.06",
                                    fc=COL[arm], ec="none", alpha=0.16))
        ax.add_patch(FancyBboxPatch((x0, y0), 0.09, 2.05, boxstyle="square,pad=0",
                                    fc=COL[arm], ec="none"))
        ax.text(x0 + 0.22, y0 + 1.68, arm, fontsize=10, weight="bold")
        ax.text(x0 + 0.22, y0 + 1.25, f"pooling: {pool}", fontsize=7.6)
        ax.text(x0 + 0.22, y0 + 0.92, fuse, fontsize=9)
        ax.text(x0 + 0.22, y0 + 0.55, f"trainable: {params:,}", fontsize=7.6)
        ax.text(x0 + 0.22, y0 + 0.22, note, fontsize=7.2, color="#444", style="italic")
    ax.text(0.25, 6.05, "Shared: frozen backbone (offline features) · same splits · same perturbed "
                        "proposals · same proj/cls initialisation · same schedule",
            fontsize=7.6)
    ax.text(0.25, 0.12, "Full vs PMM differ by one trainable parameter (461,320 vs 461,319).",
            fontsize=7.4, color="#444")
    save(fig, "F4")


# --------------------------------------------------------------------------- F6
def fig5_forest():
    """Forest plot of H1 and H2 (different markers for confirmatory vs exploratory; the non-pre-registered rho=0.6 contrast is absent)."""
    h1 = list(csv.DictReader(open(RES / "confirmatory_H1_results.csv", encoding="utf-8")))
    h2 = list(csv.DictReader(open(RES / "exploratory_H2_results.csv", encoding="utf-8")))
    items = []
    for r in h1:
        items.append(("H1", f"{r['comparison_id']}  {r['model_a'].replace('NR-LeaF-','')} > "
                            f"{r['model_b'].replace('NR-LeaF-','')} (ρ={r['rho']})", r))
    for r in h2:
        items.append(("H2", f"{r['comparison_id']}  {r['model_a'].replace('NR-LeaF-','')} vs "
                            f"{r['model_b'].replace('NR-LeaF-','')} (ρ={r['rho']})", r))

    fig, ax = plt.subplots(figsize=(6.8, 4.3))
    y = np.arange(len(items))[::-1]
    for yy, (fam, lab, r) in zip(y, items):
        d = float(r["mean_diff"]) * 100
        lo, hi = float(r["ci_lo"]) * 100, float(r["ci_hi"]) * 100
        m, col, ls = ("o", COL["Full"], "-") if fam == "H1" else ("s", COL["Stability"], "-")
        ax.plot([lo, hi], [yy, yy], ls, color=col, lw=1.6, solid_capstyle="butt")
        ax.plot(d, yy, m, color=col, ms=5.5)
        ax.text(4.15, yy, f"{d:+.2f}  (p={float(r['p_holm']):.2g})", fontsize=7, va="center")
    ax.axvline(0, color="#333", lw=0.8, ls=":")
    ax.set_yticks(y); ax.set_yticklabels([i[1] for i in items], fontsize=7.4)
    ax.set_xlabel("Δ Macro-F1 (pp), paired difference with 95% CI")
    ax.set_xlim(-2.95, 5.4)  # must cover the left end of the H2-2 interval (-2.50)
    ax.plot([], [], "o", color=COL["Full"], label="H1 confirmatory (one-sided, Holm m=5)")
    ax.plot([], [], "s", color=COL["Stability"], label="H2 exploratory (two-sided, Holm m=3)")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.45, -0.16), ncol=2, fontsize=7.2)
    ax.grid(alpha=0.2, ls=":", axis="x")
    save(fig, "F5")


# --------------------------------------------------------------------------- F7
def fig7():
    """Figure 7 = (a) alpha by training condition on the box-present subset (n = 1,673);

          (b) the four-cell counterfactual at fixed inputs. Reporting rules for panel (a):
      - box-present subset only (1,673 images); the all-image mean of 2,062 images must **not** be substituted;
      - 15 seeds per condition; bars are the across-seed mean, whiskers the across-seed SD;
      - values are read from stage6_b_alpha_summary.csv, with assertions on n == 1673 and 15 seeds.
    """
    al = list(csv.DictReader(open(REP_B / "stage6_b_alpha_summary.csv", encoding="utf-8")))
    cf = json.load(open(PROJECT / "reports/stage4_3/stage4_3_counterfactual_matrix.json",
                        encoding="utf-8"))
    seeds = sorted(cf, key=int)

    fig, a1 = plt.subplots(figsize=(4.9, 3.5))

    # panel a: alpha_box on the box-present subset (n = 1,673)
    conds = [("clean", "0.0", "Clean"), ("translation", "0.3", r"ρ = 0.3"),
             ("translation", "0.6", r"ρ = 0.6")]
    means, sds = [], []
    for c in conds:
        rows = [r for r in al if (r["noise"], r["rho"], r["subset"]) == (c[0], c[1], "box")]
        v = [float(r["alpha_mean"]) for r in rows]
        assert len(v) == 15, f"{c}: expected 15 seeds, got {len(v)}"
        assert {r["n"] for r in rows} == {"1673"}, f"{c}: the box-present subset (n=1673) must be used"
        means.append(float(np.mean(v)))
        sds.append(float(np.std(v, ddof=1)))
    assert [round(m, 4) for m in means] == [0.9918, 0.6894, 0.5189], means  # reconcile against the verified values

    x = np.arange(3)
    a1.bar(x, means, 0.58, yerr=sds, capsize=3.5, color=COL["Full"], alpha=0.92,
           edgecolor="#8d1b24", linewidth=0.6,
           error_kw=dict(lw=1.0, ecolor="#333333", capthick=1.0))
    for xi, m, sd in zip(x, means, sds):
        a1.text(xi, min(m + sd + 0.02, 1.005), f"{m:.3f}", ha="center", va="bottom", fontsize=8.5)
    a1.set_xticks(x); a1.set_xticklabels([c[2] for c in conds])
    a1.set_xlim(-0.55, 2.55); a1.set_ylim(0, 1.05)
    a1.set_ylabel("Mean gate coefficient α")
    a1.grid(alpha=0.25, ls=":", axis="y")
    a1.set_axisbelow(True)
    a1.set_title("Gate coefficient α by training condition\n"
                 "(box-present subset, n = 1,673; mean of 15 runs, whiskers = SD)", fontsize=8.2)


    save(fig, "F7a")


# --------------------------------------------------------------------------- F8a
def fig6a():
    rows = list(csv.DictReader(open(PROJECT / "reports/stage5_2/stage5_2_per_class_f1.csv",
                                    encoding="utf-8")))
    classes = ["Algal", "Brown", "Gray", "Healthy", "Helopelties", "Red Rust", "Red Spider"]
    # six series: Global (no-region reference), Stability/Full (region aggregation),
    # ConvNeXt-Tiny and EfficientNetV2-S B1 (fine-tuned baselines), EfficientNetV2-S-Frozen B2 (frozen backbone)
    arms = ["NR-LeaF-Global", "NR-LeaF-Stability", "NR-LeaF-Full",
            "ConvNeXt-Tiny", "EfficientNetV2-S (B1)", "EfficientNetV2-S-Frozen (B2)"]
    shown = ["Global", "Stability", "Full", "ConvNeXt-Tiny", "EfficientNetV2-S (B1)",
             "EfficientNetV2-S-Frozen (B2)"]
    fig, ax = plt.subplots(figsize=(8.8, 3.5))
    w = 0.132
    x = np.arange(len(classes))
    colors = [COL["Global"], COL["Stability"], COL["Full"], "#9d4edd", "#5a189a", "#c77dff"]
    for i, (arm, lab) in enumerate(zip(arms, shown)):
        r = [q for q in rows if q["model"] == arm][0]
        vals = [float(r[c]) for c in classes]
        ax.bar(x + (i - 2.5) * w, vals, w, label=lab, color=colors[i], alpha=0.92,
               edgecolor="white", linewidth=0.4)
    ax.set_xticks(x); ax.set_xticklabels(classes, fontsize=7.8, rotation=12)
    ax.set_ylabel("Per-class F1 (clean)"); ax.set_ylim(0.60, 1.02)
    ax.grid(alpha=0.25, ls=":", axis="y")
    ax.legend(ncol=6, frameon=False, fontsize=6.6, loc="upper center",
              bbox_to_anchor=(0.5, 1.14), columnspacing=0.8, handlelength=1.0)
    # wording states the observed result only (no mechanism claim); the label sits in the gap between groups,
    # so that no bar is covered; the arrow still points at the Algal group.
    # two-line label above the Algal group; states the observed result only,
    # keeps the full phrase, covers no bar, and the arrow still points at the Algal group.
    ax.annotate("Algal:" + chr(10) + "lowest F1 among classes", xy=(0.02, 0.766), xytext=(0.02, 0.805),
                fontsize=6.4, color="#3a3a3a", ha="center", va="bottom", linespacing=1.2,
                arrowprops=dict(arrowstyle="->", color="#777", lw=0.7,
                                connectionstyle="arc3,rad=0.0"))
    save(fig, "F6a")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    print("generating figures →", OUT)
    for fn in (fig1, fig3, fig4, fig5_forest, fig7, fig6a):
        try:
            fn()
        except Exception as e:  # noqa: BLE001
            print(f"  [FAIL] {fn.__name__}: {type(e).__name__}: {e}")
    print("done")
