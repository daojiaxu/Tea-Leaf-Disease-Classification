#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""F2: architecture of the gated model, drawn to match the implementation.

Implementation references:
  stage3/train_batch2.py::Head.forward_full
  stage6_b/pmm_head.py::HeadPMM.forward_full
  stage3/feature_cache.py::make_backbone (one frozen backbone, eval + no_grad)

Three corrections relative to the earlier draft:
  1. one frozen backbone produces both g (whole image) and r_k (per region crop); the draft showed two branches;
  2. g and r_k share the same projection W_p; the draft projected g only;
  3. alpha = sigma(MLP([g_p; f_l])) acts on the **already pooled** f_l, and f = g_p + alpha f_l goes to the classifier;
        the draft wired alpha straight into cls and left the fusion block dangling.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

PROJECT = Path(__file__).resolve().parents[3]
OUT = PROJECT / "reports/stage6_c/figures"

plt.rcParams.update({"font.size": 8.5, "savefig.dpi": 300, "figure.dpi": 150})

INK, MUTED = "#1f2933", "#6b7280"
C_FEAT, C_PROJ, C_FUSE, C_GATE, C_MISC = "#eef4ff", "#e9f6ef", "#fff3e0", "#fdecef", "#f5f6f8"


def box(ax, x, y, w, h, text, fc="#ffffff", ec=INK, fs=7.6, ls="-", lw=1.0, weight="normal"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.015,rounding_size=0.05",
                                fc=fc, ec=ec, lw=lw, ls=ls, zorder=2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
            weight=weight, color=INK, zorder=3, linespacing=1.4)


def arrow(ax, p, q, ls="-", color=INK, rad=0.0, lw=1.0, label=None, lx=0, ly=0, fs=6.8, ha="center"):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=8, lw=lw, color=color,
                                 ls=ls, shrinkA=1, shrinkB=1, zorder=1,
                                 connectionstyle=f"arc3,rad={rad}"))
    if label:
        ax.text((p[0] + q[0]) / 2 + lx, (p[1] + q[1]) / 2 + ly, label, fontsize=fs, color=MUTED,
                ha=ha, va="center", zorder=4, bbox=dict(fc="white", ec="none", pad=0.6))


def draw():
    fig = plt.figure(figsize=(11.4, 4.3))
    ax1 = fig.add_axes([0.008, 0.03, 0.565, 0.90]); ax1.set_xlim(0, 10); ax1.set_ylim(0, 6); ax1.axis("off")
    ax2 = fig.add_axes([0.600, 0.03, 0.395, 0.90]); ax2.set_xlim(0, 10); ax2.set_ylim(0, 6); ax2.axis("off")

    # ================= (a) feature extraction =================
    ax1.text(0.05, 5.78, "(a)  Feature extraction (identical for every arm)",
             fontsize=8.8, weight="bold")

    box(ax1, 0.10, 2.75, 1.25, 0.80, "Image $I$", fc=C_MISC)
    box(ax1, 1.70, 2.45, 2.35, 1.40,
        "Frozen\nEfficientNetV2-S\n($eval$, $no\\_grad$)", fc=C_FEAT, fs=7.2)
    arrow(ax1, (1.37, 3.15), (1.68, 3.15))

    # g / r_k
    box(ax1, 4.35, 4.55, 1.95, 0.80, "$g$  (1280)\nfull image", fc=C_FEAT, fs=7.2)
    box(ax1, 4.35, 1.85, 1.95, 0.80, "$r_k$  (1280)\ncrop of box $k$", fc=C_FEAT, fs=7.2)
    arrow(ax1, (4.06, 3.45), (4.33, 4.85), rad=-0.18)
    arrow(ax1, (4.06, 2.85), (4.33, 2.30), rad=0.18)
    ax1.text(3.62, 4.30, "whole", fontsize=6.6, color=MUTED, ha="center")
    ax1.text(3.62, 2.10, "crops", fontsize=6.6, color=MUTED, ha="center")

    # shared projection
    box(ax1, 6.85, 3.05, 2.05, 1.15, "Shared $W_p$\n$1280\\rightarrow256$", fc=C_PROJ, fs=7.6)
    arrow(ax1, (6.32, 4.75), (6.83, 3.95), rad=0.12)
    arrow(ax1, (6.32, 2.45), (6.83, 3.25), rad=-0.12)
    ax1.text(6.55, 5.02, "$g$", fontsize=6.8, color=MUTED)
    ax1.text(6.55, 1.98, "$r_k$", fontsize=6.8, color=MUTED)

    # outputs of projection (free stubs, no boxes → avoids overlap)
    arrow(ax1, (8.92, 3.72), (9.75, 4.55), rad=0.18)
    ax1.text(9.42, 4.90, "$g_p$ (256)", fontsize=6.8, color=MUTED, ha="center")
    arrow(ax1, (8.55, 3.05), (8.55, 1.62))
    ax1.text(9.18, 2.55, "$r_k^p$ (256)\n$k=1..K$", fontsize=6.6, color=MUTED, ha="left")

    # pooling
    box(ax1, 6.85, 0.55, 2.05, 1.05,
        "$f_l=\\dfrac{\\sum_k q_k r_k^p}{\\sum_k q_k+10^{-6}}$", fc=C_PROJ, fs=6.6)
    ax1.text(9.62, 4.28, "(to b)", fontsize=6.2, color=MUTED, ha="center")

    # q box (dashed) → pooling
    box(ax1, 4.35, 0.45, 1.95, 1.15, "$q_k$: LRE\npixel-based, no labels", fc="white", ls="--", fs=7.0)
    arrow(ax1, (6.32, 1.02), (6.83, 1.02), ls="--", label="weights", ly=0.20, fs=6.4)

    ax1.text(0.10, 0.12, "Global arm bypasses $f_l$ ($f=g_p$).   Equal: $q_k\\equiv1$;  "
                         "Random: $q$ permuted within image;  Stability/Full/PMM: $q_k$ as computed.",
             fontsize=6.4, color=MUTED)

    # ================= (b) fusion variants =================
    ax2.text(0.05, 5.78, "(b)  Fusion variant (one per arm) → classifier", fontsize=8.8, weight="bold")

    box(ax2, 0.05, 4.62, 0.85, 0.48, "$g_p$", fc=C_PROJ, fs=7.2)
    box(ax2, 0.05, 1.02, 0.85, 0.48, "$f_l$", fc=C_PROJ, fs=7.2)

    rows = [
        (4.55, "Stability", "$f=g_p+f_l$", "no gate · 329,735", C_MISC),
        (2.95, "Full", "$\\alpha=\\sigma(\\mathrm{MLP}([g_p;f_l]))$\n$f=g_p+\\alpha f_l$",
         "$0<\\alpha<1$ · 461,320", C_GATE),
        (1.10, "PMM", "$h=\\mathrm{MLP}([g_p;f_l])$\n$f=g_p+f_l+h$", "unbounded · 461,319", C_FUSE),
    ]
    for y, name, formula, note, fc in rows:
        box(ax2, 1.25, y - 0.52, 4.15, 1.10, f"$\\mathbf{{{name}}}$\n{formula}\n{note}", fc=fc, fs=7.0)
        arrow(ax2, (0.92, 4.86), (1.23, y + 0.28), rad=-0.10 if y < 4.5 else 0.0, color=MUTED, lw=0.9)
        arrow(ax2, (0.92, 1.26), (1.23, y - 0.34), rad=0.10 if y > 1.2 else 0.0, color=MUTED, lw=0.9)

    box(ax2, 6.55, 2.45, 3.05, 1.15, "Classification\n$256\\rightarrow7$", fc=C_MISC, fs=7.4)
    for y, _, _, _, _ in rows:
        arrow(ax2, (5.42, y + 0.05), (6.53, 3.02), rad=-0.12 if y > 3.0 else 0.12, lw=0.9)

    ax2.text(6.55, 3.80, "one variant is\ninstantiated per arm", fontsize=6.5, color=MUTED)
    ax2.text(0.05, 0.18, "Solid arrow = tensor flow;  dashed = weights.\n"
                         "Gate input = concatenation of $g_p$ and the already pooled $f_l$.",
             fontsize=6.4, color=MUTED)

    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "F2.png", dpi=300, bbox_inches="tight")
    fig.savefig(OUT / "F2.pdf", bbox_inches="tight")
    plt.close(fig)
    print("saved F2.png / F2.pdf")


if __name__ == "__main__":
    draw()
