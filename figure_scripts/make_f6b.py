#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""F6b: qualitative failure cases (rebuilt for the final submission).

Changes relative to the Stage 4 fig9_failure_cases:
  1. the title no longer uses the internal code name "NR-LeaF" (never defined in the paper); it is descriptive instead;
  2. a legend now explains the red boxes: they are the **automatically generated lesion proposals** read by
        `load_boxes` and fed to the model as region input - neither ground-truth outlines nor attention maps;
  3. everything else is unchanged: same four samples, same GT/Pred labels, same box coordinates, same images.

Sample selection repeats the rule used for the original failure-case figure:
the four highest-confidence test errors of the clean-trained Full arm (new seed s101).
"""
from __future__ import annotations

import pickle
import sys
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

PROJECT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT))

PRED_DIR = PROJECT / "outputs/tealeafbd_split/stage42_preds"
OUT = PROJECT / "reports/stage6_c/figures"
CLASSES = ["Algal leaf spot", "Brown Blight", "Gray Blight", "Healthy",
           "Helopelties", "Red Rust", "Red Spider"]

plt.rcParams.update({"font.size": 9, "savefig.dpi": 300, "figure.dpi": 150})


def imread_unicode(path):
    return cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)


def main():
    from stage2_6.prepare_stage26 import load_boxes

    images, groups, splits = pickle.loads(
        (PROJECT / "outputs/tealeafbd_split/split.pkl").read_bytes())
    test_idx = [i for gk in splits[11]["test"] for i in groups[gk]]

    z = np.load(PRED_DIR / "full_clean_rho0.0_s101.npz")
    logits, labels = z["logits"], z["labels"]
    preds = logits.argmax(1)
    err = np.where(preds != labels)[0]
    conf = logits.max(1)
    top = err[np.argsort(-conf[err])[:4]]

    fig, axes = plt.subplots(1, 4, figsize=(14, 3.9))
    for ax, k in zip(axes, top):
        it = images[test_idx[k]]
        rgb = cv2.cvtColor(imread_unicode(it["path"]), cv2.COLOR_BGR2RGB)
        boxes = load_boxes(it["path"])
        H, W = rgb.shape[:2]
        for (cx, cy, bw, bh) in boxes:
            x1 = (cx - bw / 2) * W
            y1 = (cy - bh / 2) * H
            ax.add_patch(mpatches.Rectangle((x1, y1), bw * W, bh * H,
                                            fill=False, ec="red", lw=1.5))
        ax.imshow(rgb)
        ax.axis("off")
        ax.set_title(f"GT: {CLASSES[labels[k]]}\nPred: {CLASSES[preds[k]]}", fontsize=8)

    # legend for the red boxes, drawn only on the leftmost panel so the leaf stays visible
    proxy = mpatches.Rectangle((0, 0), 1, 1, fill=False, ec="red", lw=1.5,
                               label="automatically generated lesion proposal (model input)")
    axes[0].legend(handles=[proxy], loc="lower left", fontsize=6.8, framealpha=0.85,
                   borderpad=0.3, handlelength=1.2)

    fig.suptitle("Failure cases: misclassified test images (clean-trained gated model)",
                 fontsize=10.5)
    fig.tight_layout()
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "F6b.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"selected error indices: {top.tolist()}")
    for ax_k, k in zip(range(4), top):
        print(f"  case{ax_k+1}: GT={CLASSES[labels[k]]} | Pred={CLASSES[preds[k]]} "
              f"| n_boxes={len(load_boxes(images[test_idx[k]]['path']))}")
    print("saved F6b.png")


if __name__ == "__main__":
    main()
