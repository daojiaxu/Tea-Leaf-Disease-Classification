#!/usr/bin/env python
"""Stage 2.5 - region reliability from consistency under HSV parameter perturbation.

Idea: for one image, re-run the automatic annotation recipe (HSV thresholding, morphology, connected
components) over a small parameter grid, and count how often each region appears.
This gives a detection-stability score. Note that stability is not the true lesion, and a manual
audit set is still needed to check the Spearman correlation and the precision difference.
"""
import argparse, csv
from pathlib import Path

import cv2
import numpy as np


def propose_regions(bgr, h_range, s_range, v_range, ksize, min_area, open_iters=1):
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    lo = np.array([h_range[0], s_range[0], v_range[0]])
    hi = np.array([h_range[1], s_range[1], v_range[1]])
    mask = cv2.inRange(hsv, lo, hi)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=open_iters)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=open_iters)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    regions = []
    h, w = bgr.shape[:2]
    for i in range(1, n):
        x, y, bw, bh, area = stats[i]
        if area >= min_area:
            regions.append((x / w, y / h, (x + bw) / w, (y + bh) / h, area))
    return regions


def iou(a, b):
    x1 = max(a[0], b[0]); y1 = max(a[1], b[1])
    x2 = min(a[2], b[2]); y2 = min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, type=Path)
    ap.add_argument("--out", default=Path("reports/stage2_5/lre_stability.csv"))
    ap.add_argument("--limit", type=int, default=500)
    args = ap.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)

    # parameter grid (adjustable in code)
    h_choices = [(20, 45), (25, 50), (30, 55)]
    k_choices = [3, 5, 7]
    min_areas = [100, 300, 600]

    images = sorted(p for p in args.data.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg"})[:args.limit]
    out_rows = [["image", "region_index", "stability", "mean_area"]]
    for img in images:
        bgr = cv2.imread(str(img))
        if bgr is None:
            continue
        proposals = []
        for hh in h_choices:
            for k in k_choices:
                for ma in min_areas:
                    proposals.append(propose_regions(bgr, hh, (40, 255), (40, 255), k, ma))
        # use the first parameter set as reference and record the best IoU of each region under the others
        ref = proposals[0]
        for i, r in enumerate(ref):
            matches = 0
            for other in proposals[1:]:
                best = max((iou(r, o) for o in other), default=0.0)
                if best >= 0.5:
                    matches += 1
            stability = matches / (len(proposals) - 1)
            area = (r[2] - r[0]) * (r[3] - r[1])
            out_rows.append([str(img), i, round(stability, 4), round(area, 6)])

    with args.out.open("w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows(out_rows)
    print("WROTE", args.out, "rows", len(out_rows) - 1)


if __name__ == "__main__":
    main()
