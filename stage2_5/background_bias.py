#!/usr/bin/env python
"""Stage 2.5 - black-background confound analysis (leaf mask, background removal and replacement).

Produces a leaf mask per image plus pure-black and neutral-background replacements for later bias tests.
No model is trained here; only masks and replacement images are written.
"""
import argparse
from pathlib import Path

import cv2
import numpy as np


def leaf_mask(bgr):
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    # black background: low V is background; morphological denoising afterwards
    m = (hsv[..., 2] > 25).astype(np.uint8) * 255
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k)
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, type=Path)
    ap.add_argument("--out", default=Path("reports/stage2_5/background_bias"))
    ap.add_argument("--limit", type=int, default=200)
    args = ap.parse_args()
    (args.out / "mask").mkdir(parents=True, exist_ok=True)
    (args.out / "neutral").mkdir(parents=True, exist_ok=True)

    images = sorted(p for p in args.data.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"})[:args.limit]
    stats = []
    for p in images:
        bgr = cv2.imread(str(p))
        if bgr is None:
            continue
        m = leaf_mask(bgr)
        frac = m.mean() / 255.0
        stats.append((str(p), round(float(frac), 4)))
        cv2.imwrite(str(args.out / "mask" / (p.stem + ".png")), m)
        # neutral background replacement
        neutral = np.full_like(bgr, 128)
        neutral[m > 0] = bgr[m > 0]
        cv2.imwrite(str(args.out / "neutral" / (p.stem + ".jpg")), neutral)

    (args.out / "leaf_fraction.csv").write_text(
        "image,leaf_fraction\n" + "\n".join(f"{a},{b}" for a, b in stats), encoding="utf-8")
    print("WROTE", args.out, "images", len(stats))


if __name__ == "__main__":
    main()
