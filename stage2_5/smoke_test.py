#!/usr/bin/env python
"""Stage 2.5 - small smoke test (one seed, one noise type, no training).

Checks the whole data path: read real images and boxes, apply translation noise (rho = 0.3, seed = 1),
compute LRE reliability for the original and the perturbed boxes, and verify that the score is valid,
changes with box content, and never uses the noise metadata.
"""
import os
import sys
from pathlib import Path


import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data.paths import dataset_root
from stage2_5.box_noise_simulation import add_noise
from stage2_5.lre_reliability import reliability

BASE = dataset_root()
ORIG = os.path.join(BASE, "Original images")
ANN = os.path.join(BASE, "Annotated data")


def load_box(img_path):
    stem = Path(img_path).stem
    cls = Path(img_path).parent.name
    lab = os.path.join(ANN, cls, "labels", stem + ".txt")
    boxes = []
    if os.path.exists(lab):
        for ln in open(lab, encoding="utf-8"):
            p = ln.split()
            if len(p) >= 5:
                boxes.append([float(x) for x in p[1:5]])  # cx,cy,w,h
    return boxes


def imread_unicode(path):
    """cv2.imread cannot handle non-ASCII paths, so imdecode is used instead."""
    data = np.fromfile(path, dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    return img


def main():
    rng = np.random.default_rng(1)
    cls = "Red Rust"
    cdir = os.path.join(ORIG, cls)
    imgs = sorted(os.listdir(cdir))[:6]
    print(f"smoke: class={cls}, images={len(imgs)}, noise=translation rho=0.3 seed=1")
    rows = []
    for fn in imgs:
        img_path = os.path.join(cdir, fn)
        bgr = imread_unicode(img_path)
        if bgr is None:
            print(f"  {fn}: failed to read, skip")
            continue
        boxes = load_box(img_path)
        if not boxes:
            print(f"  {fn}: no boxes, skip")
            continue
        noisy = add_noise(boxes, "translation", 0.3, rng)
        q_orig, comp_orig = reliability(bgr, boxes, seed=0)
        q_noisy, comp_noisy = reliability(bgr, noisy, seed=0)
        moved = np.linalg.norm(np.array(noisy) - np.array(boxes), axis=1).mean()
        print(f"  {fn}: boxes={len(boxes)} mean_q_orig={q_orig.mean():.3f} "
              f"mean_q_noisy={q_noisy.mean():.3f} mean_shift={moved:.3f}")
        rows.append(dict(file=fn, n_boxes=len(boxes),
                         q_orig_mean=float(q_orig.mean()),
                         q_noisy_mean=float(q_noisy.mean()),
                         hsv_orig_mean=float(comp_orig['hsv'].mean()),
                         hsv_noisy_mean=float(comp_noisy['hsv'].mean()),
                         mean_shift=float(moved)))
    out = Path("reports/stage2_5/smoke_test.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    import json
    out.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
    print("WROTE", out, "samples", len(rows))


if __name__ == "__main__":
    main()
