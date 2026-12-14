#!/usr/bin/env python
"""Stage 2.6 preparation: five seeds x two conditions (clean, and translation at rho = 0.3).

Reuses split.pkl (images, groups, three-seed split) and round1_cache.pkl (seeds 11/23/37 with
their noisy train, validation and test splits); adds seeds 51/67, a clean training split and LRE checks.

Outputs: outputs/tealeafbd_split/stage26_cache.pkl and reports/stage2_6/lre_diagnostics.json.
"""
import json
import os
import pickle
import random
import sys
from collections import defaultdict
from pathlib import Path


import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from data.paths import dataset_root

from stage2_5.box_noise_simulation import add_noise  # noqa: E402
from stage2_5.lre_reliability import reliability  # noqa: E402

SPLIT_PKL = PROJECT / "outputs/tealeafbd_split/split.pkl"
ROUND1 = PROJECT / "outputs/tealeafbd_split/round1_cache.pkl"
OUT = PROJECT / "outputs/tealeafbd_split/stage26_cache.pkl"
SEEDS = [11, 23, 37, 51, 67]
NEW_SEEDS = [51, 67]
TEST_SEED = 20261118
RHO = 0.3
NOISE_TYPE = "translation"
BASE = dataset_root()
ORIG = os.path.join(BASE, "Original images")
ANN = os.path.join(BASE, "Annotated data")
CLASSES = ["Algal leaf spot", "Brown Blight", "Gray Blight", "Healthy", "Helopelties", "Red Rust", "Red Spider"]


def imread_unicode(path):
    import cv2
    return cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)


def load_boxes(path):
    stem = Path(path).stem
    cls = Path(path).parent.name
    lab = os.path.join(ANN, cls, "labels", stem + ".txt")
    boxes = []
    if os.path.exists(lab):
        for ln in open(lab, encoding="utf-8"):
            p = ln.split()
            if len(p) >= 5:
                boxes.append([float(x) for x in p[1:5]])
    return boxes


def compute_entries(images, groups, grp_keys, noisy, rng, seed):
    entries = []
    for g in grp_keys:
        for i in groups[g]:
            it = images[i]
            orig = load_boxes(it["path"])
            bgr = imread_unicode(it["path"])
            boxes = add_noise(orig, NOISE_TYPE, RHO, rng) if noisy else orig
            q, _ = reliability(bgr, boxes, seed=0)
            entries.append(dict(path=it["path"], cid=it["cid"], boxes=boxes,
                                q=[float(x) for x in q]))
    return entries


def extend_splits(images, groups, splits):
    # derive val/train for seeds 51/67 from the existing groups; the test split stays frozen
    totals = defaultdict(int)
    for it in images:
        totals[it["cid"]] += 1
    target_val = {c: round(n * 0.15) for c, n in totals.items()}
    test = splits[SEEDS[0]]["test"]
    dev = [g for g in groups if g not in set(test)]

    def pick(pool, target, rng):
        by_cls = defaultdict(list)
        for g in pool:
            by_cls[images[groups[g][0]]["cid"]].append(g)
        chosen = set()
        counts = defaultdict(int)
        for cid in sorted(by_cls):
            gs = by_cls[cid]
            rng.shuffle(gs)
            gs.sort(key=lambda g: -len(groups[g]))
            for g in gs:
                if counts[cid] + len(groups[g]) <= round(target[cid] * 1.05):
                    chosen.add(g)
                    counts[cid] += len(groups[g])
        return chosen

    for seed in NEW_SEEDS:
        val = pick(list(dev), target_val, random.Random(seed))
        train = [g for g in dev if g not in val]
        splits[seed] = {"train": train, "val": val, "test": test}
    return splits


def main():
    images, groups, splits = pickle.loads(SPLIT_PKL.read_bytes())
    splits = extend_splits(images, groups, splits)
    round1 = pickle.loads(ROUND1.read_bytes())

    cache = {"classes": CLASSES, "test": round1["splits"][SEEDS[0]]["test"], "splits": {}}
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        if seed in NEW_SEEDS:
            train_clean = compute_entries(images, groups, splits[seed]["train"], False, rng, seed)
            train_noisy = compute_entries(images, groups, splits[seed]["train"], True, rng, seed)
            val = compute_entries(images, groups, splits[seed]["val"], False, rng, seed)
        else:
            train_clean = compute_entries(images, groups, splits[seed]["train"], False, rng, seed)
            train_noisy = round1["splits"][seed]["train"]  # take the split from round 1
            val = round1["splits"][seed]["val"]
        cache["splits"][seed] = dict(train_clean=train_clean, train_noisy=train_noisy, val=val)
        print(f"seed {seed}: train_clean={len(train_clean)} train_noisy={len(train_noisy)} "
              f"val={len(val)} test={len(cache['test'])}")

    OUT.write_bytes(pickle.dumps(cache))
    print("saved", OUT)

    # LRE diagnostics for the new seeds, with an image-level grouped bootstrap
    diag = {}
    for seed in NEW_SEEDS:
        rng = np.random.default_rng(seed)
        sample = cache["splits"][seed]["train_noisy"]
        img_clean, img_noisy = [], []  # one row per image (mean q over its boxes)
        qc_all, qn_all = [], []
        for e in sample:
            if not e["boxes"]:
                continue
            bgr = imread_unicode(e["path"])
            orig = load_boxes(e["path"])
            qc, _ = reliability(bgr, orig, seed=0)
            qn, _ = reliability(bgr, e["boxes"], seed=0)
            qc_all.extend(float(x) for x in qc)
            qn_all.extend(float(x) for x in qn)
            img_clean.append(float(np.mean(qc)))
            img_noisy.append(float(np.mean(qn)))
        from sklearn.metrics import roc_auc_score
        qc = np.array(qc_all); qn = np.array(qn_all)
        y = np.concatenate([np.zeros(len(qc)), np.ones(len(qn))])
        q = np.concatenate([qc, qn])
        auroc = float(roc_auc_score(y, 1 - q))
        # grouped bootstrap of the AUROC (grouped by image)
        n_img = len(img_clean)
        bs = []
        rng_b = np.random.default_rng(0)
        for _ in range(500):
            idx = rng_b.integers(0, n_img, n_img)
            c = np.concatenate([[img_clean[i]] for i in idx])
            n = np.concatenate([[img_noisy[i]] for i in idx])
            yy = np.concatenate([np.zeros(len(c)), np.ones(len(n))])
            qq = np.concatenate([c, n])
            bs.append(roc_auc_score(yy, 1 - qq))
        diag[str(seed)] = dict(
            noise=f"{NOISE_TYPE} rho={RHO}", n_images=n_img,
            n_clean_boxes=int(len(qc)), n_noisy_boxes=int(len(qn)),
            q_clean_mean=float(qc.mean()), q_clean_std=float(qc.std()),
            q_noisy_mean=float(qn.mean()), q_noisy_std=float(qn.std()),
            auroc=auroc, auroc_bootstrap_lo=float(np.percentile(bs, 2.5)),
            auroc_bootstrap_hi=float(np.percentile(bs, 97.5)),
        )
        print("LRE diag", seed, diag[str(seed)])

    outj = Path("reports/stage2_6/lre_diagnostics.json")
    outj.parent.mkdir(parents=True, exist_ok=True)
    outj.write_text(json.dumps(diag, indent=2, ensure_ascii=False))
    print("saved", outj)


if __name__ == "__main__":
    main()
