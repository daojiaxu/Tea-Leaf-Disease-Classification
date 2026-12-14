#!/usr/bin/env python
"""Stage 2.5 - first-round preparation: fixed split, translation noise, LRE cache, pre-training checks.

Outputs:
  outputs/tealeafbd_split/round1_cache.pkl
  reports/stage2_5/precheck.json
"""
import argparse
import hashlib
import io
import json
import os
import pickle
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path


import numpy as np
from PIL import Image, ImageOps

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from data.paths import dataset_root

from data.clean import fingerprint, phash_neighbors  # noqa: E402
from stage2_5.box_noise_simulation import add_noise  # noqa: E402
from stage2_5.lre_reliability import reliability  # noqa: E402

BASE = dataset_root()
ORIG = os.path.join(BASE, "Original images")
ANN = os.path.join(BASE, "Annotated data")
CLASSES = ["Algal leaf spot", "Brown Blight", "Gray Blight", "Healthy", "Helopelties", "Red Rust", "Red Spider"]
SEEDS = [11, 23, 37]
TEST_SEED = 20261118
RHO = 0.3
NOISE_TYPE = "translation"
PRECHECK_SAMPLE = 300


def imread_unicode(path):
    import cv2
    data = np.fromfile(path, dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def load_boxes(img_path):
    stem = Path(img_path).stem
    cls = Path(img_path).parent.name
    lab = os.path.join(ANN, cls, "labels", stem + ".txt")
    boxes = []
    if os.path.exists(lab):
        for ln in open(lab, encoding="utf-8"):
            p = ln.split()
            if len(p) >= 5:
                boxes.append([float(x) for x in p[1:5]])
    return boxes


def scan_images():
    images = []
    for ci, cls in enumerate(CLASSES):
        cdir = os.path.join(ORIG, cls)
        for fn in sorted(os.listdir(cdir)):
            if fn.lower().endswith((".jpg", ".jpeg", ".png")):
                images.append(dict(path=os.path.join(cdir, fn), cls=cls, cid=ci, fn=fn))
    return images


def build_split(images):
    by_sha = defaultdict(list)
    phashes = {}
    for idx, it in enumerate(images):
        b = Path(it["path"]).read_bytes()
        sha = hashlib.sha256(b).hexdigest()
        it["sha"] = sha
        by_sha[sha].append(idx)
        with Image.open(io.BytesIO(b)) as im:
            ph = fingerprint(ImageOps.exif_transpose(im).convert("L"))
        it["phash"] = ph
        phashes[idx] = ph

    parent = list(range(len(images)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for bucket in by_sha.values():
        for i in bucket[1:]:
            union(bucket[0], i)
    by_phash = defaultdict(list)
    for idx, ph in phashes.items():
        by_phash[int(ph, 16)].append(idx)
    for a, b, _ in phash_neighbors(by_phash, 4):
        union(by_phash[a][0], by_phash[b][0])

    groups = defaultdict(list)
    for i in range(len(images)):
        groups[find(i)].append(i)

    totals = Counter(it["cid"] for it in images)

    def stratified_pick(pool, target, rng):
        by_cls = defaultdict(list)
        for g in pool:
            by_cls[images[groups[g][0]]["cid"]].append(g)
        chosen = set()
        counts = Counter()
        for cid in sorted(by_cls):
            gs = by_cls[cid]
            rng.shuffle(gs)
            gs.sort(key=lambda g: -len(groups[g]))
            for g in gs:
                if counts[cid] + len(groups[g]) <= round(target[cid] * 1.05):
                    chosen.add(g)
                    counts[cid] += len(groups[g])
        return chosen

    target_test = {c: round(n * 0.15) for c, n in totals.items()}
    target_val = {c: round(n * 0.15) for c, n in totals.items()}
    test = stratified_pick(list(groups.keys()), target_test, random.Random(TEST_SEED))
    dev = [g for g in groups if g not in test]

    splits = {}
    for seed in SEEDS:
        val = stratified_pick(list(dev), target_val, random.Random(seed))
        train = [g for g in dev if g not in val]
        splits[seed] = {"train": train, "val": val, "test": test}
    return images, groups, splits


def entries_for(images, groups, grp_keys, noisy, rng):
    entries = []
    for g in grp_keys:
        for i in groups[g]:
            it = images[i]
            orig_boxes = load_boxes(it["path"])
            bgr = imread_unicode(it["path"])
            if noisy:
                boxes = add_noise(orig_boxes, NOISE_TYPE, RHO, rng)
                q, _ = reliability(bgr, boxes, seed=0)
                entries.append(dict(path=it["path"], cid=it["cid"],
                                    boxes=boxes, q=[float(x) for x in q],
                                    orig_boxes=orig_boxes))
            else:
                q, _ = reliability(bgr, orig_boxes, seed=0)
                entries.append(dict(path=it["path"], cid=it["cid"],
                                    boxes=orig_boxes, q=[float(x) for x in q]))
    return entries


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=Path("outputs/tealeafbd_split"))
    ap.add_argument("--skip-split", action="store_true")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    print("scanning images ...")
    images = scan_images()
    print("images", len(images))

    split_pkl = args.out_dir / "split.pkl"
    if args.skip_split and split_pkl.exists():
        images, groups, splits = pickle.loads(split_pkl.read_bytes())
        print("loaded split", split_pkl)
    else:
        images, groups, splits = build_split(images)
        split_pkl.write_bytes(pickle.dumps((images, groups, splits)))
        print("saved split", split_pkl)

    cache = {"classes": CLASSES, "splits": {}}
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        cache["splits"][seed] = {
            "train": entries_for(images, groups, splits[seed]["train"], True, rng),
            "val": entries_for(images, groups, splits[seed]["val"], False, np.random.default_rng(seed)),
            "test": entries_for(images, groups, splits[seed]["test"], False, np.random.default_rng(seed)),
        }
        s = cache["splits"][seed]
        print(f"seed {seed}: train={len(s['train'])} val={len(s['val'])} test={len(s['test'])}")

    (args.out_dir / "round1_cache.pkl").write_bytes(pickle.dumps(cache))
    print("saved round1_cache.pkl")

    # ---- pre-training checks ----
    # AUROC: how well q separates original boxes (0) from perturbed boxes (1); uses images and boxes only
    rng = np.random.default_rng(TEST_SEED)
    all_train = cache["splits"][SEEDS[0]]["train"]
    sample = all_train if len(all_train) <= PRECHECK_SAMPLE else [all_train[i] for i in rng.choice(len(all_train), PRECHECK_SAMPLE, replace=False)]
    q_clean, q_noisy = [], []
    for e in sample:
        if not e.get("orig_boxes"):
            continue
        bgr = imread_unicode(e["path"])
        qo, _ = reliability(bgr, e["orig_boxes"], seed=0)
        qn, _ = reliability(bgr, e["boxes"], seed=0)
        q_clean.extend(float(x) for x in qo)
        q_noisy.extend(float(x) for x in qn)
    q_clean = np.array(q_clean); q_noisy = np.array(q_noisy)
    y = np.concatenate([np.zeros(len(q_clean)), np.ones(len(q_noisy))])
    q = np.concatenate([q_clean, q_noisy])
    # higher q means more likely an original box, so 1-q predicts "perturbed"
    from sklearn.metrics import roc_auc_score
    auroc = float(roc_auc_score(y, 1 - q)) if len(set(y)) > 1 else float("nan")
    # random-weight distribution matching: mean and SD of the reliability weights q
    rel_weights = np.concatenate([np.array(e["q"]) for e in all_train if e["q"]])
    precheck = dict(
        n_clean=int(len(q_clean)), n_noisy=int(len(q_noisy)),
        q_clean_mean=float(q_clean.mean()), q_clean_std=float(q_clean.std()),
        q_noisy_mean=float(q_noisy.mean()), q_noisy_std=float(q_noisy.std()),
        auroc_1minusq_detects_perturbed=auroc,
        reliability_weight_mean=float(rel_weights.mean()),
        reliability_weight_std=float(rel_weights.std()),
        random_weight_target=f"matched by a Beta or truncated normal: mean={rel_weights.mean():.3f}, std={rel_weights.std():.3f}",
        note="q is a proxy reliability, not true box accuracy; the AUROC uses the noise log as offline ground truth, never fed to the model or to LRE",
    )
    out = Path("reports/stage2_5/precheck.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(precheck, indent=2, ensure_ascii=False))
    print("PRECHECK", json.dumps(precheck, ensure_ascii=False))


if __name__ == "__main__":
    main()
