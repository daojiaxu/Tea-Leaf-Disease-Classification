#!/usr/bin/env python
"""Stage 3 - build the feature cache for translation / scaling / false-positive noise.

- Global feature g: one row per image (13,085 rows), shared by every arm and seed.
- Region feature r: original boxes plus the perturbed boxes of 3 noise types x 3 levels x
  5 seeds, de-duplicated by unique (image, box).
- Crops are batched and forwarded on the GPU.

Usage:/n  python stage3/build_feature_cache.py --noises translation scaling false_positive
"""
import argparse
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import torch

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from stage2_5.box_noise_simulation import add_noise, NOISE_TYPES  # noqa: E402
from stage3.feature_cache import FeatureCache, make_backbone, imread_pil, box_key, NORM, RESIZE, TOT  # noqa: E402
from stage2_6.prepare_stage26 import load_boxes  # noqa: E402

SPLIT_PKL = PROJECT / "outputs/tealeafbd_split/split.pkl"
CACHE_DIR = PROJECT / "outputs/tealeafbd_split/feature_cache"
SEEDS = [11, 23, 37, 51, 67]
RHOS = [0.1, 0.3, 0.6]
NOISE_IDX = {"translation": 0, "scaling": 1, "deletion": 2, "false_positive": 3, "merging": 4}
BATCH = 256


def noise_rng(seed, noise, rho):
    """Deterministic noise RNG: independent and reproducible for every (seed, noise, rho)."""
    return np.random.default_rng(seed * 1000 + NOISE_IDX[noise] * 100 + int(round(rho * 10)))


def extend_splits(images, groups, splits):
    """Reuse the Stage 2.6 logic and extend three seeds to five (51/67 generated deterministically)."""
    import random
    from collections import defaultdict
    totals = defaultdict(int)
    for it in images:
        totals[it["cid"]] += 1
    target_val = {c: round(n * 0.15) for c, n in totals.items()}
    test = splits[11]["test"]
    dev = [g for g in groups if g not in set(test)]

    def pick(pool, target, rng):
        by_cls = defaultdict(list)
        for g in pool:
            by_cls[images[groups[g][0]]["cid"]].append(g)
        chosen = set(); counts = defaultdict(int)
        for cid in sorted(by_cls):
            gs = by_cls[cid]; rng.shuffle(gs)
            gs.sort(key=lambda g: -len(groups[g]))
            for g in gs:
                if counts[cid] + len(groups[g]) <= round(target[cid] * 1.05):
                    chosen.add(g); counts[cid] += len(groups[g])
        return chosen

    for seed in [51, 67]:
        val = pick(list(dev), target_val, random.Random(seed))
        train = [g for g in dev if g not in val]
        splits[seed] = {"train": train, "val": val, "test": test}
    return splits


def extract_g_all(cache, images, backbone, device):
    t0 = time.perf_counter()
    for i in range(0, len(images), 64):
        chunk = images[i:i + 64]
        gb = torch.stack([NORM(TOT(RESIZE(imread_pil(im["path"])))).to(device) for im in chunk])
        with torch.no_grad():
            gf = backbone(gb).cpu().numpy().astype(np.float32)
        for j, im in enumerate(chunk):
            cache.g[i + j] = gf[j]
        if (i // 64) % 20 == 0:
            print(f"  g {i}/{len(images)}", flush=True)
    print(f"g done in {time.perf_counter() - t0:.1f}s", flush=True)


def extract_r_batch(cache, entries, backbone, device):
    """entries = list of (img_idx, path, boxes); crop, forward and cache in batches, de-duplicated."""
    # step 1: collect the crops that are not cached yet
    jobs = []
    for img_idx, path, boxes in entries:
        img = imread_pil(path)
        W, H = img.size
        for box in boxes:
            if cache.has_r(img_idx, box):
                continue
            cx, cy, bw, bh = box
            x1 = (cx - bw / 2) * W; x2 = (cx + bw / 2) * W
            y1 = (cy - bh / 2) * H; y2 = (cy + bh / 2) * H
            c = img.crop((max(0, x1), max(0, y1), min(W, x2), min(H, y2)))
            if c.size[0] < 4 or c.size[1] < 4:
                c = img.crop((0, 0, W, H))
            jobs.append((img_idx, box, NORM(TOT(RESIZE(c)))))
    # step 2: batched forward pass
    for i in range(0, len(jobs), BATCH):
        chunk = jobs[i:i + BATCH]
        rb = torch.stack([j[2] for j in chunk]).to(device)
        with torch.no_grad():
            rf = backbone(rb).cpu().numpy().astype(np.float32)
        for (img_idx, box, _), r in zip(chunk, rf):
            cache.put_r(img_idx, box, r)
    return len(jobs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--noises", nargs="+", default=["translation", "scaling", "false_positive"])
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    backbone = make_backbone(device)
    cache = FeatureCache(CACHE_DIR)

    images, groups, splits = pickle.loads(SPLIT_PKL.read_bytes())
    splits = extend_splits(images, groups, splits)

    # 1) global features
    print("=== extracting global features g ===", flush=True)
    extract_g_all(cache, images, backbone, device)

    # 2) region features for the original boxes (once per image, shared by all seeds)
    print("=== extracting region features for the original boxes ===", flush=True)
    clean_entries = [(i, images[i]["path"], load_boxes(images[i]["path"])) for i in range(len(images))]
    n = extract_r_batch(cache, clean_entries, backbone, device)
    print(f"clean r: {n} boxes added, total r_count={cache.r_count}", flush=True)

    # 3) region features for the perturbed boxes
    for noise in args.noises:
        assert noise in NOISE_TYPES, noise
        for rho in RHOS:
            print(f"=== extracting region features: {noise} rho={rho} ===", flush=True)
            t0 = time.perf_counter()
            entries = []
            for seed in SEEDS:
                rng = noise_rng(seed, noise, rho)
                for gk in splits[seed]["train"]:
                    for img_idx in groups[gk]:
                        orig = load_boxes(images[img_idx]["path"])
                        if not orig:
                            continue
                        boxes = add_noise(orig, noise, rho, rng)
                        entries.append((img_idx, images[img_idx]["path"], boxes))
            # de-duplicate: each (img_idx, boxes) pair is processed once
            n = extract_r_batch(cache, entries, backbone, device)
            print(f"{noise} rho={rho}: +{n} boxes, r_count={cache.r_count}, "
                  f"{time.perf_counter() - t0:.1f}s", flush=True)

    # 4) save
    manifest = cache.save()
    print("=== manifest ===", flush=True)
    print(f"n_images={manifest['n_images']} r_count={manifest['r_count']}", flush=True)
    print("saved", CACHE_DIR, flush=True)


if __name__ == "__main__":
    main()
