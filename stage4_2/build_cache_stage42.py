#!/usr/bin/env python
"""Stage 4.2 - build a separate cache for the new seeds (the existing cache is not overwritten).

- copy g (13,085 rows, seed-independent) and the clean-box r (the original boxes).
- extract r for the perturbed boxes of the ten new seeds.
- save to feature_cache_stage42/.

Usage: python stage4_2/build_cache_stage42.py
"""
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import torch

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from stage2_5.box_noise_simulation import add_noise  # noqa: E402
from stage2_6.prepare_stage26 import load_boxes  # noqa: E402
from stage3.feature_cache import FeatureCache, make_backbone  # noqa: E402
from stage3.build_feature_cache import noise_rng, extract_r_batch  # noqa: E402
from stage4_2.common_42 import SEEDS42, CONDITIONS42, CACHE42_DIR  # noqa: E402

OLD_CACHE_DIR = PROJECT / "outputs/tealeafbd_split/feature_cache"
SPLIT_PKL = PROJECT / "outputs/tealeafbd_split/split.pkl"


def copy_g_and_clean_r(old_cache, new_cache, images):
    """Copy g and the clean-box r."""
    t0 = time.perf_counter()
    # g
    new_cache.g = dict(old_cache.g)
    # clean-box r
    n = 0
    for img_idx in range(len(images)):
        orig = load_boxes(images[img_idx]["path"])
        if not orig:
            continue
        r_list = old_cache.get_r(img_idx, orig)
        for box, r in zip(orig, r_list):
            if r is not None:
                new_cache.put_r(img_idx, box, r)
                n += 1
    print(f"copied g={len(new_cache.g)} clean_r={n} in {time.perf_counter()-t0:.1f}s", flush=True)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    backbone = make_backbone(device)

    images, groups, splits = pickle.loads(SPLIT_PKL.read_bytes())
    from stage4_2.common_42 import extend_splits_more
    splits = extend_splits_more(images, groups, splits, SEEDS42)

    print("=== loading the existing cache (read-only) ===", flush=True)
    old_cache = FeatureCache(OLD_CACHE_DIR).load()
    print(f"old cache r_count={old_cache.r_count}", flush=True)

    print("=== creating the new cache ===", flush=True)
    new_cache = FeatureCache(CACHE42_DIR)
    copy_g_and_clean_r(old_cache, new_cache, images)
    print(f"new cache starts with r_count={new_cache.r_count}", flush=True)

    print("=== extracting r for the new seeds ===", flush=True)
    for noise, rho in CONDITIONS42:
        if noise == "clean":
            continue
        for seed in SEEDS42:
            t0 = time.perf_counter()
            rng = noise_rng(seed, noise, rho)
            entries = []
            for gk in splits[seed]["train"]:
                for img_idx in groups[gk]:
                    orig = load_boxes(images[img_idx]["path"])
                    if not orig:
                        continue
                    boxes = add_noise(orig, noise, rho, rng)
                    entries.append((img_idx, images[img_idx]["path"], boxes))
            n = extract_r_batch(new_cache, entries, backbone, device)
            print(f"  {noise} rho={rho} seed={seed}: +{n} boxes, "
                  f"r_count={new_cache.r_count}, {time.perf_counter()-t0:.1f}s", flush=True)

    print("=== saving the new cache ===", flush=True)
    manifest = new_cache.save()
    print(f"saved {CACHE42_DIR}: n_images={manifest['n_images']} r_count={manifest['r_count']}", flush=True)


if __name__ == "__main__":
    main()
