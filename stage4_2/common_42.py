#!/usr/bin/env python
"""Stage 4.2 - shared constants and helpers (no training)."""
import random
import sys
from collections import defaultdict
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

# ten new seeds, fixed in advance and disjoint from [11,23,37,51,67]
SEEDS42 = [101, 103, 107, 109, 113, 127, 131, 137, 139, 149]
# five conditions
CONDITIONS42 = [("clean", 0.0), ("translation", 0.3), ("translation", 0.6),
                ("scaling", 0.3), ("false_positive", 0.3)]

# separate cache and output folders (nothing is overwritten)
CACHE42_DIR = PROJECT / "outputs/tealeafbd_split/feature_cache_stage42"
Q_CACHE42 = PROJECT / "outputs/tealeafbd_split/q_cache_stage42.pkl"
CKPT42_DIR = PROJECT / "outputs/checkpoints/stage42"
RESULT42_DIR = PROJECT / "outputs/tealeafbd_split"
PRED42_DIR = PROJECT / "outputs/tealeafbd_split/stage42_preds"


def extend_splits_more(images, groups, splits, extra_seeds):
    """Same logic as build_feature_cache.extend_splits, with the seeds parameterised."""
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

    for seed in extra_seeds:
        if seed in splits:
            continue
        val = pick(list(dev), target_val, random.Random(seed))
        train = [g for g in dev if g not in val]
        splits[seed] = {"train": train, "val": val, "test": test}
    return splits
