#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Stage 6-B - B1: gate coefficient alpha by proposal availability (CPU inference, read-only).

Loads `outputs/checkpoints/{stage3,stage42}/*.pt` read-only; no training, no write-back.
Same test set as the training stage: splits[11]["test"] with clean, unperturbed boxes.

Output: reports/stage6_b/stage6_b_alpha_summary.csv
Columns: noise, rho, seed, subset(all/box/nobox), n, alpha_mean, alpha_sd,
    alpha_p10, alpha_p50, alpha_p90
"""
from __future__ import annotations

import csv
import pickle
import sys
from pathlib import Path

import numpy as np
import torch

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

import stage3.train_batch2 as T  # noqa: E402

REPORT = PROJECT / "reports/stage6_b"
CK3 = PROJECT / "outputs/checkpoints/stage3"
CK42 = PROJECT / "outputs/checkpoints/stage42"
SEEDS = [11, 23, 37, 51, 67, 101, 103, 107, 109, 113, 127, 131, 137, 139, 149]
CONDS = [("clean", "0.0"), ("translation", "0.3"), ("translation", "0.6")]


def build_test_entries():
    images, groups, splits = pickle.loads(
        (PROJECT / "outputs/tealeafbd_split/split.pkl").read_bytes())
    cache = T.FeatureCache(T.CACHE_DIR).load()
    q_cache = T.load_q_cache()
    entries = T.build_entries(splits[11]["test"], groups, images, cache,
                              "clean", 0.0, 11, q_cache)
    has_box = np.array([len(e["boxes"]) > 0 for e in entries], dtype=bool)
    cids = np.array([e["cid"] for e in entries], dtype=np.int64)
    return entries, has_box, cids


@torch.no_grad()
def alphas_for(head, entries, device="cpu"):
    head.eval()
    out = []
    for g, R, q, y in torch.utils.data.DataLoader(entries, batch_size=256, collate_fn=T.collate):
        logits, a, gp, fl = head.forward_full(g.to(device), [r.to(device) for r in R],
                                              [qq.to(device) for qq in q])
        out.append(a.cpu().numpy())  # forward_full already squeezes to (B,)
    return np.concatenate(out)


def main():
    REPORT.mkdir(parents=True, exist_ok=True)
    entries, has_box, cids = build_test_entries()
    print(f"test entries={len(entries)} box={int(has_box.sum())} nobox={int((~has_box).sum())}")
    rows = []
    for noise, rho in CONDS:
        for seed in SEEDS:
            ck = (CK3 if seed in (11, 23, 37, 51, 67) else CK42) / f"full_{noise}_rho{rho}_s{seed}.pt"
            if not ck.exists():
                raise FileNotFoundError(ck)
            head = T.Head("full")
            head.load_state_dict(torch.load(ck, map_location="cpu"))
            a = alphas_for(head, entries)
            assert len(a) == len(entries), (len(a), len(entries))
            for subset, mask in (("all", np.ones_like(has_box)),
                                 ("box", has_box), ("nobox", ~has_box)):
                v = a[mask]
                rows.append(dict(
                    noise=noise, rho=rho, seed=seed, subset=subset, n=int(mask.sum()),
                    alpha_mean=round(float(v.mean()), 6),
                    alpha_sd=round(float(v.std(ddof=1)), 6),
                    alpha_p10=round(float(np.percentile(v, 10)), 6),
                    alpha_p50=round(float(np.percentile(v, 50)), 6),
                    alpha_p90=round(float(np.percentile(v, 90)), 6),
                ))
            print(f"  {noise} rho={rho} s{seed}: all={a.mean():.4f} "
                  f"box={a[has_box].mean():.4f} nobox={a[~has_box].mean():.4f}")
    with open(REPORT / "stage6_b_alpha_summary.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    print(f"wrote {len(rows)} rows")


if __name__ == "__main__":
    main()
