#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Stage 6-B - A1: final-epoch train/validation cross-entropy for the 30 checkpoints (forward pass only).

Note: train_pmm.py did not log per-epoch losses (same as the stage3 pipeline). This script runs one
forward pass with the saved checkpoints to obtain the final-epoch cross-entropy on the training and
validation splits, so that the log carries a training-loss and a validation-loss column.

These are post-hoc end-of-training losses, not a training-time loss curve."""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

import stage3.train_batch2 as T  # noqa: E402
from stage6_b.pmm_head import make_head_pmm  # noqa: E402
from stage6_b.train_pmm import load_caches, pickle_load_split, ALL_SEEDS  # noqa: E402

REPORT = PROJECT / "reports/stage6_b"
CK = PROJECT / "outputs/stage6_b/checkpoints"
RES = PROJECT / "outputs/stage6_b/results"


@torch.no_grad()
def split_loss(head, entries, device="cpu"):
    head.eval()
    lossf = nn.CrossEntropyLoss(reduction="sum")
    tot, n = 0.0, 0
    for g, R, q, y in torch.utils.data.DataLoader(entries, batch_size=256, collate_fn=T.collate):
        logits, _, _, _ = head.forward_full(g, [r.to(device) for r in R], [q_ for q_ in q])
        tot += float(lossf(logits, y))
        n += len(y)
    return tot / n


def main():
    images, groups, splits = pickle_load_split()
    rows = []
    for rho in (0.3, 0.6):
        for seed in ALL_SEEDS:
            ck = CK / f"pmm-res-zero_last_translation_rho{rho}_s{seed}.pt"
            js = RES / f"pmm-res-zero_last_translation_rho{rho}_s{seed}.json"
            if not ck.exists() or not js.exists():
                raise FileNotFoundError(ck)
            cache, q_cache, src = load_caches(seed, rho)
            tr = T.build_entries(splits[seed]["train"], groups, images, cache, "translation", rho, seed, q_cache)
            va = T.build_entries(splits[seed]["val"], groups, images, cache, "clean", 0.0, seed, q_cache)
            head = make_head_pmm(seed, variant="res", init="zero_last")
            head.load_state_dict(torch.load(ck, map_location="cpu"))
            ltr = split_loss(head, tr)
            lva = split_loss(head, va)
            d = json.loads(js.read_text(encoding="utf-8"))
            rows.append(dict(
                condition=f"translation_{rho}", rho=rho, seed=seed,
                train_loss_final_epoch=round(ltr, 6), val_loss_final_epoch=round(lva, 6),
                val_macro_f1=round(d["val"]["macro_f1"], 6),
                test_macro_f1=round(d["test"]["macro_f1"], 6),
                cache=src,
            ))
            print(f"  rho={rho} s{seed}: train_loss={ltr:.4f} val_loss={lva:.4f} "
                  f"val_f1={d['val']['macro_f1']:.4f}", flush=True)
    with open(REPORT / "stage6_b_a1_losses.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    print(f"wrote {len(rows)} rows -> stage6_b_a1_losses.csv")


if __name__ == "__main__":
    main()
