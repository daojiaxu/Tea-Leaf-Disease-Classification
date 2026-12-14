#!/usr/bin/env python
"""Stage 5.2-A - B2-Matched: a strict control aligned item by item with the Global arm.

Purpose: check whether any gain comes from the reliability weighting and the local features rather
than from the head structure, the backbone strategy or the training budget.

Aligned with the Global arm (stage3/train_batch2.py) on every item:
- backbone: EfficientNetV2-S with the default ImageNet weights, frozen.
- global features: reuse g_cache.npy (13,085 x 1280, float32), produced with Resize(224,224) and
    ImageNet normalisation, i.e. the 1280-d vector after average pooling; no augmentation is used.
  
- head: stage3.train_batch2.Head("global") =
    proj(Linear 1280->256, bias) then cls(Linear 256->7, bias); no activation, dropout or normalisation.
- initialisation: manual_seed(seed) and cuda.manual_seed(seed), then the default Head("global") init,
    which is bit-identical to the prototype used by make_head.
- optimiser: AdamW(head.parameters(), lr=1e-3, weight_decay=1e-4), a single learning rate.
- loss: nn.CrossEntropyLoss() with defaults (no label smoothing).
- batch 64, 20 epochs, shuffling with torch.Generator().manual_seed(seed*1000+3).
- split: split.pkl plus extend_splits(51/67) and extend_splits_more(101-149).

The only difference from the Global arm is a bookkeeping one:
- model selection: the Global arm reports the final-epoch model; this script reports both
  test_final_epoch (aligned with Global) and test_best_val (the best validation Macro-F1 epoch).
  

Usage:
  python stage5_2/train_b2_matched.py --seed 11 --epochs 2    # smoke test
  python stage5_2/train_b2_matched.py --seed 11               # 20 epoch
"""
import argparse
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from stage3.train_batch2 import Head  # noqa: E402
from stage3.build_feature_cache import extend_splits  # noqa: E402
from stage4_2.common_42 import extend_splits_more  # noqa: E402

SPLIT_PKL = PROJECT / "outputs/tealeafbd_split/split.pkl"
G_CACHE = PROJECT / "outputs/tealeafbd_split/feature_cache/g_cache.npy"
OUT_DIR = PROJECT / "outputs/stage5_2"
CKPT_DIR = OUT_DIR / "checkpoints"
RESULT_DIR = OUT_DIR / "results"

EPOCHS = 20
N_CLASS = 7


class GDataset(Dataset):
    """Reuse g_cache.npy, taking the global features and labels in image_idx order."""

    def __init__(self, G, cids, indices):
        self.G = G
        self.cids = cids
        self.indices = indices

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, k):
        i = self.indices[k]
        return torch.from_numpy(self.G[i]), int(self.cids[i])


@torch.no_grad()
def evaluate(head, ds, device, batch=256):
    head.eval()
    yp, yt = [], []
    loader = DataLoader(ds, batch_size=batch, shuffle=False)
    for g, y in loader:
        g = g.to(device)
        logits = head.cls(head.proj(g))
        yp.extend(logits.argmax(1).cpu().tolist())
        yt.extend(y.tolist())
    from sklearn.metrics import accuracy_score, f1_score
    return dict(
        accuracy=float(accuracy_score(yt, yp)),
        macro_f1=float(f1_score(yt, yp, average="macro", zero_division=0)),
        weighted_f1=float(f1_score(yt, yp, average="weighted", zero_division=0)),
        per_class_f1=[float(x) for x in f1_score(yt, yp, labels=list(range(N_CLASS)),
                                                 average=None, zero_division=0)],
    )


def train_one_seed(seed, epochs, device):
    images, groups, splits = pickle.loads(SPLIT_PKL.read_bytes())
    splits = extend_splits(images, groups, splits)              # add seeds 51/67
    splits = extend_splits_more(images, groups, splits, [seed])  # add seeds 101-149

    G = np.load(G_CACHE)
    cids = np.array([it["cid"] for it in images], dtype=np.int64)

    train_idx = [i for gk in splits[seed]["train"] for i in groups[gk]]
    val_idx = [i for gk in splits[seed]["val"] for i in groups[gk]]
    test_idx = [i for gk in splits[seed]["test"] for i in groups[gk]]

    train_ds = GDataset(G, cids, train_idx)
    val_ds = GDataset(G, cids, val_idx)
    test_ds = GDataset(G, cids, test_idx)

    # initialisation identical to the Global arm (the prototype init used by make_head)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    head = Head("global").to(device)

    opt = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=1e-4)
    lossf = nn.CrossEntropyLoss()

    gen = torch.Generator().manual_seed(seed * 1000 + 3)
    loader = DataLoader(train_ds, batch_size=64, shuffle=True, generator=gen)

    best_val_mf = -1.0
    best_state = None
    epoch_val_mf = []
    t0 = time.perf_counter()
    peak = 0
    for ep in range(epochs):
        head.train()
        for g, y in loader:
            g, y = g.to(device), y.to(device)
            opt.zero_grad()
            loss = lossf(head.cls(head.proj(g)), y)
            loss.backward()
            opt.step()
            if device.type == "cuda":
                peak = max(peak, torch.cuda.max_memory_allocated() / 1024 ** 2)
        mv = evaluate(head, val_ds, device)
        epoch_val_mf.append(round(mv["macro_f1"], 6))
        if mv["macro_f1"] > best_val_mf:
            best_val_mf = mv["macro_f1"]
            best_state = {k: v.cpu().clone() for k, v in head.state_dict().items()}

    # final-epoch model (aligned with the Global arm)
    mt_final = evaluate(head, test_ds, device)
    final_state = {k: v.cpu().clone() for k, v in head.state_dict().items()}
    # best-validation-epoch model (alternative rule)
    head.load_state_dict(best_state)
    mt_best = evaluate(head, test_ds, device)

    tag = f"efficientnet_v2_s_matched_s{seed}"
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(final_state, CKPT_DIR / f"{tag}_final_epoch.pt")
    torch.save(best_state, CKPT_DIR / f"{tag}_best_val.pt")
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    n_params = sum(p.numel() for p in head.parameters())
    result = dict(
        model="efficientnet_v2_s_matched", seed=seed, epochs=epochs,
        train_seconds=round(time.perf_counter() - t0, 2),
        peak_memory_mb=round(peak, 2),
        trainable_params=n_params,
        head_structure="proj(1280->256)+cls(256->7), no activation/dropout/bn",
        preprocessing="Resize(224,224)+ImageNet_Norm, no augmentation (reuse g_cache.npy)",
        optimizer="AdamW(lr=1e-3, wd=1e-4) single LR",
        best_val_macro_f1=best_val_mf,
        epoch_val_macro_f1=epoch_val_mf,
        test_final_epoch=dict(accuracy=mt_final["accuracy"], macro_f1=mt_final["macro_f1"],
                              weighted_f1=mt_final["weighted_f1"],
                              per_class_f1=mt_final["per_class_f1"]),
        test_best_val=dict(accuracy=mt_best["accuracy"], macro_f1=mt_best["macro_f1"],
                           weighted_f1=mt_best["weighted_f1"],
                           per_class_f1=mt_best["per_class_f1"]),
    )
    (RESULT_DIR / f"{tag}.json").write_text(json.dumps(result, indent=2, ensure_ascii=False))
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device={device} model=efficientnet_v2_s_matched seed={args.seed} "
          f"epochs={args.epochs}", flush=True)
    r = train_one_seed(args.seed, args.epochs, device)
    print(json.dumps({k: v for k, v in r.items()
                      if k not in ("epoch_val_macro_f1",)}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
