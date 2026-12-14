#!/usr/bin/env python
"""Stage 5.2 - end-to-end training of the whole-image baselines (independent of the head code).

Supports:
- --model convnext_tiny / efficientnet_v2_s
- --freeze_backbone: freeze the backbone and train a linear head only (baseline B2)
- discriminative learning rates for full fine-tuning: backbone 1e-4, head 1e-3
- data: the split.pkl partition, decoded with cv2 (non-ASCII paths), 224x224
- selection: best validation Macro-F1 epoch; the test split is scored once

Usage:
  python stage5_2/train_baseline.py --model convnext_tiny --seed 11 --epochs 20
  python stage5_2/train_baseline.py --model efficientnet_v2_s --freeze_backbone --seed 11 --epochs 20
"""
import argparse
import json
import pickle
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from stage3.build_feature_cache import extend_splits  # noqa: E402
from stage4_2.common_42 import extend_splits_more  # noqa: E402

SPLIT_PKL = PROJECT / "outputs/tealeafbd_split/split.pkl"
OUT_DIR = PROJECT / "outputs/stage5_2"
CKPT_DIR = OUT_DIR / "checkpoints"
RESULT_DIR = OUT_DIR / "results"
LOG_DIR = OUT_DIR / "logs"

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
CLASSES = ["Algal", "Brown", "Gray", "Healthy", "Helopelties", "Red Rust", "Red Spider"]
N_CLASS = 7


def imread_unicode(path):
    return cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)


class SplitDataset(Dataset):
    """Load images from the image_idx list of split.pkl."""

    def __init__(self, images, indices, transform):
        self.images = images
        self.indices = indices
        self.transform = transform

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, k):
        idx = self.indices[k]
        it = self.images[idx]
        bgr = imread_unicode(it["path"])
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(rgb)
        return self.transform(img), it["cid"]


def build_transforms(train=True):
    if train:
        return transforms.Compose([
            transforms.RandomResizedCrop(224),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])
    return transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def build_model(name, freeze_backbone):
    if name == "convnext_tiny":
        m = models.convnext_tiny(weights=models.ConvNeXt_Tiny_Weights.DEFAULT)
        head_in = m.classifier[2].in_features
        m.classifier[2] = nn.Linear(head_in, N_CLASS)
        backbone_params = [p for n, p in m.named_parameters() if "classifier" not in n]
        head_params = [p for n, p in m.named_parameters() if "classifier" in n]
    elif name == "efficientnet_v2_s":
        m = models.efficientnet_v2_s(weights=models.EfficientNet_V2_S_Weights.IMAGENET1K_V1)
        head_in = m.classifier[1].in_features
        m.classifier[1] = nn.Linear(head_in, N_CLASS)
        backbone_params = [p for n, p in m.named_parameters() if "classifier" not in n]
        head_params = [p for n, p in m.named_parameters() if "classifier" in n]
    else:
        raise ValueError(name)

    if freeze_backbone:
        for p in backbone_params:
            p.requires_grad = False
        param_groups = [dict(params=head_params, lr=1e-3)]
    else:
        param_groups = [
            dict(params=backbone_params, lr=1e-4),
            dict(params=head_params, lr=1e-3),
        ]
    return m, param_groups


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    yp, yt = [], []
    for x, y in loader:
        x = x.to(device)
        logits = model(x)
        yp.extend(logits.argmax(1).cpu().tolist())
        yt.extend(y.tolist())
    from sklearn.metrics import accuracy_score, f1_score
    return dict(
        accuracy=float(accuracy_score(yt, yp)),
        macro_f1=float(f1_score(yt, yp, average="macro", zero_division=0)),
        weighted_f1=float(f1_score(yt, yp, average="weighted", zero_division=0)),
        per_class_f1=[float(x) for x in f1_score(yt, yp, labels=list(range(N_CLASS)),
                                                 average=None, zero_division=0)],
        preds=yp, labels=yt,
    )


def count_params_flops(model, device):
    from thop import profile
    model.eval()
    dummy = torch.randn(1, 3, 224, 224).to(device)
    flops, params = profile(model, inputs=(dummy,), verbose=False)
    return dict(params=int(params), flops=int(flops),
                params_m=round(params / 1e6, 3), gflops=round(flops / 1e9, 3))


def train_one_seed(name, seed, epochs, freeze_backbone, device):
    images, groups, splits = pickle.loads(SPLIT_PKL.read_bytes())
    splits = extend_splits(images, groups, splits)               # extend to seeds 51/67
    splits = extend_splits_more(images, groups, splits, [seed])  # extend to seeds 101-149
    train_idx = [i for gk in splits[seed]["train"] for i in groups[gk]]
    val_idx = [i for gk in splits[seed]["val"] for i in groups[gk]]
    test_idx = [i for gk in splits[seed]["test"] for i in groups[gk]]

    train_ds = SplitDataset(images, train_idx, build_transforms(True))
    val_ds = SplitDataset(images, val_idx, build_transforms(False))
    test_ds = SplitDataset(images, test_idx, build_transforms(False))
    train_loader = DataLoader(train_ds, batch_size=64, shuffle=True, num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=128, shuffle=False, num_workers=2, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=128, shuffle=False, num_workers=2, pin_memory=True)

    model, param_groups = build_model(name, freeze_backbone)
    model = model.to(device)
    opt = torch.optim.AdamW(param_groups, weight_decay=1e-4)
    lossf = nn.CrossEntropyLoss()

    eff = count_params_flops(model, device)

    best_val_mf = -1.0
    best_state = None
    t0 = time.perf_counter()
    peak = 0
    for ep in range(epochs):
        model.train()
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss = lossf(model(x), y)
            loss.backward()
            opt.step()
            if device.type == "cuda":
                peak = max(peak, torch.cuda.max_memory_allocated() / 1024 ** 2)
        mv = evaluate(model, val_loader, device)
        if mv["macro_f1"] > best_val_mf:
            best_val_mf = mv["macro_f1"]
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    # final-epoch model, matching the fixed 20-epoch protocol of the head arms
    final_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
    mt_final = evaluate(model, test_loader, device)
    # best-validation-epoch model (the alternative selection rule)
    model.load_state_dict(best_state)
    mt_best = evaluate(model, test_loader, device)

    tag = f"{name}{'_frozen' if freeze_backbone else ''}_s{seed}"
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(final_state, CKPT_DIR / f"{tag}_final_epoch.pt")
    torch.save(best_state, CKPT_DIR / f"{tag}_best_val.pt")
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    result = dict(model=name, freeze_backbone=freeze_backbone, seed=seed, epochs=epochs,
                  train_seconds=round(time.perf_counter() - t0, 2),
                  peak_memory_mb=round(peak, 2),
                  params=eff["params"], flops=eff["flops"], params_m=eff["params_m"],
                  gflops=eff["gflops"], best_val_macro_f1=best_val_mf,
                  test_final_epoch=dict(accuracy=mt_final["accuracy"], macro_f1=mt_final["macro_f1"],
                            weighted_f1=mt_final["weighted_f1"], per_class_f1=mt_final["per_class_f1"]),
                  test_best_val=dict(accuracy=mt_best["accuracy"], macro_f1=mt_best["macro_f1"],
                            weighted_f1=mt_best["weighted_f1"], per_class_f1=mt_best["per_class_f1"]))
    (RESULT_DIR / f"{tag}.json").write_text(json.dumps(result, indent=2, ensure_ascii=False))
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["convnext_tiny", "efficientnet_v2_s"])
    ap.add_argument("--freeze_backbone", action="store_true")
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--epochs", type=int, default=20)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device={device} model={args.model} freeze={args.freeze_backbone} "
          f"seed={args.seed} epochs={args.epochs}", flush=True)

    r = train_one_seed(args.model, args.seed, args.epochs, args.freeze_backbone, device)
    print(json.dumps(r, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
