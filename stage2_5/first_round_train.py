#!/usr/bin/env python
"""Stage 2.5 first-round training: three arms (Equal / Stability / Full) x 3 seeds.

Design (first-round screening protocol):
  - frozen ImageNet-pretrained EfficientNetV2-S; extract the global feature g and one region feature r per box.
  - trainable head: projection P (1280->256), classifier W (256->7); the Full arm also has a gate.
  - the three arms share the features; only the aggregation weights q and the gate differ:
      equal     q_i = 1
      stability  q_i = LRE score (cached)
      full       q_i = LRE score plus the gate alpha
  - training uses translation rho = 0.3 boxes; validation and test use the unperturbed original boxes.

Usage:
  python stage2_5/first_round_train.py --precompute                 # extract the features once
  python stage2_5/first_round_train.py --arm full --seed 11 --epochs 20
"""
import argparse
import json
import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image, ImageOps
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

CACHE = PROJECT / "outputs/tealeafbd_split/round1_cache.pkl"
FEATURES = PROJECT / "outputs/tealeafbd_split/features.pkl"
CKPT_DIR = PROJECT / "outputs/checkpoints/round1"
NORM = transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
RESIZE = transforms.Resize((224, 224))
TOT = transforms.ToTensor()


def imread_pil(path):
    with Image.open(path) as im:
        return ImageOps.exif_transpose(im).convert("RGB")


class Head(nn.Module):
    def __init__(self, d_in=1280, d=256, n_class=7, use_gate=False):
        super().__init__()
        self.proj = nn.Linear(d_in, d)
        self.cls = nn.Linear(d, n_class)
        self.gate = nn.Sequential(nn.Linear(2 * d, d), nn.ReLU(), nn.Linear(d, 1), nn.Sigmoid()) if use_gate else None

    def forward(self, g, R, q):
        gp = self.proj(g)  # (B, d)
        fl = []
        for r, qq in zip(R, q):
            if r is None or r.shape[0] == 0:
                fl.append(torch.zeros_like(gp[0]))
                continue
            rp = self.proj(r)  # (N, d)
            w = qq.unsqueeze(1)  # (N,1)
            fl.append((rp * w).sum(0) / (w.sum() + 1e-6))
        fl = torch.stack(fl)  # (B, d)
        if self.gate is not None:
            a = self.gate(torch.cat([gp, fl], dim=1))  # (B,1)
            f = gp + a * fl
        else:
            f = gp + fl
        return self.cls(f)


def precompute(device):
    cache = pickle.loads(CACHE.read_bytes())
    backbone = models.efficientnet_v2_s(weights=models.EfficientNet_V2_S_Weights.DEFAULT)
    backbone.classifier = nn.Identity()
    backbone = backbone.to(device).eval()
    out = {"classes": cache["classes"], "splits": {}}
    for seed, sp in cache["splits"].items():
        out["splits"][seed] = {}
        for split in ["train", "val", "test"]:
            feats = []
            entries = sp[split]
            # process in batches
            for i in range(0, len(entries), 32):
                chunk = entries[i:i + 32]
                gb = [NORM(TOT(RESIZE(imread_pil(e["path"])))).to(device) for e in chunk]
                gb = torch.stack(gb)
                with torch.no_grad():
                    gf = backbone(gb).cpu().numpy()  # (B,1280)
                # region crops
                region_list = []
                for e in chunk:
                    img = imread_pil(e["path"])
                    W, H = img.size
                    crops = []
                    for (cx, cy, bw, bh) in e["boxes"]:
                        x1 = (cx - bw / 2) * W; x2 = (cx + bw / 2) * W
                        y1 = (cy - bh / 2) * H; y2 = (cy + bh / 2) * H
                        c = img.crop((max(0, x1), max(0, y1), min(W, x2), min(H, y2)))
                        if c.size[0] < 4 or c.size[1] < 4:
                            c = img.crop((0, 0, W, H))
                        crops.append(NORM(TOT(RESIZE(c))))
                    if crops:
                        rb = torch.stack(crops).to(device)
                        with torch.no_grad():
                            rf = backbone(rb).cpu().numpy()
                    else:
                        rf = np.zeros((0, 1280), dtype=np.float32)
                    region_list.append(rf)
                for j, e in enumerate(chunk):
                    feats.append(dict(path=e["path"], cid=e["cid"], boxes=e["boxes"], q=e["q"],
                                      g=gf[j], r=region_list[j]))
            out["splits"][seed][split] = feats
            print(f"precompute seed={seed} split={split} n={len(feats)}")
    FEATURES.write_bytes(pickle.dumps(out))
    print("saved", FEATURES)


def build_dataset(feats):
    return feats  # plain list


def collate(batch):
    g = torch.from_numpy(np.stack([b["g"] for b in batch]))
    y = torch.tensor([b["cid"] for b in batch], dtype=torch.long)
    R = [torch.from_numpy(b["r"]) for b in batch]
    q = [torch.from_numpy(np.asarray(b["q"], dtype=np.float32)) for b in batch]
    return g, R, q, y


def train_arm(arm, seed, epochs, device):
    feats = pickle.loads(FEATURES.read_bytes())
    tr = feats["splits"][seed]["train"]
    va = feats["splits"][seed]["val"]
    te = feats["splits"][seed]["test"]

    use_gate = (arm == "full")
    head = Head(use_gate=use_gate).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=1e-4)
    lossf = nn.CrossEntropyLoss()

    def arm_q(q):
        if arm == "equal":
            return torch.ones_like(q)
        return q  # stability / full use the cached LRE q

    loader = DataLoader(tr, batch_size=64, shuffle=True, collate_fn=collate)
    t0 = time.perf_counter()
    peak = 0
    for ep in range(epochs):
        tot = cor = 0
        for g, R, q, y in loader:
            g = g.to(device); y = y.to(device)
            R = [r.to(device) for r in R]
            q = [arm_q(qq).to(device) for qq in q]
            logits = head(g, R, q)
            loss = lossf(logits, y)
            opt.zero_grad(); loss.backward(); opt.step()
            tot += y.numel(); cor += (logits.argmax(1) == y).sum().item()
        if device.type == "cuda":
            peak = max(peak, torch.cuda.max_memory_allocated() / 1024**2)
    train_sec = time.perf_counter() - t0

    def evaluate(entries, tag):
        head.eval()
        yp, yt = [], []
        with torch.no_grad():
            for g, R, q, y in DataLoader(entries, batch_size=256, collate_fn=collate):
                g = g.to(device); y = y.to(device)
                R = [r.to(device) for r in R]
                q = [arm_q(qq).to(device) for qq in q]
                yp.extend(head(g, R, q).argmax(1).cpu().tolist())
                yt.extend(y.cpu().tolist())
        return yt, yp

    def metrics(yt, yp):
        from sklearn.metrics import accuracy_score, f1_score
        return dict(accuracy=accuracy_score(yt, yp),
                    macro_f1=f1_score(yt, yp, average="macro", zero_division=0),
                    weighted_f1=f1_score(yt, yp, average="weighted", zero_division=0))

    yt_va, yp_va = evaluate(va, "val")
    yt_te, yp_te = evaluate(te, "test")
    mv = metrics(yt_va, yp_va)
    mt = metrics(yt_te, yp_te)

    # checkpoint save/restore check (non-ASCII paths)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    ck = CKPT_DIR / f"{arm}_s{seed}.pt"
    torch.save(head.state_dict(), ck)
    head2 = Head(use_gate=use_gate).to(device)
    head2.load_state_dict(torch.load(ck, map_location=device))
    ok = all(torch.equal(p, q) for p, q in zip(head.parameters(), head2.parameters()))

    result = dict(arm=arm, seed=seed, epochs=epochs,
                  train_seconds=round(train_sec, 2), peak_memory_mb=round(peak, 2),
                  val=mv, test=mt, checkpoint_restore_ok=ok)
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--precompute", action="store_true")
    ap.add_argument("--arm", choices=["equal", "stability", "full"])
    ap.add_argument("--seed", type=int)
    ap.add_argument("--epochs", type=int, default=20)
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.precompute:
        precompute(device)
        return
    if not args.arm or args.seed is None:
        raise SystemExit("need --arm and --seed (or --precompute)")
    res = train_arm(args.arm, args.seed, args.epochs, device)
    out = PROJECT / "outputs/tealeafbd_split" / f"result_{args.arm}_s{args.seed}.json"
    out.write_text(json.dumps(res, indent=2, ensure_ascii=False))
    print(json.dumps(res, ensure_ascii=False))


if __name__ == "__main__":
    main()
