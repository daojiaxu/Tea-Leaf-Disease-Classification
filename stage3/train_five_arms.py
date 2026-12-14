#!/usr/bin/env python
"""Stage 3 training of the five arms: Global / Equal / Random / Stability / Full (identity gate).

Reuses stage26_features.pkl (frozen EfficientNetV2-S features) and trains the head only.
- paired initialisation: all arms share the same proj/cls starting values from manual_seed(seed).
- Random Weight = shuffle(q): same score distribution, only the box-to-weight assignment is randomised.
- Full uses the near-identity gate initialisation (gate[-2]: W = 0, b = +6).

Usage:
  python stage3/train_five_arms.py --arm full --seed 11 --noise translation --rho 0.3 --epochs 20
  python stage3/train_five_arms.py --smoke --seed 11   # smoke test of the five arms (rho = 0.3)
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
from torch.utils.data import DataLoader

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

FEATURES = PROJECT / "outputs/tealeafbd_split/stage26_features.pkl"
CKPT_DIR = PROJECT / "outputs/checkpoints/stage3"
RESULT_DIR = PROJECT / "outputs/tealeafbd_split"
ARMS = ["global", "equal", "random", "stability", "full"]
CLASSES = ["Algal leaf spot", "Brown Blight", "Gray Blight", "Healthy",
           "Helopelties", "Red Rust", "Red Spider"]


class Head(nn.Module):
    def __init__(self, arm, d_in=1280, d=256, n_class=7):
        super().__init__()
        assert arm in ARMS, arm
        self.arm = arm
        self.proj = nn.Linear(d_in, d)
        self.cls = nn.Linear(d, n_class)
        self.gate = None
        if arm == "full":
            self.gate = nn.Sequential(
                nn.Linear(2 * d, d), nn.ReLU(), nn.Linear(d, 1), nn.Sigmoid()
            )
            # near-identity gate initialisation (the last Linear is gate[-2]: W=0, b=+6)
            nn.init.zeros_(self.gate[-2].weight)
            nn.init.constant_(self.gate[-2].bias, 6.0)

    def forward_full(self, g, R, q):
        gp = self.proj(g)
        if self.arm == "global":
            return self.cls(gp), None, gp, None
        fl_list = []
        for r, qq in zip(R, q):
            if r is None or r.shape[0] == 0:
                fl_list.append(torch.zeros_like(gp[0]))
                continue
            rp = self.proj(r)
            w = qq.unsqueeze(1)
            fl_list.append((rp * w).sum(0) / (w.sum() + 1e-6))
        fl = torch.stack(fl_list)
        if self.gate is not None:
            a = self.gate(torch.cat([gp, fl], dim=1))
            f = gp + a * fl
            return self.cls(f), a.squeeze(1), gp, fl
        return self.cls(gp + fl), None, gp, fl

    def forward(self, g, R, q):
        return self.forward_full(g, R, q)[0]


def make_head(arm, seed, device):
    """Paired initialisation: all five arms share the same proj/cls starting values."""
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    proto = Head(arm).to(device)  # reference initialisation produced under the fixed seed
    head = Head(arm).to(device)
    head.proj.load_state_dict(proto.proj.state_dict())
    head.cls.load_state_dict(proto.cls.state_dict())
    return head


def collate(batch):
    g = torch.from_numpy(np.stack([b["g"] for b in batch]))
    y = torch.tensor([b["cid"] for b in batch], dtype=torch.long)
    R = [torch.from_numpy(b["r"]) for b in batch]
    q = [torch.from_numpy(np.asarray(b["q"], dtype=np.float32)) for b in batch]
    return g, R, q, y


def arm_q(q, arm):
    if arm == "equal":
        return torch.ones_like(q)
    return q  # random/stability/full use their own pre-computed q (random was shuffled at load time)


def gen_random_q(entries, seed):
    """In-place shuffle of q for every entry, used as the random weights; the distribution is preserved.

    A single long-lived RNG (default_rng(seed)) is consumed so different entries get different permutations.
    Returns None; the q field of each entry is modified in place."""
    rng = np.random.default_rng(seed)
    for e in entries:
        q = np.asarray(e["q"], dtype=np.float32)
        if len(q) > 0:
            rng.shuffle(q)  # shuffle in place; the distribution is unchanged
            e["q"] = q


def gate_grad_norm(head):
    if head.gate is None:
        return None
    total = 0.0
    for name, p in head.named_parameters():
        if name.startswith("gate") and p.grad is not None:
            total += float((p.grad.detach().norm() ** 2).item())
    return total ** 0.5


def evaluate(head, entries, arm, device):
    head.eval()
    yp, yt = [], []
    alphas, gnorms, lnorms = [], [], []
    with torch.no_grad():
        for g, R, q, y in DataLoader(entries, batch_size=256, collate_fn=collate):
            g = g.to(device); y = y.to(device)
            R = [r.to(device) for r in R]
            q = [arm_q(qq, arm).to(device) for qq in q]
            logits, a, gp, fl = head.forward_full(g, R, q)
            yp.extend(logits.argmax(1).cpu().tolist())
            yt.extend(y.cpu().tolist())
            if a is not None:
                alphas.extend(a.cpu().tolist())
            if gp is not None:
                gnorms.extend([float(x.detach().norm().item()) for x in gp])
            if fl is not None:
                lnorms.extend([float(x.detach().norm().item()) for x in fl])
    from sklearn.metrics import accuracy_score, f1_score
    a = np.asarray(alphas) if alphas else None
    return dict(
        accuracy=float(accuracy_score(yt, yp)),
        macro_f1=float(f1_score(yt, yp, average="macro", zero_division=0)),
        weighted_f1=float(f1_score(yt, yp, average="weighted", zero_division=0)),
        alpha_mean=float(a.mean()) if a is not None else None,
        alpha_std=float(a.std()) if a is not None else None,
        alpha_p10=float(np.percentile(a, 10)) if a is not None else None,
        alpha_p50=float(np.percentile(a, 50)) if a is not None else None,
        alpha_p90=float(np.percentile(a, 90)) if a is not None else None,
        global_norm=float(np.mean(gnorms)) if gnorms else None,
        local_norm=float(np.mean(lnorms)) if lnorms else None,
    )


def train_arm(arm, seed, epochs, device):
    feats = pickle.loads(FEATURES.read_bytes())
    tr = feats["splits"][seed]["train_noisy"]   # Translation ρ=0.3
    va = feats["splits"][seed]["val"]
    te = feats["test"]

    # random arm: pre-compute shuffle(q) separately for train, validation and test
    if arm == "random":
        gen_random_q(tr, seed)
        gen_random_q(va, seed)
        gen_random_q(te, seed)

    head = make_head(arm, seed, device)
    opt = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=1e-4)
    lossf = nn.CrossEntropyLoss()

    gen = torch.Generator().manual_seed(seed * 1000 + 3)
    loader = DataLoader(tr, batch_size=64, shuffle=True, generator=gen, collate_fn=collate)
    eam, eas, egn = [], [], []
    t0 = time.perf_counter(); peak = 0
    for ep in range(epochs):
        ba, bg = [], []
        for g, R, q, y in loader:
            g = g.to(device); y = y.to(device)
            R = [r.to(device) for r in R]
            q = [arm_q(qq, arm).to(device) for qq in q]
            logits, a, gp, fl = head.forward_full(g, R, q)
            loss = lossf(logits, y)
            opt.zero_grad()
            loss.backward()
            gn = gate_grad_norm(head)
            if gn is not None:
                bg.append(gn)
            opt.step()
            if a is not None:
                ba.extend(a.detach().cpu().tolist())
        if ba:
            a = np.asarray(ba)
            eam.append(float(a.mean())); eas.append(float(a.std()))
        if bg:
            egn.append(float(np.mean(bg)))
        if device.type == "cuda":
            peak = max(peak, torch.cuda.max_memory_allocated() / 1024 ** 2)
    train_sec = time.perf_counter() - t0

    mv = evaluate(head, va, arm, device)
    mt = evaluate(head, te, arm, device)

    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    ck = CKPT_DIR / f"{arm}_translation_rho0.3_s{seed}.pt"
    torch.save(head.state_dict(), ck)

    return dict(
        arm=arm, seed=seed, noise="translation", rho=0.3, epochs=epochs,
        train_seconds=round(train_sec, 2), peak_memory_mb=round(peak, 2),
        val=mv, test=mt,
        epoch_alpha_mean=eam, epoch_alpha_std=eas, epoch_gate_grad_norm=egn,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=ARMS)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--noise", default="translation")
    ap.add_argument("--rho", type=float, default=0.3)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device", device)

    arms = ARMS if args.smoke else [args.arm]
    all_results = []
    for arm in arms:
        print(f"=== {arm} s{args.seed} {args.noise} rho={args.rho} ===", flush=True)
        r = train_arm(arm, args.seed, args.epochs, device)
        all_results.append(r)
        tag = f"{arm}_{args.noise}_rho{args.rho}_s{args.seed}"
        (RESULT_DIR / f"stage3_{tag}.json").write_text(
            json.dumps(r, indent=2, ensure_ascii=False))
        print(json.dumps(dict(arm=arm, test=r["test"],
                              train_seconds=r["train_seconds"]), ensure_ascii=False), flush=True)

    if args.smoke:
        summary = {}
        for r in all_results:
            summary[r["arm"]] = dict(
                accuracy=r["test"]["accuracy"], macro_f1=r["test"]["macro_f1"],
                weighted_f1=r["test"]["weighted_f1"])
        out = PROJECT / "reports/stage3/stage3_smoke_summary.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
        print("\n=== SMOKE SUMMARY ===")
        print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
