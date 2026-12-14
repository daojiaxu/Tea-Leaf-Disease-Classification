#!/usr/bin/env python
"""Stage 3 - main training of the five-arm batch.

Protocol (applied identically to every run):
- Five arms: Global / Equal / Random / Stability / Full (identity-initialised gate).
- Seeds 11/23/37/51/67; noises translation/scaling/false-positive at rho in {0.1,0.3,0.6},
  plus the clean reference (rho = 0).
- Training sees the perturbed boxes; validation and test always see the original boxes.
- All five arms in a (seed, noise, rho) cell share the same noise instance and the same
  feature cache, i.e. exactly the same entries.
- Head, loss, optimiser, epoch budget and gate initialisation match the smoke-test script.
- The feature cache is read-only (never regenerated or overwritten); the LRE weights q are
  computed on the fly and recycled through q_cache.pkl.

Usage (one batch per call):
  python stage3/train_batch2.py --noise clean          # clean reference, 25 runs
  python stage3/train_batch2.py --noise translation    # translation batch, 75 runs
  python stage3/train_batch2.py --noise scaling        # scaling batch, 75 runs
  python stage3/train_batch2.py --noise false_positive # false-positive batch, 75 runs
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
from torch.utils.data import DataLoader

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from stage2_5.box_noise_simulation import add_noise  # noqa: E402
from stage2_5.lre_reliability import reliability  # noqa: E402
from stage2_6.prepare_stage26 import load_boxes  # noqa: E402
from stage3.feature_cache import FeatureCache, box_key  # noqa: E402
from stage3.build_feature_cache import noise_rng, extend_splits  # noqa: E402

SPLIT_PKL = PROJECT / "outputs/tealeafbd_split/split.pkl"
CACHE_DIR = PROJECT / "outputs/tealeafbd_split/feature_cache"
Q_CACHE_PATH = PROJECT / "outputs/tealeafbd_split/q_cache.pkl"
CKPT_DIR = PROJECT / "outputs/checkpoints/stage3"
RESULT_DIR = PROJECT / "outputs/tealeafbd_split"
PRED_DIR = PROJECT / "outputs/tealeafbd_split/stage3_preds"

ARMS = ["global", "equal", "random", "stability", "full"]
CLASSES = ["Algal leaf spot", "Brown Blight", "Gray Blight", "Healthy",
           "Helopelties", "Red Rust", "Red Spider"]
SEEDS = [11, 23, 37, 51, 67]
EPOCHS = 20

# per batch: noise -> [(noise_label, rho), ...]
BATCHES = {
    "clean": [("clean", 0.0)],
    "translation": [("translation", 0.1), ("translation", 0.3), ("translation", 0.6)],
    "scaling": [("scaling", 0.1), ("scaling", 0.3), ("scaling", 0.6)],
    "false_positive": [("false_positive", 0.1), ("false_positive", 0.3), ("false_positive", 0.6)],
}


def imread_unicode(path):
    import cv2
    return cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)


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
            # near-identity init: the last Linear (gate[-2]) gets W=0, b=+6 so that alpha0 = sigmoid(6)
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
    proto = Head(arm).to(device)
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
    return q


def copy_with_shuffled_q(entries, seed):
    """Random arm: shuffle the q values within each image (copies only), keeping the score
    distribution identical to the reliability-weighted arm."""
    rng = np.random.default_rng(seed)
    out = []
    for e in entries:
        q = np.array(e["q"], dtype=np.float32)
        if len(q) > 0:
            rng.shuffle(q)
        out.append({**e, "q": q})
    return out


def gate_grad_norm(head):
    if head.gate is None:
        return None
    total = 0.0
    for name, p in head.named_parameters():
        if name.startswith("gate") and p.grad is not None:
            total += float((p.grad.detach().norm() ** 2).item())
    return total ** 0.5


def evaluate(head, entries, arm, device):
    """Return (metrics, logits_array, yt_array)."""
    head.eval()
    yp, yt, logits = [], [], []
    alphas, gnorms, lnorms = [], [], []
    with torch.no_grad():
        for g, R, q, y in DataLoader(entries, batch_size=256, collate_fn=collate):
            g = g.to(device)
            y = y.to(device)
            R = [r.to(device) for r in R]
            q = [arm_q(qq, arm).to(device) for qq in q]
            lg, a, gp, fl = head.forward_full(g, R, q)
            logits.extend(lg.cpu().tolist())
            yp.extend(lg.argmax(1).cpu().tolist())
            yt.extend(y.cpu().tolist())
            if a is not None:
                alphas.extend(a.cpu().tolist())
            if gp is not None:
                gnorms.extend([float(x.detach().norm().item()) for x in gp])
            if fl is not None:
                lnorms.extend([float(x.detach().norm().item()) for x in fl])
    from sklearn.metrics import accuracy_score, f1_score
    a = np.asarray(alphas) if alphas else None
    metrics = dict(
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
    return metrics, np.asarray(logits, dtype=np.float32), np.asarray(yt, dtype=np.int64)


def train_arm(arm, seed, noise, rho, train_entries, val_entries, test_entries, device):
    """Train one arm and return the full result dict. The entries already carry g/r/q/cid."""
    # random arm: use the shuffled copy of q
    tr = copy_with_shuffled_q(train_entries, seed) if arm == "random" else train_entries
    va = copy_with_shuffled_q(val_entries, seed) if arm == "random" else val_entries
    te = copy_with_shuffled_q(test_entries, seed) if arm == "random" else test_entries

    head = make_head(arm, seed, device)
    opt = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=1e-4)
    lossf = nn.CrossEntropyLoss()

    gen = torch.Generator().manual_seed(seed * 1000 + 3)
    loader = DataLoader(tr, batch_size=64, shuffle=True, generator=gen, collate_fn=collate)
    eam, eas, egn = [], [], []
    t0 = time.perf_counter()
    peak = 0
    for ep in range(EPOCHS):
        ba, bg = [], []
        for g, R, q, y in loader:
            g = g.to(device)
            y = y.to(device)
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
            eam.append(float(a.mean()))
            eas.append(float(a.std()))
        if bg:
            egn.append(float(np.mean(bg)))
        if device.type == "cuda":
            peak = max(peak, torch.cuda.max_memory_allocated() / 1024 ** 2)
    train_sec = time.perf_counter() - t0

    mv, _, _ = evaluate(head, va, arm, device)
    mt, logits, yt = evaluate(head, te, arm, device)

    tag = f"{arm}_{noise}_rho{rho}_s{seed}"
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(head.state_dict(), CKPT_DIR / f"{tag}.pt")
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(PRED_DIR / f"{tag}.npz", logits=logits, labels=yt)

    return dict(
        arm=arm, seed=seed, noise=noise, rho=rho, epochs=EPOCHS,
        train_seconds=round(train_sec, 2), peak_memory_mb=round(peak, 2),
        val=mv, test=mt,
        epoch_alpha_mean=eam, epoch_alpha_std=eas, epoch_gate_grad_norm=egn,
    )


def compute_q_for_image(img_idx, boxes, bgr, q_cache):
    """Box-level reliability: read from q_cache when present, otherwise compute per image and cache."""
    keys = [box_key(b) for b in boxes]
    missing = [(img_idx, k) for k in keys if (img_idx, k) not in q_cache]
    if missing:
        q, _ = reliability(bgr, boxes, seed=0)
        for k, qv in zip(keys, q):
            q_cache[(img_idx, k)] = float(qv)
    return [q_cache[(img_idx, k)] for k in keys]


def build_entries(group_keys, groups, images, cache, noise, rho, seed, q_cache):
    """Build the entries by expanding the split groups in order (same order as build_feature_cache)."""
    rng = noise_rng(seed, noise, rho) if (rho > 0 and noise != "clean") else None
    entries = []
    misses = 0
    for gk in group_keys:
        for img_idx in groups[gk]:
            it = images[img_idx]
            orig = load_boxes(it["path"])
            if rng is not None:
                boxes = add_noise(orig, noise, rho, rng) if orig else []
            else:
                boxes = [list(b) for b in orig]
            g = cache.g[img_idx]
            if boxes:
                r_list = cache.get_r(img_idx, boxes)
                # completeness check: any miss is fatal, the cache must be complete
                if any(x is None for x in r_list):
                    misses += len([x for x in r_list if x is None])
                r = np.stack([x if x is not None else np.zeros(1280, np.float32)
                              for x in r_list]).astype(np.float32)
                bgr = imread_unicode(it["path"])
                q = np.asarray(compute_q_for_image(img_idx, boxes, bgr, q_cache), dtype=np.float32)
            else:
                r = np.zeros((0, 1280), dtype=np.float32)
                q = np.zeros((0,), dtype=np.float32)
            entries.append(dict(image_idx=img_idx, cid=it["cid"], g=g, r=r, q=q, boxes=boxes))
    if misses:
        print(f"  [WARN] r cache miss={misses} (expected 0 - check the cache)", flush=True)
    return entries


def load_q_cache(path=None):
    p = Path(path) if path else Q_CACHE_PATH
    if p.exists():
        return pickle.loads(p.read_bytes())
    return {}


def save_q_cache(q_cache, path=None):
    p = Path(path) if path else Q_CACHE_PATH
    p.write_bytes(pickle.dumps(q_cache, protocol=4))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--noise", required=True, choices=list(BATCHES.keys()))
    ap.add_argument("--q_cache", default=None,
                    help="path to q_cache (use a separate file per worker to avoid clashes)")
    args = ap.parse_args()

    q_cache_path = args.q_cache or str(Q_CACHE_PATH)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device", device, "q_cache", q_cache_path, flush=True)

    images, groups, splits = pickle.loads(SPLIT_PKL.read_bytes())
    splits = extend_splits(images, groups, splits)
    cache = FeatureCache(CACHE_DIR).load()
    q_cache = load_q_cache(q_cache_path)
    print(f"cache r_count={cache.r_count}, q_cache entries={len(q_cache)}", flush=True)

    # the test split is frozen and shared by all seeds: prepare it once, with clean boxes
    test_group_keys = splits[11]["test"]
    test_entries = build_entries(test_group_keys, groups, images, cache, "clean", 0.0, 11, q_cache)
    save_q_cache(q_cache, q_cache_path)
    print(f"test entries={len(test_entries)}", flush=True)

    variants = BATCHES[args.noise]
    all_results = []
    for noise, rho in variants:
        for seed in SEEDS:
            t_seed0 = time.perf_counter()
            print(f"=== prepare {noise} rho={rho} seed={seed} ===", flush=True)
            train_keys = splits[seed]["train"]
            val_keys = splits[seed]["val"]
            train_entries = build_entries(train_keys, groups, images, cache, noise, rho, seed, q_cache)
            val_entries = build_entries(val_keys, groups, images, cache, "clean", 0.0, seed, q_cache)
            save_q_cache(q_cache, q_cache_path)  # incremental dump so a crash does not lose work
            print(f"  train={len(train_entries)} val={len(val_entries)} "
                  f"prep={time.perf_counter()-t_seed0:.1f}s", flush=True)

            for arm in ARMS:
                t0 = time.perf_counter()
                r = train_arm(arm, seed, noise, rho, train_entries, val_entries,
                              test_entries, device)
                all_results.append(r)
                tag = f"{arm}_{noise}_rho{rho}_s{seed}"
                (RESULT_DIR / f"stage3_{tag}.json").write_text(
                    json.dumps(r, indent=2, ensure_ascii=False))
                print(f"  {arm:9s} test_acc={r['test']['accuracy']:.4f} "
                      f"macro_f1={r['test']['macro_f1']:.4f} "
                      f"{time.perf_counter()-t0:.1f}s", flush=True)

    summary = {"noise": args.noise, "variants": variants, "n_results": len(all_results)}
    (RESULT_DIR / f"stage3_summary_{args.noise}.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"=== BATCH {args.noise} DONE: {len(all_results)} runs ===", flush=True)


if __name__ == "__main__":
    main()
