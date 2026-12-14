#!/usr/bin/env python
"""Stage 4.2 - train the remaining runs (five conditions x five arms x ten new seeds).

Reuses the model and training logic of train_batch2 (Head, gate init, optimiser, epochs); only these change:
- new seeds SEEDS42, a separate feature_cache_stage42, a separate q_cache and a separate output folder.
- results are prefixed stage42_ and written to separate folders; the earlier runs are not overwritten.

Usage (one condition per call):
  python stage4_2/train_stage42.py --noise clean
  python stage4_2/train_stage42.py --noise translation --rho 0.3
  python stage4_2/train_stage42.py --noise translation --rho 0.6
  python stage4_2/train_stage42.py --noise scaling --rho 0.3
  python stage4_2/train_stage42.py --noise false_positive --rho 0.3
"""
import argparse
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import torch

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from stage3.train_batch2 import (Head, make_head, collate, arm_q, gate_grad_norm,  # noqa: E402
                                 evaluate, copy_with_shuffled_q, compute_q_for_image,
                                 build_entries, FeatureCache, load_q_cache, save_q_cache,
                                 imread_unicode)
from stage2_6.prepare_stage26 import load_boxes  # noqa: E402
from stage3.build_feature_cache import noise_rng  # noqa: E402
from stage4_2.common_42 import (SEEDS42, CACHE42_DIR, Q_CACHE42, CKPT42_DIR,  # noqa: E402
                                RESULT42_DIR, PRED42_DIR, extend_splits_more)

SPLIT_PKL = PROJECT / "outputs/tealeafbd_split/split.pkl"
OLD_Q_CACHE = PROJECT / "outputs/tealeafbd_split/q_cache.pkl"
ARMS = ["global", "equal", "random", "stability", "full"]
EPOCHS = 20

# parse the condition
COND_MAP = {
    "clean": ("clean", 0.0),
    "translation": ("translation", None),
    "scaling": ("scaling", None),
    "false_positive": ("false_positive", None),
}


def train_arm42(arm, seed, noise, rho, train_entries, val_entries, test_entries, device):
    """Identical to train_batch2.train_arm; only the output folder differs."""
    tr = copy_with_shuffled_q(train_entries, seed) if arm == "random" else train_entries
    va = copy_with_shuffled_q(val_entries, seed) if arm == "random" else val_entries
    te = copy_with_shuffled_q(test_entries, seed) if arm == "random" else test_entries

    head = make_head(arm, seed, device)
    opt = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=1e-4)
    lossf = torch.nn.CrossEntropyLoss()

    from torch.utils.data import DataLoader
    gen = torch.Generator().manual_seed(seed * 1000 + 3)
    loader = DataLoader(tr, batch_size=64, shuffle=True, generator=gen, collate_fn=collate)
    eam, eas, egn = [], [], []
    t0 = time.perf_counter()
    peak = 0
    for ep in range(EPOCHS):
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

    mv, _, _ = evaluate(head, va, arm, device)
    mt, logits, yt = evaluate(head, te, arm, device)

    tag = f"{arm}_{noise}_rho{rho}_s{seed}"
    CKPT42_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(head.state_dict(), CKPT42_DIR / f"{tag}.pt")
    PRED42_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(PRED42_DIR / f"{tag}.npz", logits=logits, labels=yt)

    return dict(
        arm=arm, seed=seed, noise=noise, rho=rho, epochs=EPOCHS,
        train_seconds=round(train_sec, 2), peak_memory_mb=round(peak, 2),
        val=mv, test=mt,
        epoch_alpha_mean=eam, epoch_alpha_std=eas, epoch_gate_grad_norm=egn,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--noise", required=True, choices=list(COND_MAP.keys()))
    ap.add_argument("--rho", type=float, default=None)
    ap.add_argument("--q_cache", default=None, help="separate q_cache path (avoids clashes when running in parallel)")
    args = ap.parse_args()

    q_cache_path = args.q_cache or str(Q_CACHE42)

    noise_base, default_rho = COND_MAP[args.noise]
    # resolve the rho list
    if noise_base == "clean":
        variants = [("clean", 0.0)]
    else:
        rho = args.rho if args.rho is not None else default_rho
        assert rho in [0.3, 0.6], "Stage 4.2 uses rho = 0.3 or 0.6 only"
        variants = [(noise_base, rho)]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device", device, flush=True)

    images, groups, splits = pickle.loads(SPLIT_PKL.read_bytes())
    splits = extend_splits_more(images, groups, splits, SEEDS42)
    cache = FeatureCache(CACHE42_DIR).load()

    # q_cache: use the new one, otherwise copy from the existing file (clean q is reused)
    qp = Path(q_cache_path)
    if not qp.exists():
        if OLD_Q_CACHE.exists():
            qp.write_bytes(OLD_Q_CACHE.read_bytes())
        else:
            qp.write_bytes(pickle.dumps({}, protocol=4))
    q_cache = load_q_cache(str(qp))
    print(f"cache r_count={cache.r_count}, q_cache={len(q_cache)}", flush=True)

    # test is frozen and uses clean boxes
    test_entries = build_entries(splits[11]["test"], groups, images, cache, "clean", 0.0, 11, q_cache)
    save_q_cache(q_cache, str(qp))
    print(f"test entries={len(test_entries)}", flush=True)

    all_results = []
    for noise, rho in variants:
        for seed in SEEDS42:
            t0 = time.perf_counter()
            print(f"=== prepare {noise} rho={rho} seed={seed} ===", flush=True)
            train_entries = build_entries(splits[seed]["train"], groups, images, cache, noise, rho, seed, q_cache)
            val_entries = build_entries(splits[seed]["val"], groups, images, cache, "clean", 0.0, seed, q_cache)
            save_q_cache(q_cache, str(qp))
            print(f"  train={len(train_entries)} val={len(val_entries)} "
                  f"prep={time.perf_counter()-t0:.1f}s", flush=True)

            for arm in ARMS:
                t1 = time.perf_counter()
                r = train_arm42(arm, seed, noise, rho, train_entries, val_entries, test_entries, device)
                all_results.append(r)
                tag = f"{arm}_{noise}_rho{rho}_s{seed}"
                (RESULT42_DIR / f"stage42_{tag}.json").write_text(
                    json.dumps(r, indent=2, ensure_ascii=False))
                print(f"  {arm:9s} test_acc={r['test']['accuracy']:.4f} "
                      f"macro_f1={r['test']['macro_f1']:.4f} {time.perf_counter()-t1:.1f}s", flush=True)

    summary = {"noise": noise_base, "variants": variants, "n_results": len(all_results)}
    (RESULT42_DIR / f"stage42_summary_{noise_base}.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"=== BATCH {noise_base} DONE: {len(all_results)} runs ===", flush=True)


if __name__ == "__main__":
    main()
