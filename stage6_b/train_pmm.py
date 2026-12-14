#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Stage 6-B - A1: training/evaluation entry point for the parameter-matched non-gated arm.

Defaults to a dry run. The data pipeline and evaluation helpers of `stage3.train_batch2` are reused, so
  the protocol matches the primary arms except for the fusion: same split, same noise instance,
  validation and test use clean boxes, training uses the perturbed boxes,
  - AdamW(1e-3, 1e-4)、batch 64、20 epoch、CrossEntropy
  - DataLoader generator = seed*1000+3
  no early stopping, and the final-epoch model is evaluated once.

Usage
----
    # smoke test only: shapes, parameter count, forward and backward; no training, no files
    python stage6_b/train_pmm.py --dry-run

    # real training: needs the explicit double switch as a guard against accidental runs
    python stage6_b/train_pmm.py --run --confirm-gpu --variant res --init zero_last \
        --noise translation --rho 0.3 --seed 11

Outputs (with --run only): outputs/stage6_b/{checkpoints,results,preds}
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

import stage3.train_batch2 as T  # noqa: E402
from stage6_b.pmm_head import make_head_pmm, count_params, HeadPMM  # noqa: E402
from stage4_2.common_42 import CACHE42_DIR  # noqa: E402

OLD_SEED_SET = {11, 23, 37, 51, 67}


def _load_caches_pickle():
    import pickle
    return pickle


def load_caches(seed: int, rho: float):
    """Pick the cache as the historical pipeline did: seeds 11-67 use feature_cache and

    seeds 101-149 use feature_cache_stage42. On shared keys the two agree exactly for g and q
    (max|delta| = 0); they differ only in the coverage of r, because the perturbed-box features of
    seeds 101-149 exist only in the stage42 cache. The wrong cache leaves r zero."""
    if seed in OLD_SEED_SET:
        cache = T.FeatureCache(T.CACHE_DIR).load()
        q_cache = T.load_q_cache()
        src = "feature_cache"
    else:
        cache = T.FeatureCache(CACHE42_DIR).load()
        q_cache = T.load_q_cache()
        extra = PROJECT / "outputs/tealeafbd_split" / f"q_cache_stage42_t{int(round(rho * 10)):02d}.pkl"
        if extra.exists():
            q_cache.update(_load_caches_pickle().loads(extra.read_bytes()))
        src = "feature_cache_stage42"
    return cache, q_cache, src


def assert_r_complete(entries, label):
    """Hard assertion: every r of an image with boxes must be non-zero (a miss is zero-filled)."""
    bad = 0
    for e in entries:
        if len(e["boxes"]) == 0:
            continue
        r = e["r"]
        if r.shape[0] != len(e["boxes"]):
            bad += 1
            continue
        bad += int((np.abs(r).sum(1) == 0).sum())
    if bad:
        raise RuntimeError(f"[FATAL] {label}: {bad} rows with missing/zero local features - cache mismatch")
    return True

ALL_SEEDS = [11, 23, 37, 51, 67, 101, 103, 107, 109, 113, 127, 131, 137, 139, 149]
OUT = PROJECT / "outputs/stage6_b"
CK = OUT / "checkpoints"
RES = OUT / "results"
PRED = OUT / "preds"
TAG_PREFIX = "pmm"


def tag_of(variant, init, noise, rho, seed):
    return f"{TAG_PREFIX}-{variant}-{init}_{noise}_rho{rho}_s{seed}"


def train_one(seed: int, noise: str, rho: float, variant: str, init: str, device):
    images, groups, splits = pickle_load_split()
    cache, q_cache, cache_src = load_caches(seed, rho)
    print(f"  cache={cache_src} q_entries={len(q_cache)}", flush=True)

    test_entries = T.build_entries(splits[11]["test"], groups, images, cache, "clean", 0.0, 11, q_cache)
    train_entries = T.build_entries(splits[seed]["train"], groups, images, cache, noise, rho, seed, q_cache)
    val_entries = T.build_entries(splits[seed]["val"], groups, images, cache, "clean", 0.0, seed, q_cache)
    assert_r_complete(train_entries, f"train s{seed} rho{rho}")
    assert_r_complete(val_entries, f"val s{seed} rho{rho}")
    assert_r_complete(test_entries, f"test s{seed} rho{rho}")
    # size assertion matching the historical runs (8961 / 2062 / 2062)
    got = (len(train_entries), len(val_entries), len(test_entries))
    if got != (8961, 2062, 2062):
        raise RuntimeError(f"entry counts differ from the historical runs: {got} != (8961, 2062, 2062)")
    print(f"  train={len(train_entries)} val={len(val_entries)} test={len(test_entries)}", flush=True)

    head = make_head_pmm(seed, variant=variant, init=init, device=device)
    print("  params:", count_params(head), flush=True)
    opt = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=1e-4)
    lossf = nn.CrossEntropyLoss()
    gen = torch.Generator().manual_seed(seed * 1000 + 3)
    loader = torch.utils.data.DataLoader(train_entries, batch_size=64, shuffle=True,
                                         generator=gen, collate_fn=T.collate)
    t0 = time.perf_counter()
    peak = 0
    for ep in range(T.EPOCHS):
        for g, R, q, y in loader:
            g, y = g.to(device), y.to(device)
            R = [r.to(device) for r in R]
            q = [qq.to(device) for qq in q]
            logits, a, gp, fl = head.forward_full(g, R, q)
            loss = lossf(logits, y)
            opt.zero_grad(); loss.backward(); opt.step()
        if device.type == "cuda":
            peak = max(peak, torch.cuda.max_memory_allocated() / 1024 ** 2)
    train_sec = time.perf_counter() - t0

    mv, _, _ = T.evaluate(head, val_entries, "pmm", device)
    mt, logits, yt = T.evaluate(head, test_entries, "pmm", device)

    RES.mkdir(parents=True, exist_ok=True); CK.mkdir(parents=True, exist_ok=True); PRED.mkdir(parents=True, exist_ok=True)
    tag = tag_of(variant, init, noise, rho, seed)
    torch.save(head.state_dict(), CK / f"{tag}.pt")
    np.savez_compressed(PRED / f"{tag}.npz", logits=logits, labels=yt)
    out = dict(arm=f"pmm-{variant}-{init}", variant=variant, init=init, seed=seed,
               noise=noise, rho=rho, epochs=T.EPOCHS, params=count_params(head),
               train_seconds=round(train_sec, 2), peak_memory_mb=round(peak, 2),
               val=mv, test=mt)
    (RES / f"{tag}.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(f"  test macro_f1={mt['macro_f1']:.4f} acc={mt['accuracy']:.4f} ({train_sec:.0f}s)", flush=True)
    return out


def pickle_load_split():
    """Rebuild the 15 seeds exactly as the historical pipeline did.

    stage3/train_batch2.py calls extend_splits (3 -> 5) and
    stage4_2/train_stage42.py then calls extend_splits_more(..., SEEDS42) (5 -> 15); this repeats
    that order so the split content and ordering match."""
    import pickle
    from stage3.build_feature_cache import extend_splits
    from stage4_2.common_42 import extend_splits_more, SEEDS42
    images, groups, splits = pickle.loads(
        (PROJECT / "outputs/tealeafbd_split/split.pkl").read_bytes())
    splits = extend_splits(images, groups, splits)
    splits = extend_splits_more(images, groups, splits, SEEDS42)
    missing = [s for s in ALL_SEEDS if s not in splits]
    if missing:
        raise RuntimeError(f"seeds still missing after rebuilding the split: {missing}")
    return images, groups, splits


def _snapshot():
    out = {}
    for d in (CK, RES, PRED):
        out[str(d)] = {} if not d.exists() else {p.name: p.stat().st_mtime_ns for p in d.iterdir() if p.is_file()}
    return out


def dry_run(variant: str, init: str):
    print("=== DRY RUN: no training, no files written ===")
    before = _snapshot()
    dev = torch.device("cpu")
    # 1) architecture and parameter count
    for v in ("abs", "res"):
        m = make_head_pmm(11, variant=v, init=init, device=dev)
        c = count_params(m)
        print(f"  variant={v:3s} init={init:10s} params={c}")
    gate = T.Head("full").gate
    n_gate = sum(p.numel() for p in gate.parameters())
    m = make_head_pmm(11, variant=variant, init=init, device=dev)
    n_fuse = count_params(m)["fuse"]
    print(f"  gate={n_gate}  fuse={n_fuse}  delta={n_fuse - n_gate:+d}  total={count_params(m)['total']} vs Full=461320")

    # 2) forward shapes, residual identity and absence of alpha
    B, K = 4, 3
    g = torch.randn(B, 1280)
    R = [torch.randn(K, 1280) for _ in range(B)]
    q = [torch.rand(K, dtype=torch.float32) for _ in range(B)]  # K boxes per image
    with torch.no_grad():
        logits, a, gp, fl = m.forward_full(g, R, q)
    print(f"  logits {tuple(logits.shape)}  alpha={a}  gp {tuple(gp.shape)}  fl {tuple(fl.shape)}")
    assert logits.shape == (B, 7) and a is None

    m_res = make_head_pmm(11, variant="res", init="zero_last")
    m_abs = make_head_pmm(11, variant="abs", init="zero_last")
    with torch.no_grad():
        _, _, gp_r, fl_r = m_res.forward_full(g, R, q)
        # zero-initialised last layer -> h = 0, so "res" equals gp+fl and "abs" equals gp
        f_res = gp_r + fl_r
        logits_res, _, _, _ = m_res.forward_full(g, R, q)
        logits_ref = m_res.cls(f_res)
        print("  res start == cls(gp+fl):", torch.allclose(logits_res, logits_ref, atol=1e-6))
        logits_abs, _, _, _ = m_abs.forward_full(g, R, q)
        print("  abs start == cls(gp):   ", torch.allclose(logits_abs, m_abs.cls(gp_r), atol=1e-6))

    # 3) backward runs (two steps on random tensors; no dataset, nothing saved)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-4)
    lossf = nn.CrossEntropyLoss()
    for step in range(2):
        y = torch.randint(0, 7, (B,))
        logits, _, _, _ = m.forward_full(g, R, q)
        loss = lossf(logits, y)
        opt.zero_grad(); loss.backward()
        gnorm = {n: float(p.grad.norm()) for n, p in m.named_parameters() if p.grad is not None}
        opt.step()
        print(f"  step{step} loss={loss.item():.4f}  grad(proj)={gnorm['proj.weight']:.3e} "
              f"grad(fuse.0)={gnorm['fuse.0.weight']:.3e} grad(fuse.2)={gnorm['fuse.2.weight']:.3e}")
    # 4) confirm that no file was created or modified (before/after snapshot)
    after = _snapshot()
    changed = [k for k in before if before[k] != after[k]]
    print("  files in the output directories: " + ", ".join(f"{Path(k).name}={len(v)}" for k, v in after.items()))
    print("  created or modified in this run:", "none" if not changed else changed)
    return not changed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--confirm-gpu", action="store_true")
    ap.add_argument("--variant", default="res", choices=["abs", "res"])
    ap.add_argument("--init", default="zero_last", choices=["zero_last", "default"])
    ap.add_argument("--noise", default="translation")
    ap.add_argument("--rho", type=float, default=0.3)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--all", action="store_true", help="run the full 2 conditions x 15 seeds grid (with --run only)")
    ap.add_argument("--seeds", default="", help="comma-separated seed list overriding the default set (for resuming)")
    ap.add_argument("--seeds-all", action="store_true",
                    help="only extend the seed set to 15; conditions still come from --noise/--rho")
    args = ap.parse_args()

    if args.run:
        if not args.confirm_gpu:
            print("[STOP] training requires the explicit --confirm-gpu switch.")
            return 2
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if args.seeds:
            seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
        elif args.all or args.seeds_all:
            seeds = list(ALL_SEEDS)
        else:
            seeds = list(T.SEEDS)
        conds = [(args.noise, args.rho)] if not args.all else [("translation", 0.3), ("translation", 0.6)]
        print(f"[PLAN] variant={args.variant} init={args.init} conds={conds} n_seeds={len(seeds)} "
              f"total_runs={len(conds) * len(seeds)}", flush=True)
        for noise, rho in conds:
            for s in seeds:
                print(f"=== {noise} rho={rho} seed={s} ===", flush=True)
                train_one(s, noise, rho, args.variant, args.init, dev)
        return 0

    ok = dry_run(args.variant, args.init)
    print("DRY-RUN:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
