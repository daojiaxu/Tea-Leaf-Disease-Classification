#!/usr/bin/env python
"""Stage 5.2-A - batch training of the baselines, with resumable progress.

Usage:
  python stage5_2/train_baseline_batch.py --model convnext_tiny --resume
  python stage5_2/train_baseline_batch.py --model efficientnet_v2_s --freeze_backbone --resume

- 15 seeds by default; --resume skips seeds whose result JSON already exists.
- a failing seed is recorded and the run moves on; failures are never skipped silently.
"""
import argparse
import time

import torch

from train_baseline import train_one_seed, RESULT_DIR

SEEDS = [11, 23, 37, 51, 67, 101, 103, 107, 109, 113, 127, 131, 137, 139, 149]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["convnext_tiny", "efficientnet_v2_s"])
    ap.add_argument("--freeze_backbone", action="store_true")
    ap.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--resume", action="store_true",
                    help="skip seeds whose result JSON already exists (resume)")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tag_base = args.model + ("_frozen" if args.freeze_backbone else "")

    done, skipped, failed = [], [], []
    for seed in args.seeds:
        tag = f"{tag_base}_s{seed}"
        rj = RESULT_DIR / f"{tag}.json"
        if args.resume and rj.exists():
            skipped.append(seed)
            print(f"[SKIP] {tag} already has a result, skipping", flush=True)
            continue
        print(f"[START] {tag} (seed {seed})", flush=True)
        t0 = time.perf_counter()
        try:
            r = train_one_seed(args.model, seed, args.epochs, args.freeze_backbone, device)
            done.append(seed)
            print(f"[OK] {tag} final_mf={r['test_final_epoch']['macro_f1']:.4f} "
                  f"best_mf={r['test_best_val']['macro_f1']:.4f} "
                  f"{time.perf_counter() - t0:.0f}s", flush=True)
        except Exception as e:
            failed.append(seed)
            print(f"[FAIL] {tag}: {type(e).__name__}: {e}", flush=True)

    print(f"=== done={len(done)} skipped={len(skipped)} failed={len(failed)} ===", flush=True)
    if failed:
        print("failed seeds:", failed, flush=True)


if __name__ == "__main__":
    main()
