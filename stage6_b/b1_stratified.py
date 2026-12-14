#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Stage 6-B - B1: stratified analysis of the with-proposal and without-proposal test subsets (CPU, read-only).

Depends only on the stored predictions `outputs/tealeafbd_split/{stage3,stage42}_preds/*.npz`
(fields logits and labels); **no model is loaded, no inference and no training**.

Outputs (written to reports/stage6_b/):
  - stage6_b_stratified_metrics.csv   metrics per run and subset
  - stage6_b_classwise_f1.csv         F1 and support per run, subset and class
  - stage6_b_subset_summary.csv       mean +- SD over the 15 seeds

Reporting rules (stated in the paper):
  - all 2,062 test images: seven-class Macro-F1 (the standard metric)
  - with-proposal subset (1,673): **no Healthy image**, so Macro-F1 covers six disease classes
  - without-proposal subset (389): all seven classes occur but six have n <= 20, so Macro-F1 is unstable;
"""
from __future__ import annotations

import csv
import json
import pickle
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, f1_score

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from stage2_6.prepare_stage26 import load_boxes  # noqa: E402

REPORT = PROJECT / "reports/stage6_b"
ARMS = ["global", "equal", "random", "stability", "full"]
CONDS = [("clean", "0.0"), ("translation", "0.3"), ("translation", "0.6")]
SEEDS_OLD = [11, 23, 37, 51, 67]
SEEDS_ALL = [11, 23, 37, 51, 67, 101, 103, 107, 109, 113, 127, 131, 137, 139, 149]
CLASSES = ["Algal", "Brown", "Gray", "Healthy", "Helopelties", "Red Rust", "Red Spider"]


def pred_path(arm, noise, rho, seed):
    base = "stage3_preds" if seed in SEEDS_OLD else "stage42_preds"
    return PROJECT / "outputs/tealeafbd_split" / base / f"{arm}_{noise}_rho{rho}_s{seed}.npz"


def test_order():
    images, groups, splits = pickle.loads(
        (PROJECT / "outputs/tealeafbd_split/split.pkl").read_bytes())
    idx = [i for g in splits[11]["test"] for i in groups[g]]
    cids = np.array([images[i]["cid"] for i in idx], dtype=np.int64)
    has_box = np.array([len(load_boxes(images[i]["path"])) > 0 for i in idx], dtype=bool)
    return idx, cids, has_box


def macro_f1(y, p, classes):
    return float(f1_score(y, p, average="macro", labels=classes, zero_division=0))


def analyse(cids, has_box):
    rows, classwise = [], []
    for noise, rho in CONDS:
        for seed in SEEDS_ALL:
            for arm in ARMS:
                f = pred_path(arm, noise, rho, seed)
                if not f.exists():
                    raise FileNotFoundError(f)
                d = np.load(f)
                logits, labels = d["logits"], d["labels"]
                if not np.array_equal(labels, cids):
                    raise RuntimeError(f"label order does not match the test order: {f.name}")
                pred = logits.argmax(1)
                for subset, mask in (("all", np.ones_like(has_box)),
                                     ("box", has_box),
                                     ("nobox", ~has_box)):
                    y, p = labels[mask], pred[mask]
                    present = sorted(set(y.tolist()))
                    rows.append(dict(
                        noise=noise, rho=rho, seed=seed, arm=arm, subset=subset,
                        n=int(mask.sum()), accuracy=accuracy_score(y, p),
                        macro_f1_present=macro_f1(y, p, present) if len(present) > 1 else float("nan"),
                        n_classes_present=len(present),
                        classes_present="|".join(CLASSES[c] for c in present),
                        macro_f1_7class=macro_f1(y, p, list(range(7))),
                    ))
                    for ci in present:
                        y_bin = (y == ci).astype(int)
                        p_bin = (p == ci).astype(int)
                        classwise.append(dict(
                            noise=noise, rho=rho, seed=seed, arm=arm, subset=subset,
                            class_name=CLASSES[ci], support=int(y_bin.sum()),
                            f1=float(f1_score(y_bin, p_bin, zero_division=0)),
                            accuracy=float((y_bin == p_bin).mean()),
                        ))
    return rows, classwise


def summarise(rows):
    out = []
    keys = sorted({(r["noise"], r["rho"], r["arm"], r["subset"]) for r in rows})
    for noise, rho, arm, subset in keys:
        sel = [r for r in rows if (r["noise"], r["rho"], r["arm"], r["subset"]) == (noise, rho, arm, subset)]
        for metric in ("accuracy", "macro_f1_present", "macro_f1_7class"):
            v = np.array([r[metric] for r in sel], dtype=float)
            v = v[~np.isnan(v)]
            out.append(dict(noise=noise, rho=rho, arm=arm, subset=subset, metric=metric,
                            n_seeds=len(v), mean=float(v.mean()),
                            sd=float(v.std(ddof=1)) if len(v) > 1 else 0.0,
                            n_images=sel[0]["n"]))
    return out


def main():
    REPORT.mkdir(parents=True, exist_ok=True)
    _, cids, has_box = test_order()
    print(f"test={len(cids)}  box={int(has_box.sum())}  nobox={int((~has_box).sum())}")
    rows, classwise = analyse(cids, has_box)
    with open(REPORT / "stage6_b_stratified_metrics.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    with open(REPORT / "stage6_b_classwise_f1.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(classwise[0].keys()))
        w.writeheader(); w.writerows(classwise)
    summ = summarise(rows)
    with open(REPORT / "stage6_b_subset_summary.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(summ[0].keys()))
        w.writeheader(); w.writerows(summ)
    print(f"rows={len(rows)} classwise={len(classwise)} summary={len(summ)}")
    # console summary
    for noise, rho in CONDS:
        print(f"\n[{noise} rho={rho}]  accuracy (mean over 15 seeds)")
        for subset in ("all", "box", "nobox"):
            line = f"  {subset:6s}"
            for arm in ARMS:
                s = [x for x in summ if x["noise"] == noise and x["rho"] == rho
                     and x["arm"] == arm and x["subset"] == subset and x["metric"] == "accuracy"][0]
                line += f" {arm[:4]}={s['mean']:.4f}"
            print(line)


if __name__ == "__main__":
    main()
