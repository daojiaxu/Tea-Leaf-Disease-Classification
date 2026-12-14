#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Stage 6-B - A1 summary and paired comparison (read-only, runs after training).

Inputs
----
- outputs/stage6_b/results/pmm-res-zero_last_translation_rho{0.3,0.6}_s{seed}.json (30 files)
- reports/stage5_2c/stage5_2c_training_manifest.csv (source of the historical Full / Stability runs)

Outputs
----
- reports/stage6_b/stage6_b_a1_training_results.csv    one row per run (30)
- reports/stage6_b/stage6_b_a1_paired_comparison.csv   three contrasts x two conditions

Reporting convention
----
- Metric: test.macro_f1 at the final epoch.
- Pairing: same seed.
- Reported: mean +- SD, per-seed differences, mean difference, two-sided 95% paired-t interval, d_z, win rate.
- **No p-values**: supplementary descriptive analysis, not pre-registered, not part of the m = 5 H1 family.
"""
from __future__ import annotations

import csv
import json
import math
import statistics as st
import sys
from pathlib import Path

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
REPORT = PROJECT / "reports/stage6_b"
RES = PROJECT / "outputs/stage6_b/results"
SEEDS = [11, 23, 37, 51, 67, 101, 103, 107, 109, 113, 127, 131, 137, 139, 149]
CONDS = [(0.3, "translation_0.3"), (0.6, "translation_0.6")]
TC = 2.144786687  # t(0.975, 14)


def pmm_json(rho, seed):
    return RES / f"pmm-res-zero_last_translation_rho{rho}_s{seed}.json"


def hist_values():
    """Read the historical Full / Stability test.macro_f1 from the manifest, indexed by (arm, rho, seed)."""
    out = {}
    man = PROJECT / "reports/stage5_2c/stage5_2c_training_manifest.csv"
    for r in csv.DictReader(open(man, encoding="utf-8-sig")):
        if r["experiment"] != "A":
            continue
        if r["condition"] not in ("translation_0.3", "translation_0.6"):
            continue
        rho = 0.3 if r["condition"].endswith("0.3") else 0.6
        arm = r["model"].replace("NR-LeaF-", "").lower()
        d = json.loads((PROJECT / r["source"]).read_text(encoding="utf-8"))
        out[(arm, rho, int(r["seed"]))] = float(d["test"]["macro_f1"])
    return out


def collect_training_rows():
    rows = []
    for rho, cond in CONDS:
        for seed in SEEDS:
            f = pmm_json(rho, seed)
            if not f.exists():
                raise FileNotFoundError(f)
            d = json.loads(f.read_text(encoding="utf-8"))
            rows.append(dict(
                condition=cond, noise="translation", rho=rho, seed=seed,
                variant=d["variant"], init=d["init"], epochs=d["epochs"],
                trainable_params=d["params"]["total"],
                test_macro_f1=round(d["test"]["macro_f1"], 6),
                test_accuracy=round(d["test"]["accuracy"], 6),
                val_macro_f1=round(d["val"]["macro_f1"], 6),
                train_seconds=d["train_seconds"], peak_memory_mb=d["peak_memory_mb"],
                checkpoint=f"outputs/stage6_b/checkpoints/pmm-res-zero_last_translation_rho{rho}_s{seed}.pt",
                pred=f"outputs/stage6_b/preds/pmm-res-zero_last_translation_rho{rho}_s{seed}.npz",
            ))
    return rows


def paired(name, x, y):
    """x and y are equal-length lists over the same seeds; return descriptive statistics only."""
    d = [a - b for a, b in zip(x, y)]
    m = st.mean(d); sd = st.stdev(d); se = sd / math.sqrt(len(d))
    return dict(
        comparison=name, n_seeds=len(d),
        mean_a=st.mean(x), sd_a=st.stdev(x),
        mean_b=st.mean(y), sd_b=st.stdev(y),
        mean_diff=m, sd_diff=sd,
        ci_lo=m - TC * se, ci_hi=m + TC * se,
        cohens_dz=(m / sd if sd else float("nan")),
        n_win=sum(1 for v in d if v > 0), win_rate=sum(1 for v in d if v > 0) / len(d),
        per_seed_diffs=";".join(f"{v:+.6f}" for v in d),
        p_value="NOT_COMPUTED",
        note="supplementary descriptive; not part of H1 Holm family",
    )


def main():
    train_rows = collect_training_rows()
    with open(REPORT / "stage6_b_a1_training_results.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(train_rows[0].keys()))
        w.writeheader(); w.writerows(train_rows)
    print(f"training rows = {len(train_rows)}")

    hv = hist_values()
    comps = []
    for rho, cond in CONDS:
        pmm = [next(r["test_macro_f1"] for r in train_rows if r["rho"] == rho and r["seed"] == s) for s in SEEDS]
        full = [hv[("full", rho, s)] for s in SEEDS]
        stab = [hv[("stability", rho, s)] for s in SEEDS]
        comps.append({"condition": cond, **paired("Full_vs_PMM", full, pmm)})
        comps.append({"condition": cond, **paired("PMM_vs_Stability", pmm, stab)})
        comps.append({"condition": cond, **paired("Full_vs_Stability_ref", full, stab)})
    with open(REPORT / "stage6_b_a1_paired_comparison.csv", "w", newline="", encoding="utf-8") as fh:
        cols = ["condition", "comparison", "n_seeds", "mean_a", "sd_a", "mean_b", "sd_b",
                "mean_diff", "sd_diff", "ci_lo", "ci_hi", "cohens_dz", "n_win", "win_rate",
                "per_seed_diffs", "p_value", "note"]
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for c in comps:
            for k in ("mean_a", "sd_a", "mean_b", "sd_b", "mean_diff", "sd_diff",
                      "ci_lo", "ci_hi", "cohens_dz", "win_rate"):
                c[k] = round(c[k], 6)
            w.writerow({k: c[k] for k in cols})
    print(f"comparison rows = {len(comps)}\n")
    for c in comps:
        print(f"  {c['condition']:18s} {c['comparison']:22s} "
              f"Δ={c['mean_diff']*100:+6.2f} pp  CI[{c['ci_lo']*100:+.2f},{c['ci_hi']*100:+.2f}]  "
              f"d_z={c['cohens_dz']:+.2f}  win={c['n_win']}/15")
    return comps


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
