#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Stage 6-B - build the parameter audit, seed manifest and paired-difference tables.

Read-only: reads the historical manifest, the checkpoint inventory and the B1 stratified metrics.
No training; no historical file is modified.
"""
from __future__ import annotations

import csv
import math
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

import torch

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

import stage3.train_batch2 as T  # noqa: E402
from stage6_b.pmm_head import make_head_pmm, count_params  # noqa: E402

REPORT = PROJECT / "reports/stage6_b"
SEEDS = [11, 23, 37, 51, 67, 101, 103, 107, 109, 113, 127, 131, 137, 139, 149]
OLD = {11, 23, 37, 51, 67}
CONDS = [("clean", "0.0", "clean"), ("translation", "0.3", "translation_0.3"),
         ("translation", "0.6", "translation_0.6")]


def param_audit():
    rows = []
    for arm in ("global", "equal", "random", "stability", "full"):
        h = T.Head(arm)
        c = dict(total=sum(p.numel() for p in h.parameters() if p.requires_grad),
                 proj=sum(p.numel() for p in h.proj.parameters()),
                 cls=sum(p.numel() for p in h.cls.parameters()),
                 gate=sum(p.numel() for p in h.gate.parameters()) if h.gate is not None else 0)
        rows.append(dict(arm=f"NR-LeaF-{arm.capitalize()}", role="existing", variant="",
                         init="", proj=c["proj"], cls=c["cls"], fuse_or_gate=c["gate"],
                         total=c["total"], delta_vs_nogate=c["total"] - 329_735,
                         delta_pct=(c["total"] - 329_735) / 329_735 * 100,
                         matched_to_full=c["total"] == 461_320))
    for variant in ("res", "abs"):
        for init in ("zero_last", "default"):
            m = make_head_pmm(11, variant=variant, init=init)
            c = count_params(m)
            rows.append(dict(arm=f"PMM-{variant}-{init}", role="stage6_b_new", variant=variant,
                             init=init, proj=c["proj"], cls=c["cls"], fuse_or_gate=c["fuse"],
                             total=c["total"], delta_vs_nogate=c["total"] - 329_735,
                             delta_pct=(c["total"] - 329_735) / 329_735 * 100,
                             matched_to_full=abs(c["total"] - 461_320) <= 1))
    with open(REPORT / "stage6_b_parameter_audit.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows:
            r["delta_pct"] = round(r["delta_pct"], 4)
            w.writerow(r)
    return rows


def seed_manifest():
    rows = []
    for noise, rho, cond in CONDS:
        for seed in SEEDS:
            base = "stage3" if seed in OLD else "stage42"
            for arm in ("full", "stability", "global"):
                p = PROJECT / "outputs" / ("checkpoints/stage3" if seed in OLD else "checkpoints/stage42")
                ck = p / f"{arm}_{noise}_rho{rho}_s{seed}.pt"
                rows.append(dict(
                    stage="existing", arm=f"NR-LeaF-{arm.capitalize()}", condition=cond,
                    noise=noise, rho=rho, seed=seed, paired_group=f"{cond}_s{seed}",
                    pipeline=base, checkpoint_exists=int(ck.exists()),
                    params=329_735 if arm != "full" else 461_320, status="available"))
            for variant in ("res", "abs"):
                rows.append(dict(
                    stage="stage6_b", arm=f"PMM-{variant}-zero_last", condition=cond,
                    noise=noise, rho=rho, seed=seed, paired_group=f"{cond}_s{seed}",
                    pipeline="stage6_b(to-be-trained)", checkpoint_exists=0,
                    params=461_319, status="PLANNED (needs GPU approval)"))
    with open(REPORT / "stage6_b_seed_manifest.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    return rows


def paired_differences():
    """Descriptive B1 paired differences (Full - Stability, Full - Global) on all / box / no-box subsets.

    Descriptive only: mean, 95% paired-t interval, d_z and win rate; **no p-values** (B1 is post hoc, no new inference).
    """
    met = list(csv.DictReader(open(REPORT / "stage6_b_stratified_metrics.csv", encoding="utf-8")))
    idx = defaultdict(dict)
    for r in met:
        idx[(r["noise"], r["rho"], r["subset"], r["arm"])][int(r["seed"])] = float(r["macro_f1_present"])
    tcrit = 2.144786687  # t(0.975, 14)
    out = []
    for noise, rho, cond in CONDS:
        for subset in ("all", "box", "nobox"):
            for a, b in (("full", "stability"), ("full", "global"), ("stability", "global")):
                va = idx[(noise, rho, subset, a)]
                vb = idx[(noise, rho, subset, b)]
                d = [va[s] - vb[s] for s in SEEDS]
                m = st.mean(d); sd = st.stdev(d); se = sd / math.sqrt(len(d))
                out.append(dict(
                    analysis="B1_posthoc_descriptive", condition=cond, subset=subset,
                    comparison=f"{a}_minus_{b}", n_seeds=len(d),
                    mean_diff=m, sd_diff=sd, ci_lo=m - tcrit * se, ci_hi=m + tcrit * se,
                    cohens_dz=(m / sd if sd > 0 else float("nan")),
                    n_win=sum(1 for x in d if x > 0),
                    win_rate=sum(1 for x in d if x > 0) / len(d),
                    p_value="NOT_COMPUTED", note="post-hoc stratified; descriptive only"))
    with open(REPORT / "stage6_b_paired_differences.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0].keys()))
        w.writeheader()
        for r in out:
            for k in ("mean_diff", "sd_diff", "ci_lo", "ci_hi", "cohens_dz", "win_rate"):
                r[k] = round(r[k], 6)
            w.writerow(r)
    return out


if __name__ == "__main__":
    REPORT.mkdir(parents=True, exist_ok=True)
    p = param_audit(); print("parameter_audit rows:", len(p))
    s = seed_manifest(); print("seed_manifest rows:", len(s))
    d = paired_differences(); print("paired_differences rows:", len(d))
    for r in p:
        print(f"  {r['arm']:22s} total={r['total']:>7,} Δ={r['delta_vs_nogate']:>+7,} "
              f"({r['delta_pct']:+.3f}%) matched={r['matched_to_full']}")
