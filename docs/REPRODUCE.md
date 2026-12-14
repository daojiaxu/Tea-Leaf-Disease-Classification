# Reproducing the study

End-to-end commands. Run everything from the repository root; modules are imported as
`stage3.x`, `stage6_b.x`, so the root must be the working directory (or on `PYTHONPATH`).

Notation: `$PY` is your interpreter (`python`, or a conda env path on Windows).

---

## 0. Dataset

Download TeaLeafDiseaseBD (doi:10.17632/jcvxm4gh7d.3, version 3), then either place it at
`./data/TeaLeafDiseaseBD` or point the environment variable at it:

```bash
export TEALEAF_ROOT=/path/to/TeaLeafDiseaseBD     # Windows: set TEALEAF_ROOT=...
```

The layout expected by `data/paths.py` is `<root>/Original images/<class name>/*.jpg` plus the YOLO
label files as distributed.

---

## 1. Groups and splits (CPU)

```bash
$PY stage2_5/prepare_round1.py --out-dir outputs/tealeafbd_split
```

Produces `outputs/tealeafbd_split/split.pkl` (groups, splits, per-image pHash). Seed 11 gives
8,961 / 2,062 / 2,062 images for train / val / test. The 15-seed extension is applied automatically
when the later stages ask for a seed (see `stage3/feature_cache.pickle_load_split`).

---

## 2. Feature cache (GPU, one pass)

```bash
$PY stage3/build_feature_cache.py --noises translation
```

Caches, per image: the 1,280-d global feature and one 1,280-d feature per unique box crop.
This is the expensive step (~9.7 GB on disk for the full grid). The cache is deterministic given
the frozen ImageNet weights, so it only has to be built once.

---

## 3. Train the five primary arms (GPU)

```bash
# translation noise at both levels, one call per arm per seed
$PY stage3/train_batch2.py --noise translation_0.3
$PY stage3/train_batch2.py --noise translation_0.6
```

The five arms are trained together inside each call (they share the cache and the proposals).
Repeat for every seed in `11 23 37 51 67 101 103 107 109 113 127 131 137 139 149`.
Measured runtime of a head training run is under a minute on an RTX 3090 (see the
`train_seconds` column in `results/pmm_per_run.csv` for the control arms).

---

## 4. Baselines (GPU)

```bash
$PY stage5_2/train_baseline.py --model convnext_tiny  --seed 11     # B1 path, fully fine-tuned
$PY stage5_2/train_baseline.py --model efficientnet_v2_s --seed 11  # all parameters trained
$PY stage5_2/train_baseline.py --model efficientnet_v2_s --freeze_backbone --seed 11   # B2
```

---

## 5. Parameter-matched control (GPU)

```bash
$PY stage6_b/train_pmm.py --run --confirm-gpu \
    --variant res --init zero_last --noise translation --rho 0.3 --seeds-all
$PY stage6_b/train_pmm.py --run --confirm-gpu \
    --variant res --init zero_last --noise translation --rho 0.6 --seeds-all
```

PMM is trained at ρ = 0.3 and ρ = 0.6 only (the gate is inactive with clean proposals).

---

## 6. Statistics (CPU)

```bash
# H1 / H2 / Wilcoxon from the run manifest (refuses to run without --run-final)
$PY stage5_2c/run_final_statistics.py --run-final

# parameter-matched control: paired comparison + contribution decomposition
$PY stage6_b/a1_analysis.py

# stratification by proposal availability, and gate behaviour
$PY stage6_b/b1_stratified.py
$PY stage6_b/b1_alpha.py
```

These write the CSVs shipped in `results/` (same schema, same rounding).

---

## 7. Figures (CPU)

```bash
$PY figure_scripts/make_figures.py            # files F1, F3, F4, F5, F6a, F7a
$PY figure_scripts/make_fig2_architecture.py  # file F2
$PY figure_scripts/make_f6b.py                # file F6b (failure cases)
```

File names keep the internal working names and are **not** the manuscript figure numbers;
Fig. 1–7 map to `F2, F3, F4, F1, F5, F7a, F6a+F6b` respectively (see the table in `README.md`).

All figures are produced from `results/*.csv` plus `outputs/tealeafbd_split/split.pkl`; the plotting
scripts assert that the numbers they read match the manuscript's values, so a data change cannot
silently produce a different figure.

---

## 8. Verify without retraining

The aggregated tables in `results/` are sufficient to check every number in the manuscript:

| Manuscript item | File |
|---|---|
| Table 2 (main results) | `results/subset_summary.csv` |
| Table 3 (H1) | `results/confirmatory_H1.csv` |
| Table 4 (H2) | `results/exploratory_H2.csv` |
| Table 5 (gate α) | `results/gate_alpha_summary.csv` |
| Table 6a/6b (stratified) | `results/subset_summary.csv`, `results/stratified_paired_differences.csv` |
| Table 7 (PMM control) | `results/pmm_paired_comparison.csv` |
| Per-seed values | `results/run_manifest.csv`, `results/pmm_per_run.csv` |
| Per-class F1 | `results/per_class_f1.csv` |

## Hardware / time

A single 24 GB GPU is enough for everything. Feature caching dominates wall-clock; head training is
seconds per arm. Statistics and figures run on CPU in seconds to a minute.
