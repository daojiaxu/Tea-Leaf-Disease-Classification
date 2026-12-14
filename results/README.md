# Aggregated result tables

These CSVs are the inputs to the manuscript's tables and figures. They can be checked on a CPU
without retraining or without the dataset.

| File | Produced by | Content |
|---|---|---|
| `subset_summary.csv` | `stage6_b/b1_stratified.py` | test Macro-F1 / accuracy, mean ± SD over 15 runs, per arm × condition × subset |
| `confirmatory_H1.csv` | `stage5_2c/run_final_statistics.py` | planned family H1 (one-sided paired *t*, Holm m = 5) |
| `exploratory_H2.csv` | `stage5_2c/run_final_statistics.py` | exploratory family H2 (two-sided paired *t*, Holm m = 3) |
| `wilcoxon_auxiliary.csv` | `stage5_2c/run_final_statistics.py` | Wilcoxon signed-rank checks (raw *p* only, never corrected) |
| `paired_seed_differences.csv` | `stage5_2c/run_final_statistics.py` | per-seed differences behind each contrast |
| `gate_alpha_summary.csv` | `stage6_b/b1_alpha.py` | mean gate coefficient α by condition and subset |
| `stratified_paired_differences.csv` | `stage6_b/make_tables.py` | paired contrasts on the with-proposal subset |
| `pmm_paired_comparison.csv` | `stage6_b/a1_analysis.py` | descriptive Full − PMM and PMM − Stability contrasts |
| `pmm_per_run.csv` | `stage6_b/a1_analysis.py` | one row per PMM run (seed, condition, test scores, training seconds) |
| `pmm_final_epoch_losses.csv` | `stage6_b/a1_losses.py` | post-hoc final-epoch training / validation cross-entropy |
| `per_class_f1.csv` | baseline analysis in `stage5_2` (not part of this release) | per-class F1 for every arm and condition |
| `parameter_audit.csv` | `stage6_b/make_tables.py` | parameter counts for every head and PMM variant |
| `run_manifest.csv` | recorded by the training pipeline | the 270-record run manifest that the statistics and PMM analyses are computed from (an input, not an output) |

Conventions: percentages are expressed in **percentage points (pp)**; paired intervals are
two-sided 95% *t* intervals; `d_z` is Cohen's *d* for paired differences. PMM contrasts are
**descriptive** — no p-values, and they are not part of either correction family.
