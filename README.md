# Code for "Reliability-Guided Local–Global Feature Aggregation for Tea Leaf Disease Classification with Noisy Automatically Generated Lesion Regions"

Reference implementation and aggregated results for a controlled diagnostic study of
**region-supervised tea leaf classification when the lesion proposals are machine-generated and
their positions are perturbed during training**.

Six aggregation strategies are compared on TeaLeafDiseaseBD (13,085 images, 7 classes) with a
frozen EfficientNetV2-S backbone: a whole-image reference, three region-using ablations, an
image-level gated fusion, and a **parameter-matched non-gated control (PMM)**. Every condition is
trained for 15 paired split–initialisation runs under two translation-noise levels (ρ = 0.3, 0.6).

> **Status.** Code and results accompanying the manuscript (IEEE Access, 2026). The repository
> ships the analysis code, the aggregated result tables and the figure scripts; it does not
> redistribute the dataset, the feature caches or the model checkpoints (see
> [What is not included](#what-is-not-included)).

**Authors.** Jiaxu Dao, Xiaoli Lan, Youbang Su, Zhuoying Li, Hangchao Ma — School of Technology,
Pu'er University, Pu'er 665000, China. Corresponding author: Jiaxu Dao (daojiaxu@peu.edu.cn).

---

## What is in this repository

| Path | Contents |
|---|---|
| `data/` | dataset path resolution (`paths.py`) and the perceptual-hash fingerprint used for grouping (`clean.py`) |
| `stage2_5/` | box-noise simulation (translation, scaling, deletion, false positive, merging), LRE reliability score, dataset audit, first-round split |
| `stage2_6/` | the shared YOLO box loader (`load_boxes`, imported by every later stage) and the five-seed cache |
| `stage3/` | frozen-backbone feature extraction and caching, the six-arm head, training loop |
| `stage4_2/` | ten further seeds at ρ = 0.3 / 0.6 with their own cache |
| `stage4_3/` | gate counterfactual cross-evaluation (clean vs ρ = 0.6 models × two input settings) |
| `stage5_2/` | whole-image baselines (fully fine-tuned ConvNeXt-Tiny and EfficientNetV2-S, frozen backbone + linear head) |
| `stage5_2c/` | the two planned statistical families: H1 (one-sided, Holm m = 5) and H2 (two-sided, Holm m = 3), plus auxiliary Wilcoxon tests |
| `stage6_b/` | parameter-matched non-gated control (PMM): head definition, dry-run checks, training, paired analysis, stratified and gate-coefficient analyses |
| `figure_scripts/` | regenerates Figures 1–7 from the CSVs in `results/` |
| `results/` | aggregated result tables — the numbers that appear in the manuscript |
| `figures/` | final figures (PNG at 300 dpi and vector PDF) |
| `docs/` | `DESIGN.md` (one-page protocol summary) and `REPRODUCE.md` (step-by-step commands) |

---

## Dataset

**TeaLeafDiseaseBD**, version 3 — 13,085 smartphone images of tea leaves in seven image-level
classes, with machine-generated lesion proposals in YOLO format.

- DOI: [10.17632/jcvxm4gh7d.3](https://doi.org/10.17632/jcvxm4gh7d.3) (Mendeley Data), licence CC BY 4.0
- Not redistributed here. Download it and set `TEALEAF_ROOT` (see `data/paths.py`).
- Expected layout: `<root>/Original images/<class name>/*.jpg` plus the released YOLO label files.

Two annotation layers matter when reading this code: the **seven image-level labels** are the
classification target, while the **boxes** are class-agnostic candidate regions (28,734 boxes, all
`class_id=0`; 510 diseased images carry no proposal). The boxes are used only to extract local
crops — no detector is trained.

---

## Environment

| Item | Version used |
|---|---|
| Python | 3.11 |
| PyTorch / torchvision | 2.7.0+cu118 / 0.22.0+cu118 |
| NumPy / SciPy / scikit-learn | 2.2.6 / 1.14.1 / 1.5.1 |
| OpenCV / Pillow / matplotlib | 4.12.0 / 10.4.0 / 3.10.0 |
| GPU | one 24 GB card (RTX 3090 used here) |

```bash
python -m venv .venv && . .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install --extra-index-url https://download.pytorch.org/whl/cu118 -r requirements.txt
```

A CUDA GPU is needed for feature extraction and training. Statistics and figures run on CPU from
the CSVs in `results/`.

---

## Quick start

```bash
# 1. point the code at your copy of the dataset
export TEALEAF_ROOT=/path/to/TeaLeafDiseaseBD        # Windows: set TEALEAF_ROOT=...

# 2. build the perceptual-hash groups and the split for seed 11
python stage2_5/prepare_round1.py --out-dir outputs/tealeafbd_split
```

The full pipeline (feature caching → training → statistics → figures) is documented in
[`docs/REPRODUCE.md`](docs/REPRODUCE.md).

---

## Results

Test Macro-F1, mean ± SD over 15 runs (`results/subset_summary.csv`):

| Arm | Trainable params | Clean | ρ = 0.3 | ρ = 0.6 |
|---|---:|---|---|---|
| Global (no regions) | 329,735 | 0.8850 ± 0.0161 | 0.8850 ± 0.0161 | 0.8850 ± 0.0161 |
| Equal | 329,735 | 0.8962 ± 0.0105 | 0.8697 ± 0.0064 | 0.8521 ± 0.0120 |
| Random | 329,735 | 0.8970 ± 0.0096 | 0.8705 ± 0.0099 | 0.8576 ± 0.0148 |
| Stability | 329,735 | 0.8926 ± 0.0097 | 0.8773 ± 0.0062 | 0.8574 ± 0.0145 |
| Full (gated) | 461,320 | 0.8952 ± 0.0074 | 0.8881 ± 0.0073 | 0.8729 ± 0.0234 |
| **PMM (non-gated, matched)** | 461,319 | — | **0.8966 ± 0.0053** | **0.8867 ± 0.0133** |

Global is unaffected by proposal noise, so its 15 runs are shared by the three proposal
conditions. PMM was trained at the two noise levels only.

What the numbers say:

1. At ρ = 0.3 the gated arm exceeds Equal, Random and Stability by 1.84, 1.76 and 1.08 percentage
   points (pp), with all 15 paired differences positive and all five planned comparisons
   significant after Holm correction.
2. At ρ = 0.6 it stays above those ablations but falls **1.22 pp below** the no-region reference;
   the four original region-using arms all drop below Global.
3. The **parameter-matched non-gated control is numerically higher than the gated model at both
   noise levels** (−0.85 pp and −1.39 pp; the 95% interval excludes zero at ρ = 0.3 only). The
   gains over the smaller ablations therefore cannot be attributed to gating alone: the fusion
   branch carries the extra capacity, and the two branches are not equal in functional class.

### Which file backs which table

| Manuscript | File |
|---|---|
| Table 2 (main results) | `results/subset_summary.csv` |
| Table 3 (H1, m = 5) | `results/confirmatory_H1.csv` |
| Table 4 (H2, m = 3) | `results/exploratory_H2.csv` |
| Table 5 (gate coefficient α) | `results/gate_alpha_summary.csv` |
| Tables 6a/6b (stratified) | `results/subset_summary.csv`, `results/stratified_paired_differences.csv` |
| Table 7 (PMM control) | `results/pmm_paired_comparison.csv` |
| Per-seed values | `results/run_manifest.csv`, `results/pmm_per_run.csv` |
| Per-class F1 | `results/per_class_f1.csv` |
| Parameter audit | `results/parameter_audit.csv` |

### Figures

The files in `figures/` keep the internal working names (`F1`–`F7a`), which are **not** the
manuscript's figure numbers. Mapping:

| Manuscript | File | Script |
|---|---|---|
| Fig. 1 (architecture) | `F2.pdf` / `F2.png` | `figure_scripts/make_fig2_architecture.py` |
| Fig. 2 (translation examples) | `F3.pdf` / `F3.png` | `figure_scripts/make_figures.py` |
| Fig. 3 (six arms) | `F4.pdf` / `F4.png` | `figure_scripts/make_figures.py` |
| Fig. 4 (main results) | `F1.pdf` / `F1.png` | `figure_scripts/make_figures.py` |
| Fig. 5 (paired contrasts) | `F5.pdf` / `F5.png` | `figure_scripts/make_figures.py` |
| Fig. 6 (gate coefficient α) | `F7a.pdf` / `F7a.png` | `figure_scripts/make_figures.py` |
| Fig. 7(a) (per-class F1) | `F6a.pdf` / `F6a.png` | `figure_scripts/make_figures.py` |
| Fig. 7(b) (failure cases) | `F6b.png` | `figure_scripts/make_f6b.py` |

Every panel is drawn from the CSVs in `results/`; the scripts assert the values they read, so a
change in the data cannot silently produce a different figure.

---

## What is not included

| Not shipped | Size | Why | How to regenerate |
|---|---|---|---|
| Raw dataset | ~2 GB | third-party, CC BY 4.0 — download from the DOI above | — |
| Cached backbone features | ~9.7 GB | derived | `python stage3/build_feature_cache.py` |
| Model checkpoints | ~680 MB | derived | the `train_*` entry points |
| Per-image predictions | ~100 MB | derived | written by the same training runs |

Every mean and every interval in the manuscript can be recomputed from `results/` on a CPU, without
retraining. Re-running the full grid (15 seeds × 2 noise levels × 6 arms plus baselines) takes
several hours on one GPU.

---

## Scope and limitations (also stated in the paper)

- **Seeds are split–initialisation pairs.** The group-level train/validation partition is resampled
  and the head re-initialised for each seed; the test split is fixed. Comparisons are therefore
  conditional on a single test set, not independent test populations.
- **Groups are connected components** of a perceptual-hash graph (Hamming ≤ 4, union–find). One
  component (1,276 images, 14.2% of the training split) is a heterogeneous chained cluster that
  lies wholly in training.
- **Fixed budget.** 20 epochs, no early stopping, the final-epoch model evaluated once; per-epoch
  losses were not logged.
- **α is an image-level scalar** in (0, 1) that can only attenuate the pooled local feature. It is
  not a per-region confidence and not a calibrated measure of proposal quality.
- **Class comparability.** 389 of 2,062 test images have no proposal and 323 of those are Healthy,
  so seven-class Macro-F1 (all images) and six-class Macro-F1 (with-proposal subset) are not
  directly comparable.

---

## Citation

```bibtex
@article{dao2026reliability,
  title   = {Reliability-Guided Local--Global Feature Aggregation for Tea Leaf Disease
             Classification with Noisy Automatically Generated Lesion Regions},
  author  = {Dao, Jiaxu and Lan, Xiaoli and Su, Youbang and Li, Zhuoying and Ma, Hangchao},
  journal = {IEEE Access},
  year    = {2026},
  note    = {Code: https://github.com/daojiaxu/A-Controlled-Diagnostic-Study-for-Tea-Leaf-Disease-Classification}
}
```

## Funding

This work was supported in part by the Pu'er University Course Construction Project under Grant
2024YLKCYB016 and in part by the Pu'er University 2025 University-Level Teaching Team Project under
Grant 2025JXTD04.

## Licence

Code: MIT (see `LICENSE`). TeaLeafDiseaseBD is distributed by its own authors under CC BY 4.0 and is
not included here; the figures and tables produced by this code may be reused under CC BY 4.0 with
attribution.

## Contact

Jiaxu Dao — daojiaxu@peu.edu.cn
