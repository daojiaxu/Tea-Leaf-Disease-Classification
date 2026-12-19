# Local–Global Feature Fusion for Tea Leaf Disease Classification Under Training-Time Bounding Box Displacement

This repository accompanies a controlled diagnostic study of **region-supervised tea leaf
classification when the boxes used to extract local crops are displaced during training**. Using a
frozen EfficientNetV2-S encoder on TeaLeafDiseaseBD (13,085 images, 7 classes), we compare six
classifiers across 15 paired split–initialisation runs and three training conditions: the original
boxes, a moderate translation (ρ = 0.3), and a large translation (ρ = 0.6). All models are evaluated
on the same fixed test set with the original boxes.

> **Status.** Code and results accompanying the manuscript. The repository ships the analysis and
> training code, the aggregated result tables, and the figure scripts. It does **not** redistribute
> the dataset, the feature caches, the model checkpoints, or per-image predictions (see
> [What is not included](#what-is-not-included)).

**Authors.** Jiaxu Dao, Xiaoli Lan, Youbang Su, Zhuoying Li, Hangchao Ma — School of Technology,
Pu'er University, Pu'er 665000, China. Corresponding author: Jiaxu Dao (daojiaxu@peu.edu.cn).

---

## The six arms

All arms share the same frozen backbone, trainable projection, and seven-class linear classifier;
they differ only in how local crops are pooled and fused with the whole-image feature.

| Arm | Pooling weights | Fusion | Trainable params | Role |
|---|---|---|---:|---|
| Global | --- | `f = g_p` | 329,735 | No-region reference |
| Equal | `q_k ≡ 1` | `f = g_p + f_l` | 329,735 | Naive local aggregation |
| Random | within-image shuffle | `f = g_p + f_l` | 329,735 | Control for score assignment |
| Stability | `q_k` | `f = g_p + f_l` | 329,735 | Reliability weighting without gating |
| Full | `q_k` | `f = g_p + α f_l` | 461,320 | Scalar gate on the pooled local feature |
| PMM | `q_k` | `f = g_p + f_l + h` | 461,319 | Parameter-matched non-gated control |

Here `g_p` is the global (whole-image) feature and `f_l` is the reliability-weighted pooled local
feature. Full adds a scalar gate α (one value per image); PMM adds a vector residual `h` with nearly
the same parameter cost, so that the effect of gating can be separated from the effect of extra
capacity. PMM was trained under displacement only (ρ = 0.3 and 0.6).

---

## Key findings

- **With the original boxes**, all four crop-based arms scored above Global (0.8850). Random led at
  0.8970; Full exceeded Global by 1.01 pp (unadjusted two-sided *p* = 0.060) and won 12/15 pairs.
- **At ρ = 0.3**, Full reached 0.8881 ± 0.0073 and exceeded Equal, Random, and Stability by 1.84,
  1.76, and 1.08 pp (all 15/15 pairs; Holm-adjusted *p* < 0.001). Against Global it gained 0.31 pp
  (95% CI [−0.59, +1.20]; 7/15 wins) — an uncertain difference.
- **At ρ = 0.6**, Full reached 0.8729 ± 0.0234 and fell 1.22 pp below Global (3/15 wins), although
  it remained above the three additive ablations.
- **PMM had the highest mean at both displacements** (0.8966 and 0.8867). Full trailed it by
  0.85 pp at ρ = 0.3 (95% CI [−1.41, −0.30]) and 1.39 pp at ρ = 0.6 (95% CI [−2.89, +0.12]). The
  advantage of Full over the smaller arms therefore cannot be attributed to gating alone.
- **The gate adapts to box quality.** On the 1,673 test images with proposals, the mean gate
  coefficient α fell from 0.9918 (original boxes) to 0.6894 (ρ = 0.3) and 0.5189 (ρ = 0.6).
- **Whole-image context.** Fully fine-tuned ConvNeXt-Tiny and EfficientNetV2-S reached 0.9724 and
  0.9731 Macro-F1; a frozen EfficientNetV2-S with a linear head reached 0.8205. These baselines use
  a different training protocol and are reported separately in the manuscript.

---

## Protocol at a glance

- **Backbone.** Frozen EfficientNetV2-S; the trainable projection and classifier account for
  329,735 parameters.
- **Seeds.** 15 paired split–initialisation runs: 11, 23, 37, 51, 67, 101, 103, 107, 109, 113, 127,
  131, 137, 139, 149. Each seed resamples the group-level train/validation split and re-initialises
  the head; the test split is fixed.
- **Conditions.** Original boxes (clean), translation ρ = 0.3, and translation ρ = 0.6, applied to
  the training boxes only. All models are evaluated with the original test boxes.
- **Training.** 20 epochs, AdamW (learning rate 10⁻³, weight decay 10⁻⁴), batch size 64, unweighted
  cross-entropy. The final checkpoint is evaluated once; there is no early stopping or validation-
  based model selection.
- **Outcome.** Test Macro-F1 (equal-weight average over the seven classes). Paired differences are
  reported in percentage points (pp).

---

## Repository layout

| Path | Contents |
|---|---|
| `data/` | dataset path resolution (`paths.py`) and the perceptual-hash fingerprint used for grouping (`clean.py`) |
| `stage2_5/` | box-noise simulation, LRE reliability score, dataset audit, first-round split |
| `stage2_6/` | shared YOLO box loader and the five-seed cache |
| `stage3/` | frozen-backbone feature extraction and caching, six-arm head, training loop |
| `stage4_2/` | ten further seeds at ρ = 0.3 / 0.6 with their own cache |
| `stage4_3/` | gate counterfactual cross-evaluation (original-box vs ρ = 0.6 models) |
| `stage5_2/` | whole-image baselines: fully fine-tuned ConvNeXt-Tiny and EfficientNetV2-S, and a frozen-backbone linear head |
| `stage5_2c/` | planned statistical families H1 (one-sided, Holm *m* = 5) and H2 (two-sided, Holm *m* = 3), plus auxiliary Wilcoxon tests |
| `stage6_b/` | parameter-matched non-gated control (PMM): head definition, training, paired and stratified analyses, gate-coefficient analysis |
| `results/` | aggregated result tables — the numbers behind every manuscript table and figure (see `results/README.md`) |
| `figures/` | final figures, PNG at 300 dpi and vector PDF |
| `figure_scripts/` | scripts that regenerate all figures from `results/*.csv` |
| `docs/` | `DESIGN.md` (one-page protocol summary) and `REPRODUCE.md` (step-by-step commands) |
| `CITATION.cff`, `LICENSE`, `requirements.txt` | citation metadata, licence, and pinned environment |

---

## Dataset

**TeaLeafDiseaseBD**, version 3 — 13,085 smartphone images of tea leaves in seven image-level
classes (Algal Leaf Spot, Brown Blight, Gray Blight, Healthy, Helopeltis, Red Rust, Red Spider),
with machine-generated lesion proposals in YOLO format.

- **DOI:** [10.17632/jcvxm4gh7d.3](https://doi.org/10.17632/jcvxm4gh7d.3) (Mendeley Data),
  licence CC BY 4.0.
- **Not redistributed here.** Download the dataset and set `TEALEAF_ROOT` (see `data/paths.py`).
- **Expected layout:** `<root>/Original images/<class name>/*.jpg` plus the released YOLO label
  files.

Two annotation layers matter when reading the code: the **seven image-level labels** are the
classification target, whereas the **boxes** are class-agnostic candidate regions (28,734 boxes,
all `class_id=0`; all 1,782 healthy images and 510 further images carry no proposal). Boxes are used
only to extract local crops — no detector is trained.

The split is grouped by exact duplicates (SHA-256) and perceptual-hash connected components
(Hamming ≤ 4, union–find; 11,141 components in total). With seed 11, the split is 8,961 training,
2,062 validation, and 2,062 test images; the test set contains 1,398 groups and is shared by all
runs.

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
python -m venv .venv
source .venv/bin/activate                 # Windows: .venv\Scripts\activate
pip install --extra-index-url https://download.pytorch.org/whl/cu118 -r requirements.txt
```

A CUDA GPU is required for feature extraction and training. All statistics and figures can be run
on a CPU from the CSVs in `results/`, without the dataset or a GPU.

---

## Quick start

```bash
# 1. Point the code at your copy of the dataset
export TEALEAF_ROOT=/path/to/TeaLeafDiseaseBD        # Windows: set TEALEAF_ROOT=...

# 2. Build the perceptual-hash groups and the split for seed 11
python stage2_5/prepare_round1.py --out-dir outputs/tealeafbd_split
```

The full pipeline (feature caching → training → statistics → figures) is documented step by step in
[`docs/REPRODUCE.md`](docs/REPRODUCE.md). Every number in the manuscript can be checked from
`results/` alone on a CPU; retraining is not needed.

---

## Results

Test Macro-F1 (mean ± SD over 15 runs) with the number of paired wins over Global in parentheses
(`results/subset_summary.csv`; this is Table 2 of the manuscript):

| Arm | Trainable params | Original boxes | Translation ρ = 0.3 | Translation ρ = 0.6 |
|---|---:|---|---|---|
| Global (no regions) | 329,735 | 0.8850 ± 0.0161 | 0.8850 ± 0.0161 | 0.8850 ± 0.0161 |
| Equal | 329,735 | 0.8962 ± 0.0105 (11/15) | 0.8697 ± 0.0064 (2/15) | 0.8521 ± 0.0120 (0/15) |
| Random | 329,735 | 0.8970 ± 0.0096 (11/15) | 0.8705 ± 0.0099 (2/15) | 0.8576 ± 0.0148 (0/15) |
| Stability | 329,735 | 0.8926 ± 0.0097 (11/15) | 0.8773 ± 0.0062 (5/15) | 0.8574 ± 0.0145 (0/15) |
| Full (gated) | 461,320 | 0.8952 ± 0.0074 (12/15) | 0.8881 ± 0.0073 (7/15) | 0.8729 ± 0.0234 (3/15) |
| PMM (residual) | 461,319 | --- | 0.8966 ± 0.0053 (11/15) | 0.8867 ± 0.0133 (8/15) |

Global is unaffected by proposal noise, so its 15 runs are shared by the three conditions. PMM was
evaluated under displacement only. "Wins" counts strictly positive paired differences against
Global out of 15 runs.

### Which file backs which item

| Manuscript item | File(s) |
|---|---|
| Table 1 (six arms) | protocol summary; implemented in `stage3/` and `stage6_b/` |
| Table 2 (main results) | `results/subset_summary.csv`; per-seed inputs in `results/run_manifest.csv` |
| Table 3 (directional family H1, Holm *m* = 5) | `results/confirmatory_H1.csv` |
| Table 4 (exploratory family H2, Holm *m* = 3) | `results/exploratory_H2.csv` |
| Table 5 (mean gate coefficient α) | `results/gate_alpha_summary.csv` |
| Tables 6a–6b (stratified by proposal availability) | `results/subset_summary.csv`, `results/stratified_paired_differences.csv` |
| Table 7 (Full vs. PMM, descriptive) | `results/pmm_paired_comparison.csv` |
| Table S1 (auxiliary Wilcoxon signed-rank tests) | `results/wilcoxon_auxiliary.csv` |
| Per-seed scores (Tables S5–S6) | `results/run_manifest.csv`, `results/pmm_per_run.csv` |
| Per-seed paired differences (Tables S9–S10) | `results/paired_seed_differences.csv` |
| Per-class F1 (Fig. 7a) | `results/per_class_f1.csv` |
| Parameter audit | `results/parameter_audit.csv` |
| PMM final-epoch losses | `results/pmm_final_epoch_losses.csv` |

### Figures

Files in `figures/` keep internal working names (`F1`–`F7a`), which are **not** the manuscript's
figure numbers:

| Manuscript figure | File | Script |
|---|---|---|
| Fig. 1 (architecture) | `F2.pdf` / `F2.png` | `figure_scripts/make_fig2_architecture.py` |
| Fig. 2 (box translation examples) | `F3.pdf` / `F3.png` | `figure_scripts/make_figures.py` |
| Fig. 3 (six arms: pooling and fusion design) | `F4.pdf` / `F4.png` | `figure_scripts/make_figures.py` |
| Fig. 4 (test Macro-F1 by training condition) | `F1.pdf` / `F1.png` | `figure_scripts/make_figures.py` |
| Fig. 5 (paired contrasts, H1 and H2) | `F5.pdf` / `F5.png` | `figure_scripts/make_figures.py` |
| Fig. 6 (gate coefficient α) | `F7a.pdf` / `F7a.png` | `figure_scripts/make_figures.py` |
| Fig. 7(a) (class-specific F1) | `F6a.pdf` / `F6a.png` | `figure_scripts/make_figures.py` |
| Fig. 7(b) (failure cases) | `F6b.png` | `figure_scripts/make_f6b.py` |

Every panel is drawn from the CSVs in `results/` plus the split file; the scripts assert the values
they read, so a change in the data cannot silently produce a different figure.

---

## What is not included

| Not shipped | Size | Why | How to regenerate |
|---|---|---|---|
| Raw dataset | ~2 GB | third-party, CC BY 4.0 — download from the DOI above | --- |
| Cached backbone features | ~9.7 GB | derived | `python stage3/build_feature_cache.py --noises translation` |
| Model checkpoints | ~680 MB | derived | the `train_*` entry points |
| Per-image predictions | ~100 MB | derived | written by the same training runs |

---

## Reproducibility notes and limitations

- **Comparisons are conditional on a fixed test set.** Seeds are split–initialisation pairs:
  the group-level partition changes and the head is re-initialised, but the 2,062 test images are
  identical for every run. Training sets overlap across seeds (for example, seeds 11 and 23 share
  6,069 of 7,686 training groups).
- **Grouping side effect.** Perceptual-hash groups are connected components, so transitive links
  produce one heterogeneous component of 1,276 images that lies wholly in training (14.2% of the
  seed-11 training set).
- **Fixed training budget.** 20 epochs, no early stopping, final-epoch model evaluated once;
  per-epoch losses were not logged except for PMM final epochs.
- **The gate is a single scalar per image** in (0, 1) that can only attenuate the pooled local
  feature. It is not a per-region confidence and not a calibrated measure of proposal quality.
- **Class composition changes on the with-proposal subset.** 389 of the 2,062 test images have no
  proposal, including all 323 Healthy images, so seven-class Macro-F1 and six-class Macro-F1 (the
  1,673 images with proposals) are not directly comparable.
- **Not every combination was trained.** PMM has no original-box condition, and no arm pairs the
  gate with uniform or shuffled weights, so the effect of score assignment inside the gated model
  cannot be estimated separately.
- **H1 directions were informed by the first five seeds** (11–67), which remain in the pooled
  analysis; the resulting one-sided tests and their Holm adjustment do not remove this selection
  effect. A two-sided check on the ten subsequent seeds is reported in the manuscript.
- **PMM contrasts are descriptive** and lie outside both corrected test families (H1 and H2).

---

## Citation

```bibtex
@article{dao2026localfusion,
  title   = {Local--Global Feature Fusion for Tea Leaf Disease Classification Under
             Training-Time Bounding Box Displacement},
  author  = {Dao, Jiaxu and Lan, Xiaoli and Su, Youbang and Li, Zhuoying and Ma, Hangchao},
  note    = {Code: https://github.com/daojiaxu/Tea-Leaf-Disease-Classification}
}
```

## Data and code availability

The TeaLeafDiseaseBD dataset is publicly available from Mendeley Data at
doi:10.17632/jcvxm4gh7d.3 under CC BY 4.0. The benchmark splits, training and evaluation code, and
per-seed result files are openly available on GitHub at
<https://github.com/daojiaxu/Tea-Leaf-Disease-Classification>.

## Funding

This work was supported in part by the Pu'er University Course Construction Project under Grant
2024YLKCYB016 and in part by the Pu'er University 2025 University-Level Teaching Team Project under
Grant 2025JXTD04.

## Licence

Code: MIT (see `LICENSE`). TeaLeafDiseaseBD is distributed by its own authors under CC BY 4.0 and
is not included here; the figures and tables produced by this code may be reused under CC BY 4.0
with attribution.

## Contact

Jiaxu Dao — daojiaxu@peu.edu.cn