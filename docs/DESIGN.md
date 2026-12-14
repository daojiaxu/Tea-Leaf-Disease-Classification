# Design summary

A one-page reference for what the code does and why. For the full rationale see the manuscript.

## Pipeline

```
TeaLeafDiseaseBD (13,085 images, 7 classes, machine-generated boxes)
        │
        ├─ stage2_5/prepare_round1.py    perceptual-hash groups → group-level split per seed
        │                                (SHA-256 + pHash Hamming ≤ 4, union–find components)
        ├─ stage3/build_feature_cache.py  frozen EfficientNetV2-S, one pass:
        │                                g (whole image, 1280-d) + r_k (per box crop, 1280-d)
        ├─ stage3/train_batch2.py         head training for the five primary arms
        ├─ stage5_2/train_baseline.py     fully fine-tuned / frozen baselines (B1, B2)
        ├─ stage6_b/train_pmm.py          parameter-matched non-gated control (PMM)
        ├─ stage5_2c/run_final_statistics.py   H1 (m = 5, one-sided), H2 (m = 3, two-sided), Wilcoxon
        └─ stage6_b/{a1_analysis,b1_stratified,b1_alpha}.py   control comparison, stratification, gate analysis
```

## The six arms

All arms share the frozen backbone, the cached features, the same perturbed proposals, the same
`proj`/`cls` initialisation and the same schedule. Only the pooling weights and the fusion differ.

| Arm | Pooling | Fusion | Trainable params |
|---|---|---|---:|
| Global | — | `f = g_p` | 329,735 |
| Equal | `q_k ≡ 1` | `f = g_p + f_l` | 329,735 |
| Random | `q` permuted within image | `f = g_p + f_l` | 329,735 |
| Stability | `q_k` | `f = g_p + f_l` | 329,735 |
| Full | `q_k` | `f = g_p + α f_l`, `α = σ(MLP([g_p; f_l])) ∈ (0,1)` | 461,320 |
| PMM | `q_k` | `f = g_p + f_l + h`, `h = W₂ReLU(W₁[g_p; f_l]) + b₂` | 461,319 |

`proj` is 327,936 parameters and `cls` 1,799 (329,735). The gate is 131,585; the PMM branch is
87,552 + 43,776 + 256 = 131,584. PMM's intermediate width (171) was chosen **only** to match the
gate's parameter count.

## Reliability score

`q_k = 0.5 s_k + 0.5 c_k`, both computed from pixels inside box *k*, no labels:

- `s_k`: mean lesion coverage over nine HSV masks (hue ≤ {30, 35, 40} × kernel {3, 5, 7}).
- `c_k`: cosine similarity of a 514-d descriptor between two photometric views of the same image.

`q` is a **proxy**: it is not calibrated against any true lesion overlap, and its colour term uses
the same HSV family that produced the dataset's boxes, so it is not independent of the
proposal-generation process.

## Noise model

Training proposals only; validation and test proposals are never perturbed.

```
c_x ← clip(c_x + ρ·u₁, 0, 1),  c_y ← clip(c_y + ρ·u₂, 0, 1),  u₁, u₂ ~ U(−1, 1)
```

Box size is unchanged; ρ is in units of the image dimension. ρ = 0.3 ≈ 15% mean displacement,
ρ = 0.6 ≈ 30%. Noise is deterministic per (seed, type, ρ), so all arms in a cell see identical
proposals.

## Statistics

Two pre-registered families, reported separately and never pooled:

- **H1** (confirmatory): five directional contrasts, one-sided paired t, Holm m = 5.
- **H2** (exploratory): three contrasts at ρ = 0.3, two-sided paired t, Holm m = 3.
- **Wilcoxon** signed-rank for all eight comparisons — auxiliary only, never corrected, never used
  to overturn a decision.

The PMM comparison, the stratified analysis and the gate cross-evaluation are **descriptive**: no
p-values, no family membership. Effect sizes are Cohen's d_z with 95% paired-t intervals.

## Design caveats (also stated in the manuscript)

1. One dataset, one frozen backbone, one noise family (translation).
2. Seeds are split–initialisation pairs; the test set is shared. Comparisons are conditional on it.
3. Groups are connected components of a near-duplicate graph, so one component can chain many
   images together (1,276 images in the largest, wholly inside training).
4. Fixed 20-epoch budget, no early stopping; per-epoch losses were not logged.
5. Parameter matching equalises parameter count, not functional expressiveness.
6. 389 of 2,062 test images carry no proposal (323 of them Healthy), so seven-class and six-class
   Macro-F1 are not comparable.
