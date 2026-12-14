#!/usr/bin/env python
"""Stage 4.3 - gate counterfactual (reuses existing checkpoints; no training).

Four input cells x five seeds:
  C->C: clean-trained model, clean test boxes
  T->C: translation-trained model, clean test boxes
  C->T: clean-trained model, perturbed boxes sampled from training
  T->T: translation-trained model, the same perturbed boxes

Measured: alpha and q distributions, global and local norms, accuracy and per-class alpha.
Goal: separate the training-state effect from the input-perturbation effect, consistently across seeds.

Outputs: reports/stage4_3/stage4_3_gate_counterfactual_results.md and the matrix JSON.on
"""
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

import stage3.train_batch2 as T  # noqa: E402
from stage4_2.common_42 import extend_splits_more  # noqa: E402

CKPT_DIR = PROJECT / "outputs/checkpoints/stage3"
REPORT_DIR = PROJECT / "reports/stage4_3"
CLASSES = ["Algal", "Brown", "Gray", "Healthy", "Helopelties", "Red Rust", "Red Spider"]
SEEDS = [11, 23, 37, 51, 67]


def collect(head, entries, device):
    """Forward pass collecting alpha, mean q, global and local norms, predictions and labels."""
    head.eval()
    alphas, qmeans, gnorms, lnorms, preds, labels = [], [], [], [], [], []
    with torch.no_grad():
        for g, R, q, y in DataLoader(entries, batch_size=256, collate_fn=T.collate):
            g = g.to(device)
            R = [r.to(device) for r in R]
            q = [qq.to(device) for qq in q]
            logits, a, gp, fl = head.forward_full(g, R, q)
            alphas.extend(a.cpu().tolist())
            qmeans.extend([float(qq.mean().item()) for qq in q])
            gnorms.extend([float(x.detach().norm().item()) for x in gp])
            lnorms.extend([float(x.detach().norm().item()) for x in fl])
            preds.extend(logits.argmax(1).cpu().tolist())
            labels.extend(y.tolist())
    return (np.asarray(alphas), np.asarray(qmeans), np.asarray(gnorms),
            np.asarray(lnorms), np.asarray(preds), np.asarray(labels))


def per_class_alpha(alphas, labels):
    out = {}
    for ci, cls in enumerate(CLASSES):
        m = labels == ci
        if m.sum() > 0:
            out[cls] = round(float(alphas[m].mean()), 4)
    return out


def summarize(alphas, qmeans, gnorms, lnorms, preds, labels):
    from sklearn.metrics import accuracy_score, f1_score
    return dict(
        alpha_mean=round(float(alphas.mean()), 4),
        alpha_std=round(float(alphas.std()), 4),
        alpha_p10=round(float(np.percentile(alphas, 10)), 4),
        alpha_p50=round(float(np.percentile(alphas, 50)), 4),
        alpha_p90=round(float(np.percentile(alphas, 90)), 4),
        q_mean=round(float(qmeans.mean()), 4),
        global_norm=round(float(gnorms.mean()), 4),
        local_norm=round(float(lnorms.mean()), 4),
        accuracy=round(float(accuracy_score(labels, preds)), 4),
        macro_f1=round(float(f1_score(labels, preds, average="macro", zero_division=0)), 4),
        per_class_alpha=per_class_alpha(alphas, labels),
    )


def main():
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    images, groups, splits = pickle.loads(T.SPLIT_PKL.read_bytes())
    splits = extend_splits_more(images, groups, splits, [])  # no new seeds here; just make sure the five seeds exist
    cache = T.FeatureCache(T.CACHE_DIR).load()
    q_cache = T.load_q_cache()

    # clean test boxes, shared by every seed
    test_entries = T.build_entries(splits[11]["test"], groups, images, cache, "clean", 0.0, 11, q_cache)
    print(f"test entries={len(test_entries)}")

    # perturbed boxes sampled from the seed-11 training split (500 images)
    train_flat = [i for gk in splits[11]["train"] for i in groups[gk]]
    rng_samp = np.random.default_rng(0)
    sample_idx = rng_samp.choice(len(train_flat), size=500, replace=False)
    noise_entries_full = T.build_entries(splits[11]["train"], groups, images, cache,
                                         "translation", 0.6, 11, q_cache)
    noise_entries = [noise_entries_full[i] for i in sample_idx]
    print(f"noise entries={len(noise_entries)}")

    matrix = {}
    for seed in SEEDS:
        ck_c = CKPT_DIR / f"full_clean_rho0.0_s{seed}.pt"
        ck_t = CKPT_DIR / f"full_translation_rho0.6_s{seed}.pt"
        if not (ck_c.exists() and ck_t.exists()):
            print(f"  [WARN] checkpoint for seed {seed} is missing, skipping")
            continue
        head_c = T.Head("full").to(device)
        head_c.load_state_dict(torch.load(ck_c, map_location=device))
        head_c.eval()
        head_t = T.Head("full").to(device)
        head_t.load_state_dict(torch.load(ck_t, map_location=device))
        head_t.eval()

        # the four cells
        matrix[seed] = {}
        for name, head, entries in [("C_to_C", head_c, test_entries),
                                    ("T_to_C", head_t, test_entries),
                                    ("C_to_T", head_c, noise_entries),
                                    ("T_to_T", head_t, noise_entries)]:
            a, q, gn, ln, preds, labels = collect(head, entries, device)
            matrix[seed][name] = summarize(a, q, gn, ln, preds, labels)
        print(f"seed {seed} done")

    (REPORT_DIR / "stage4_3_counterfactual_matrix.json").write_text(
        json.dumps(matrix, indent=2, ensure_ascii=False))

    # report
    L = ["# Stage 4.3 - gate counterfactual results\n"]
    L.append("> Existing checkpoints (five seeds); the four input cells separate training state from input perturbation.\n")
    L.append("\n## 1. Key metrics (mean over five seeds)\n")
    L.append("| Cell | alpha_mean | alpha_P10 | q_mean | Global norm | Local norm | Acc | Macro-F1 |")
    L.append("|---|---|---|---|---|---|---|---|")
    for name in ["C_to_C", "T_to_C", "C_to_T", "T_to_T"]:
        rows = [matrix[s][name] for s in matrix]
        def m(key):
            return round(float(np.mean([r[key] for r in rows])), 4)
        L.append(f"| {name} | {m('alpha_mean')} | {m('alpha_p10')} | {m('q_mean')} | "
                 f"{m('global_norm')} | {m('local_norm')} | {m('accuracy')} | {m('macro_f1')} |")

    L.append("\n## 2. Training state versus input perturbation\n")
    L.append("- If alpha follows the model: C_to_C ~ C_to_T and T_to_C ~ T_to_T, but C_to_C != T_to_C.")
    L.append("- If alpha follows the input: C_to_C ~ T_to_C and C_to_T ~ T_to_T, but C_to_C != C_to_T.")

    L.append("\n## 3. Per-class alpha (mean over five seeds, cell T_to_C)\n")
    L.append("| Class | alpha, clean model | alpha, translation model |")
    L.append("|---|---|---|")
    for cls in CLASSES:
        cc = np.mean([matrix[s]["C_to_C"]["per_class_alpha"].get(cls, float("nan")) for s in matrix])
        tc = np.mean([matrix[s]["T_to_C"]["per_class_alpha"].get(cls, float("nan")) for s in matrix])
        L.append(f"| {cls} | {cc:.4f} | {tc:.4f} |")

    L.append("\n## 4. Consistency across seeds\n")
    L.append("| Seed | C_to_C alpha | T_to_C alpha | C_to_T alpha | T_to_T alpha |")
    L.append("|---|---|---|---|---|")
    for s in sorted(matrix):
        L.append(f"| {s} | {matrix[s]['C_to_C']['alpha_mean']} | {matrix[s]['T_to_C']['alpha_mean']} | "
                 f"{matrix[s]['C_to_T']['alpha_mean']} | {matrix[s]['T_to_T']['alpha_mean']} |")

    (REPORT_DIR / "stage4_3_gate_counterfactual_results.md").write_text("\n".join(L), encoding="utf-8")

    print("\n=== alpha_mean by cell (mean over five seeds) ===")
    for name in ["C_to_C", "T_to_C", "C_to_T", "T_to_T"]:
        rows = [matrix[s][name] for s in matrix]
        am = np.mean([r["alpha_mean"] for r in rows])
        print(f"  {name}: α={am:.4f}")
    print("saved stage4_3_gate_counterfactual_results.md + json")


if __name__ == "__main__":
    main()
