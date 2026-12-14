#!/usr/bin/env python
"""Stage 2.5 - stratified 200-image sample with a contact sheet and a manual-annotation template."""
import argparse, csv, random
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

# target quota: 30 images for each of the six disease classes and 20 healthy
QUOTA = {
    "algal": 30, "brown": 30, "gray": 30,
    "helopeltis": 30, "red_rust": 30, "red_spider": 30, "healthy": 20,
}
CLASS_HINTS = {
    "algal": ["algal", "algal_leaf_spot"],
    "brown": ["brown"],
    "gray": ["gray"],
    "helopeltis": ["helopeltis", "mosquito"],
    "red_rust": ["red_rust", "rust", "redrust"],
    "red_spider": ["red_spider", "spider"],
    "healthy": ["healthy", "health"],
}


def classify(cls):
    c = cls.lower()
    for key, hints in CLASS_HINTS.items():
        if any(h in c for h in hints):
            return key
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, type=Path)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=20261118)
    ap.add_argument("--out", default=Path("reports/stage2_5/audit_sample"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    images = sorted(p for p in args.data.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    by_key = defaultdict(list)
    unclassified = []
    for p in images:
        key = classify(p.parent.name)
        (by_key[key] if key else unclassified).append(p)

    rng = random.Random(args.seed)
    selected = []
    for key, n in QUOTA.items():
        pool = by_key.get(key, [])
        rng.shuffle(pool)
        chosen = pool[:min(n, len(pool))]
        selected.extend((key, p) for p in chosen)
        print(f"{key}: requested {n}, available {len(pool)}, selected {len(chosen)}")

    print("unclassified classes:", sorted({p.parent.name for p in unclassified}))

    # write the list and the template CSV
    rows = [["image_path", "dataset_class", "label_id", "has_true_lesion",
             "box_covers_lesion", "wrong_box_exists", "missed_obvious_lesion",
             "background_contamination", "box_too_large", "box_too_small",
             "corrected_boxes", "note"]]
    for key, p in sorted(selected):
        rows.append([str(p), p.parent.name, "", "", "", "", "", "", "", "", "", ""])
    with (args.out / "manual_audit_list.csv").open("w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows(rows)

    # contact sheet (20 images per page)
    ncols, nrows = 5, 4
    per_page = ncols * nrows
    for page, start in enumerate(range(0, len(selected), per_page)):
        chunk = selected[start:start + per_page]
        fig, axes = plt.subplots(nrows, ncols, figsize=(20, 14))
        for ax, (key, p) in zip(axes.ravel(), chunk):
            try:
                im = Image.open(p).convert("RGB")
                ax.imshow(im)
            except Exception:
                pass
            ax.set_title(f"{key}", fontsize=7)
            ax.axis("off")
        for ax in axes.ravel()[len(chunk):]:
            ax.axis("off")
        fig.suptitle(f"audit contact sheet page {page + 1}", fontsize=10)
        fig.savefig(args.out / f"contact_sheet_{page + 1:03d}.png", dpi=90, bbox_inches="tight")
        plt.close(fig)

    print("WROTE", args.out)


if __name__ == "__main__":
    main()
