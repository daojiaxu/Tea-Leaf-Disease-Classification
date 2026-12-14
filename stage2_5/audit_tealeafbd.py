#!/usr/bin/env python
"""Stage 2.5 - TeaLeafDiseaseBD-specific audit plus a manual-review sample.

Targets the real layout after unzipping:
  .../root/TeaLeafDataset/
    Original images/<class>/*.jpg        (13,085)
    Annotated data/<class>/labels/*.txt  (YOLO, class_id=0)
    Annotated data/<class>/visuals/*.jpg (boxed previews)

Outputs: class and box statistics, label issues, a stratified 200-image review list, a contact sheet and a template.
"""
import argparse, csv, os
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

QUOTA = {"Algal leaf spot": 30, "Brown Blight": 30, "Gray Blight": 30,
         "Helopelties": 30, "Red Rust": 30, "Red Spider": 30, "Healthy": 20}


def find_dataset(base):
    for cand in [base, base / "TeaLeafDiseaseBD", base / "root" / "TeaLeafDataset"]:
        o = cand / "Original images"
        a = cand / "Annotated data"
        if o.is_dir() and a.is_dir():
            return cand, o, a
    # recursive search
    for p in base.rglob("Original images"):
        if p.is_dir():
            a = p.parent / "Annotated data"
            if a.is_dir():
                return p.parent, p, a
    raise SystemExit("neither Original images nor Annotated data was found")


def parse_yolo(txt):
    boxes = []
    for ln in txt.read_text(encoding="utf-8").splitlines():
        ln = ln.strip()
        if not ln:
            continue
        p = ln.split()
        if len(p) < 5:
            boxes.append(("malformed", ln)); continue
        try:
            cid = int(float(p[0])); cx, cy, bw, bh = [float(x) for x in p[1:5]]
        except ValueError:
            boxes.append(("malformed", ln)); continue
        if not (0 <= cx <= 1 and 0 <= cy <= 1 and 0 < bw <= 1 and 0 < bh <= 1):
            boxes.append(("illegal", ln)); continue
        boxes.append(("ok", (cid, cx, cy, bw, bh)))
    return boxes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, type=Path)
    ap.add_argument("--out", default=Path("reports/stage2_5"), type=Path)
    ap.add_argument("--seed", type=int, default=20261118)
    ap.add_argument("--sample", type=int, default=200)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    ds, orig, ann = find_dataset(args.data)
    print("dataset root:", ds)

    class_counts = {}
    label_counts = {}
    box_counts = {}
    box_areas = defaultdict(list)      # per class
    box_area_all = []
    empty_labels = []
    illegal = []
    missing_labels = []
    class_id_dist = Counter()
    decode_err = []

    for cls in sorted(os.listdir(orig)):
        cdir = orig / cls
        imgs = sorted(p for p in cdir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
        class_counts[cls] = len(imgs)
        labdir = ann / cls / "labels"
        visuals = ann / cls / "visuals"
        n_lab = 0
        for p in imgs:
            # decode check (one pass over all files)
            try:
                with Image.open(p) as im:
                    im.verify()
            except Exception as e:
                decode_err.append((str(p), repr(e)))
            lab = labdir / (p.stem + ".txt")
            if cls == "Healthy":
                continue
            if lab.exists():
                n_lab += 1
                boxes = parse_yolo(lab)
                if not boxes:
                    empty_labels.append(str(lab))
                for kind, payload in boxes:
                    if kind == "ok":
                        cid, cx, cy, bw, bh = payload
                        class_id_dist[cid] += 1
                        area = bw * bh
                        box_area_all.append(area)
                        box_areas[cls].append(area)
                        box_counts.setdefault(cls, Counter())[1] += 1
                    else:
                        illegal.append((str(lab), kind, payload))
                box_counts.setdefault(cls, Counter())[len(boxes)] = box_counts[cls].get(len(boxes), 0) + 1
            else:
                missing_labels.append((cls, p.stem))
        label_counts[cls] = n_lab

    # write the class distribution
    with (args.out / "class_distribution.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["class", "images", "label_files"])
        for cls in sorted(class_counts):
            w.writerow([cls, class_counts[cls], label_counts.get(cls, 0)])

    # box statistics
    with (args.out / "box_statistics.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["class", "boxes", "images_with_label", "mean_boxes_per_image",
                    "median_area", "p25_area", "p75_area", "max_area", "tiny_box_frac(area<0.01)"])
        for cls in sorted(box_areas):
            arr = np.array(box_areas[cls])
            tiny = float((arr < 0.01).mean())
            w.writerow([cls, len(arr), label_counts[cls], round(len(arr) / max(1, label_counts[cls]), 2),
                        round(float(np.median(arr)), 5), round(float(np.percentile(arr, 25)), 5),
                        round(float(np.percentile(arr, 75)), 5), round(float(arr.max()), 5), round(tiny, 4)])

    with (args.out / "box_count_distribution.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["class", "boxes_per_image", "images"])
        for cls, c in sorted(box_counts.items()):
            for k, v in sorted(c.items()):
                w.writerow([cls, k, v])

    with (args.out / "label_issues.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["issue", "path_or_class", "detail"])
        for p in empty_labels: w.writerow(["empty_label", p, ""])
        for p, k, v in illegal: w.writerow(["illegal", p, f"{k}:{v}"])
        for cls, stem in missing_labels: w.writerow(["missing_label", cls, stem])

    summary = dict(
        total_images=sum(class_counts.values()),
        total_labels=sum(label_counts.values()),
        total_boxes=int(len(box_area_all)),
        empty_label_files=len(empty_labels),
        illegal_boxes=len(illegal),
        missing_labels=len(missing_labels),
        decode_errors=len(decode_err),
        class_id_values=dict(class_id_dist),
        median_box_area=float(np.median(box_area_all)) if box_area_all else None,
        tiny_box_fraction=float((np.array(box_area_all) < 0.01).mean()) if box_area_all else None,
        class_counts=class_counts,
        label_counts=label_counts,
    )
    with (args.out / "dataset_quality_summary.json").open("w", encoding="utf-8") as f:
        import json; json.dump(summary, f, ensure_ascii=False, indent=2)

    print("SUMMARY", summary)

    # ---- stratified 200-image sample, contact sheet and template ----
    rng = np.random.default_rng(args.seed)
    sample_dir = args.out / "audit_sample"
    sample_dir.mkdir(parents=True, exist_ok=True)
    selected = []
    for cls, n in QUOTA.items():
        cdir = orig / cls
        imgs = sorted(p for p in cdir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
        idx = rng.permutation(len(imgs))[:min(n, len(imgs))]
        selected.extend((cls, imgs[i]) for i in idx)

    rows = [["image_path", "label_path", "class", "has_true_lesion",
             "box_covers_lesion", "wrong_box_exists", "missed_obvious_lesion",
             "background_contamination", "box_too_large", "box_too_small",
             "corrected_boxes", "note"]]
    for cls, p in sorted(selected):
        lab = ann / cls / "labels" / (p.stem + ".txt") if cls != "Healthy" else Path("")
        lab = lab if lab.exists() else Path("")
        rows.append([str(p), str(lab), cls, "", "", "", "", "", "", "", "", ""])
    with (sample_dir / "manual_audit_list.csv").open("w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows(rows)

    # contact sheet: prefer the official boxed previews, otherwise draw the raw boxes
    ncols, nrows = 5, 4
    per_page = ncols * nrows
    for page, start in enumerate(range(0, len(selected), per_page)):
        chunk = selected[start:start + per_page]
        import matplotlib; matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(nrows, ncols, figsize=(22, 15))
        for ax, (cls, p) in zip(axes.ravel(), chunk):
            vis = ann / cls / "visuals" / (p.stem + ".jpg") if cls != "Healthy" else None
            show = vis if (vis and vis.exists()) else p
            try:
                ax.imshow(Image.open(show).convert("RGB"))
            except Exception:
                ax.imshow(Image.open(p).convert("RGB"))
            ax.set_title(cls, fontsize=8); ax.axis("off")
        for ax in axes.ravel()[len(chunk):]:
            ax.axis("off")
        fig.suptitle(f"Manual audit contact sheet — page {page + 1}", fontsize=11)
        fig.savefig(sample_dir / f"contact_sheet_{page + 1:03d}.png", dpi=80, bbox_inches="tight")
        plt.close(fig)

    print("WROTE sample", len(selected), "->", sample_dir)


if __name__ == "__main__":
    main()
