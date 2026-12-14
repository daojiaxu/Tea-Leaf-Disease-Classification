#!/usr/bin/env python
"""Stage 2.5 - dataset quality audit for TeaLeafDiseaseBD."""
import argparse, csv, json
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


def find_images(root):
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    return sorted(p for p in root.rglob("*") if p.suffix.lower() in exts and "__MACOSX" not in str(p))


def find_label_txt(img, root):
    # try the common YOLO label-path conventions
    rel = img.relative_to(root)
    candidates = [
        img.with_suffix(".txt"),
        root / "labels" / rel.with_suffix(".txt"),
        root / "labels" / rel.name.replace(img.suffix, ".txt"),
    ]
    for c in candidates:
        if c.exists():
            return c
    # labels/<parent dir>/<stem>.txt
    c2 = root / "labels" / rel.parent.name / (rel.stem + ".txt")
    if c2.exists():
        return c2
    return None


def parse_yolo(txt, w, h):
    boxes = []
    for ln in txt.read_text(encoding="utf-8").splitlines():
        ln = ln.strip()
        if not ln:
            continue
        p = ln.split()
        if len(p) < 5:
            boxes.append(("malformed", ln))
            continue
        try:
            cid = int(float(p[0])); cx, cy, bw, bh = [float(x) for x in p[1:5]]
        except ValueError:
            boxes.append(("malformed", ln)); continue
        if not (0 <= cx <= 1 and 0 <= cy <= 1 and 0 < bw <= 1 and 0 < bh <= 1):
            boxes.append(("illegal", ln)); continue
        # convert to pixels
        x1 = (cx - bw / 2) * w; y1 = (cy - bh / 2) * h
        x2 = (cx + bw / 2) * w; y2 = (cy + bh / 2) * h
        boxes.append(("ok", (cid, x1, y1, x2, y2)))
    return boxes


def leaf_fraction(img_bgr):
    """Black-background assumption: the non-black pixel fraction is used as leaf coverage."""
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    mask = (hsv[..., 2] > 25).astype(np.uint8)
    return float(mask.mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, type=Path)
    ap.add_argument("--out", default=Path("reports/stage2_5"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    images = find_images(args.data)
    print("images", len(images))
    if not images:
        print("NO IMAGES FOUND under", args.data)
        return

    rows = []
    class_dist = Counter()
    empty_labels = []
    illegal = []
    box_area_fracs = []
    box_counts = []
    label_files = 0
    class_id_dist = Counter()
    leaf_fracs = []

    for img in images:
        cls = img.parent.name
        class_dist[cls] += 1
        with Image.open(img) as im:
            w, h = im.size
        txt = find_label_txt(img, args.data)
        n_boxes = 0
        if txt is not None:
            label_files += 1
            boxes = parse_yolo(txt, w, h)
            if not boxes:
                empty_labels.append(str(img))
            for kind, payload in boxes:
                if kind == "ok":
                    cid, x1, y1, x2, y2 = payload
                    class_id_dist[cid] += 1
                    area = (x2 - x1) * (y2 - y1) / (w * h)
                    box_area_fracs.append(area)
                    n_boxes += 1
                else:
                    illegal.append((str(img), kind, payload))
        box_counts.append(n_boxes)
        # leaf coverage (each image is read once)
        bgr = cv2.imread(str(img))
        if bgr is not None:
            leaf_fracs.append(leaf_fraction(bgr))

    rows.append(["images", len(images)])
    rows.append(["label_files", label_files])
    rows.append(["empty_label_files", len(empty_labels)])
    rows.append(["illegal_boxes", len(illegal)])

    (args.out / "dataset_quality_summary.csv").write_text(
        "\n".join(f"{k},{v}" for k, v in rows) + "\n", encoding="utf-8")

    with (args.out / "class_distribution.csv").open("w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f); wr.writerow(["class", "images"])
        for k, v in sorted(class_dist.items()):
            wr.writerow([k, v])

    with (args.out / "class_id_box_distribution.csv").open("w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f); wr.writerow(["class_id", "boxes"])
        for k, v in sorted(class_id_dist.items()):
            wr.writerow([k, v])

    if box_area_fracs:
        arr = np.array(box_area_fracs)
        q = np.percentile(arr, [0, 25, 50, 75, 100])
        with (args.out / "box_area_distribution.csv").open("w", newline="", encoding="utf-8") as f:
            wr = csv.writer(f); wr.writerow(["min", "q25", "median", "q75", "max", "mean"])
            wr.writerow([*q, arr.mean()])
    if box_counts:
        with (args.out / "box_count_distribution.csv").open("w", newline="", encoding="utf-8") as f:
            wr = csv.writer(f); wr.writerow(["boxes_per_image", "images"])
            for k, v in sorted(Counter(box_counts).items()):
                wr.writerow([k, v])
    if leaf_fracs:
        arr = np.array(leaf_fracs)
        with (args.out / "leaf_fraction.csv").open("w", newline="", encoding="utf-8") as f:
            wr = csv.writer(f); wr.writerow(["mean_leaf_fraction", "min", "max"])
            wr.writerow([arr.mean(), arr.min(), arr.max()])

    with (args.out / "empty_labels.txt").open("w", encoding="utf-8") as f:
        f.write("\n".join(empty_labels))
    with (args.out / "illegal_boxes.txt").open("w", encoding="utf-8") as f:
        f.write("\n".join(f"{p} {k} {v}" for p, k, v in illegal))

    print("SUMMARY", json.dumps(dict(rows), ensure_ascii=False))
    print("class_dist", dict(class_dist))
    print("class_id_box_dist", dict(class_id_dist))


if __name__ == "__main__":
    main()
