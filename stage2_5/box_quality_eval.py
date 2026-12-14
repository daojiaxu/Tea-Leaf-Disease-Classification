#!/usr/bin/env python
"""Stage 2.5 - automatic versus manual box quality (Hungarian matching and metrics).

Input: the manual-review CSV produced by sample_audit.py with a filled corrected_boxes column
in pixel coordinates ("x1,y1,x2,y2;..."); automatic boxes come from the YOLO labels.
Output: overall and per-class precision, recall, F1, mean IoU, IoU@.3/.5, miss rate, wrong-box rate, area bias.
"""
import argparse, csv
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment


def parse_human_boxes(s):
    if not s:
        return []
    out = []
    for part in s.split(";"):
        part = part.strip()
        if not part:
            continue
        c = [float(x) for x in part.replace(" ", "").split(",")]
        if len(c) == 4:
            out.append(tuple(c))
    return out


def read_auto_boxes(img_path, data_root):
    from stage2_5.audit_dataset import find_label_txt, parse_yolo
    from PIL import Image
    img = Path(img_path)
    with Image.open(img) as im:
        w, h = im.size
    txt = find_label_txt(img, data_root)
    if txt is None:
        return []
    boxes = [p for k, p in parse_yolo(txt, w, h) if k == "ok"]
    return [(c, x1, y1, x2, y2) for c, x1, y1, x2, y2 in boxes]


def iou(a, b):
    x1 = max(a[0], b[0]); y1 = max(a[1], b[1])
    x2 = min(a[2], b[2]); y2 = min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--audit", required=True, type=Path)
    ap.add_argument("--data", required=True, type=Path)
    ap.add_argument("--out", default=Path("reports/stage2_5/box_quality.csv"))
    args = ap.parse_args()

    agg = defaultdict(list)
    with args.audit.open(encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            img = r.get("image_path", "")
            human = parse_human_boxes(r.get("corrected_boxes", ""))
            auto = read_auto_boxes(img, args.data)
            if not human and not auto:
                continue
            a = [(x[1], x[2], x[3], x[4]) for x in auto]
            n_a, n_h = len(a), len(human)
            if n_a and n_h:
                sim = np.zeros((n_a, n_h))
                for i in range(n_a):
                    for j in range(n_h):
                        sim[i, j] = iou(a[i], human[j])
                rows_idx, cols_idx = linear_sum_assignment(-sim)
                matched_iou = [sim[i, j] for i, j in zip(rows_idx, cols_idx)]
            else:
                matched_iou = []
            tp = len([x for x in matched_iou if x >= 0.5])
            prec = tp / n_a if n_a else (0.0 if n_h else 1.0)
            rec = tp / n_h if n_h else 1.0
            f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
            mean_iou = float(np.mean(matched_iou)) if matched_iou else 0.0
            cls = r.get("dataset_class", "unknown")
            agg[cls].append(dict(n_auto=n_a, n_human=n_h, precision=prec, recall=rec,
                                 f1=f1, mean_iou=mean_iou,
                                 iou30=sum(1 for x in matched_iou if x >= 0.3) / n_h if n_h else 1.0,
                                 iou50=tp / n_h if n_h else 1.0,
                                 missed=max(0, n_h - n_a), wrong=max(0, n_a - n_h)))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["class", "images", "precision", "recall", "f1", "mean_iou",
                     "iou_at_03", "iou_at_05", "missed", "wrong_boxes"])
        for cls, items in sorted(agg.items()):
            m = {k: float(np.mean([x[k] for x in items])) for k in
                 ["precision", "recall", "f1", "mean_iou", "iou30", "iou50", "missed", "wrong"]}
            wr.writerow([cls, len(items), *[round(m[k], 4) for k in
                         ["precision", "recall", "f1", "mean_iou", "iou30", "iou50", "missed", "wrong"]]])
    print("WROTE", args.out, "classes", len(agg))


if __name__ == "__main__":
    main()
