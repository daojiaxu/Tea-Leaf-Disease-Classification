#!/usr/bin/env python
"""Stage 2.5 - LRE region reliability score (final logic, no manual annotation).

Contract:
  reliability(image_bgr, boxes, seed) -> (q, {"hsv": s, "view": c})

- s: lesion consistency under HSV parameter perturbation, computed per current candidate box
    (which may itself be a perturbed box), so it depends on box content.
- c: feature consistency of the current box across two photometric views.
- q = 0.5*s + 0.5*c (a proxy reliability, not true box accuracy).

Constraints:
  1. both s and c are computed on the current candidate region, so a different box gives a different score.
  2. the true perturbation position, type or mask is never used.
  3. test labels are never used.
  4. the HSV and view terms can be ablated independently (s and c are returned separately).
"""
import numpy as np
import cv2

H_RANGES = [(0, 30), (0, 35), (0, 40)]
KERNELS = [3, 5, 7]


def lesion_masks(bgr, param_sets):
    """Binary lesion masks for several HSV parameter sets (same idea as the automatic annotation, faster here).

    Images are resized to a 384 px long side and connected-component filtering is skipped; coverage does not need exact regions.
    """
    h, w = bgr.shape[:2]
    scale = 1.0
    if max(h, w) > 384:
        scale = 384.0 / max(h, w)
        bgr = cv2.resize(bgr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    masks = []
    for (h_lo, h_hi), k in param_sets:
        lo = np.array([h_lo, 40, 40])
        hi = np.array([h_hi, 255, 255])
        m = cv2.inRange(hsv, lo, hi)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, kernel)
        masks.append(m)
    return masks, scale


def default_param_sets():
    return [(h, k) for h in H_RANGES for k in KERNELS]


def box_pixel_rect(box, h, w):
    cx, cy, bw, bh = box
    x1 = int(round((cx - bw / 2) * w)); x2 = int(round((cx + bw / 2) * w))
    y1 = int(round((cy - bh / 2) * h)); y2 = int(round((cy + bh / 2) * h))
    x1 = max(0, x1); y1 = max(0, y1); x2 = min(w, x2); y2 = min(h, y2)
    return x1, y1, max(x1, x2), max(y1, y2)


def hsv_stability(bgr, boxes, param_sets=None):
    """HSV lesion consistency per box: s_i = mean_k(lesion-mask coverage inside the box)."""
    if param_sets is None:
        param_sets = default_param_sets()
    h, w = bgr.shape[:2]
    masks, scale = lesion_masks(bgr, param_sets)
    s = np.zeros(len(boxes), dtype=np.float32)
    for i, box in enumerate(boxes):
        x1, y1, x2, y2 = box_pixel_rect(box, int(h * scale), int(w * scale))
        if x2 <= x1 or y2 <= y1:
            s[i] = 0.0
            continue
        cov = []
        for m in masks:
            region = m[y1:y2, x1:x2]
            cov.append(float(region.mean() / 255.0))
        s[i] = float(np.mean(cov))
    return s


def _descriptor(bgr, box):
    """HSV histogram plus gradient-magnitude statistics for a box region (a self-contained descriptor)."""
    h, w = bgr.shape[:2]
    x1, y1, x2, y2 = box_pixel_rect(box, h, w)
    if x2 - x1 < 2 or y2 - y1 < 2:
        return np.zeros(520, dtype=np.float32)
    region = bgr[y1:y2, x1:x2]
    hsv = cv2.cvtColor(region, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1, 2], None, [8, 8, 8], [0, 180, 0, 256, 0, 256])
    hist = hist.flatten() / (hist.sum() + 1e-6)
    gray = cv2.cvtColor(region, cv2.COLOR_BGR2GRAY)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1)
    mag = np.sqrt(gx ** 2 + gy ** 2)
    gmean = mag.mean()
    gstd = mag.std()
    return np.concatenate([hist, np.array([gmean / 255.0, gstd / 255.0], dtype=np.float32)])


def _photometric_view(bgr, rng):
    """Photometric view (brightness, contrast and gamma jitter) that keeps the spatial coordinates."""
    out = bgr.astype(np.float32)
    alpha = float(rng.uniform(0.7, 1.3))
    beta = float(rng.uniform(-30, 30))
    out = np.clip(out * alpha + beta, 0, 255).astype(np.uint8)
    return out


def view_consistency(bgr, boxes, seed=0):
    """Cosine similarity of a box descriptor between two photometric views."""
    rng = np.random.default_rng(seed)
    v1 = _photometric_view(bgr, rng)
    v2 = _photometric_view(bgr, rng)
    c = np.zeros(len(boxes), dtype=np.float32)
    for i, box in enumerate(boxes):
        d1 = _descriptor(v1, box)
        d2 = _descriptor(v2, box)
        denom = (np.linalg.norm(d1) * np.linalg.norm(d2))
        c[i] = float(d1 @ d2 / denom) if denom > 1e-8 else 0.0
    return c


def reliability(bgr, boxes, seed=0):
    s = hsv_stability(bgr, boxes)
    c = view_consistency(bgr, boxes, seed=seed)
    q = 0.5 * s + 0.5 * c
    return q, {"hsv": s, "view": c}
