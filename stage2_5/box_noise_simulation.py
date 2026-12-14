#!/usr/bin/env python
"""Stage 2.5 - controlled bounding-box noise simulation (final definition).

Input: normalised boxes [cx, cy, w, h], all in [0,1]. One noise type is applied per image.
Randomness is fixed by the seed; every compared model shares the same noise realisation.

Five noise types, each with three non-zero levels rho in {0.1, 0.3, 0.6} plus the clean rho = 0 baseline:
  1. translation     centre shift
  2. scaling         enlarge or shrink the box
  3. deletion        drop boxes at random
  4. false_positive  inject spurious boxes
  5. merging         merge adjacent boxes

Each function docstring states the denominator, the fraction actually modified and the sampling rule.
"""
import numpy as np

NOISE_TYPES = ["translation", "scaling", "deletion", "false_positive", "merging"]
INTENSITIES = [0.0, 0.1, 0.3, 0.6]


def _clip01(x):
    return float(min(1.0, max(0.0, x)))


def translation(boxes, rho, rng):
    """Centre shift.
    Denominator = the normalised image scale (1.0). Every box is modified.
    Rule: cx += rho*U(-1,1), cy += rho*U(-1,1)."""
    out = []
    for cx, cy, w, h in boxes:
        dx, dy = rng.uniform(-1, 1, 2)
        out.append([_clip01(cx + rho * dx), _clip01(cy + rho * dy), w, h])
    return out


def scaling(boxes, rho, rng):
    """Scaling.
    Denominator = the original box width and height. Every box is modified.
    Rule: w *= (1+s), h *= (1+s), s ~ U(-rho, rho)."""
    out = []
    for cx, cy, w, h in boxes:
        s = rng.uniform(-rho, rho)
        out.append([cx, cy, _clip01(w * (1 + s)), _clip01(h * (1 + s))])
    return out


def deletion(boxes, rho, rng):
    """Random deletion.
    Denominator = the number of boxes N. Expected deletion rate = rho (sampled independently per box).
    Rule: each box is dropped with probability rho. Used to assess missing regions; recovery is not claimed."""
    return [b for b in boxes if rng.uniform() >= rho]


def false_positive(boxes, rho, rng):
    """Spurious-box injection.
    Denominator = the number of boxes N. Added boxes K = round(rho * max(1, N)).
    Rule: centre ~ U(0,1)^2, width and height ~ U(0.05, 0.5); no guarantee that they miss the lesion."""
    out = list(boxes)
    k = int(round(rho * max(1, len(boxes))))
    for _ in range(k):
        out.append([rng.uniform(0, 1), rng.uniform(0, 1),
                    rng.uniform(0.05, 0.5), rng.uniform(0.05, 0.5)])
    return out


def merging(boxes, rho, rng):
    """Merge adjacent boxes.
    Denominator = the normalised Euclidean distance between box centres; threshold = rho.
    Rule: boxes closer than rho are merged (union-find) into their bounding union; larger rho merges more."""
    if not boxes:
        return []
    n = len(boxes)
    centers = np.array([[cx, cy] for cx, cy, w, h in boxes])
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(n):
        for j in range(i + 1, n):
            if np.linalg.norm(centers[i] - centers[j]) < rho:
                ri, rj = find(i), find(j)
                if ri != rj:
                    parent[rj] = ri
    groups = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(boxes[i])
    out = []
    for g in groups.values():
        xs = [cx - w / 2 for cx, cy, w, h in g]
        ys = [cy - h / 2 for cx, cy, w, h in g]
        x2 = [cx + w / 2 for cx, cy, w, h in g]
        y2 = [cy + h / 2 for cx, cy, w, h in g]
        x1, y1 = min(xs), min(ys)
        X2, Y2 = max(x2), max(y2)
        out.append([(x1 + X2) / 2, (y1 + Y2) / 2, _clip01(X2 - x1), _clip01(Y2 - y1)])
    return out


def add_noise(boxes, noise_type, rho, rng):
    if rho == 0.0:
        return [list(b) for b in boxes]
    return {
        "translation": translation,
        "scaling": scaling,
        "deletion": deletion,
        "false_positive": false_positive,
        "merging": merging,
    }[noise_type](boxes, rho, rng)


def self_test():
    rng = np.random.default_rng(20261118)
    boxes = [[0.5, 0.5, 0.2, 0.2], [0.32, 0.33, 0.1, 0.1], [0.7, 0.7, 0.15, 0.15]]
    for t in NOISE_TYPES:
        for rho in INTENSITIES:
            out = add_noise(boxes, t, rho, rng)
            ok = all(0 <= x <= 1 for b in out for x in b)
            print(f"{t:14s} rho={rho:.1f} -> {len(out)} boxes valid={ok}")


if __name__ == "__main__":
    self_test()
