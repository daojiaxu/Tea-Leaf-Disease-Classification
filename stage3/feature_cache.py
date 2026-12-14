#!/usr/bin/env python
"""Stage 3 - unified cache for the global feature g and the region features r.

- g_cache.npy: global features, (N_images, 1280), float16, one row per unique image.
- r_cache_shard_{k}.pkl: sharded region features, dict[(image_idx, box_key) -> float16 (1280,)].
- manifest.json: cache keys, box coordinates, noise/rho/seed, backbone, preprocessing, SHA256.

The cache key is box_key = tuple(round(x, 6) for x in [cx, cy, w, h]) so that identical
boxes share one entry regardless of which arm or seed produced them.
"""
import hashlib
import json
import pickle
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from torchvision import models, transforms

NORM = transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
RESIZE = transforms.Resize((224, 224))
TOT = transforms.ToTensor()
BACKBONE_TAG = "EfficientNet_V2_S_Weights.DEFAULT"
SHARD_SIZE = 2000  # images per shard


def imread_pil(path):
    with Image.open(path) as im:
        return ImageOps.exif_transpose(im).convert("RGB")


def make_backbone(device):
    backbone = models.efficientnet_v2_s(weights=models.EfficientNet_V2_S_Weights.DEFAULT)
    backbone.classifier = torch.nn.Identity()
    return backbone.to(device).eval()


def box_key(box):
    return tuple(round(float(x), 6) for x in box)


def sha256_bytes(arr):
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()


class FeatureCache:
    def __init__(self, cache_dir):
        self.dir = Path(cache_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.g = {}                 # image_idx -> float16 (1280,)
        self.r_shards = {}          # shard_id -> { (image_idx, box_key): float16 (1280,) }
        self.r_count = 0
        self.config = dict(
            backbone=BACKBONE_TAG,
            preprocessing="Resize(224,224)+ImageNet_Normalize((0.485,0.456,0.406),(0.229,0.224,0.225))",
            dtype="float32",
            box_round_digits=6,
        )

    # ---- extraction ----
    def extract_g(self, image_idx, path, backbone, device):
        img = imread_pil(path)
        gb = NORM(TOT(RESIZE(img))).unsqueeze(0).to(device)
        with torch.no_grad():
            g = backbone(gb).cpu().numpy().astype(np.float32)[0]
        self.g[image_idx] = g
        return g

    def extract_r(self, image_idx, path, boxes, backbone, device):
        img = imread_pil(path)
        W, H = img.size
        crops = []
        for (cx, cy, bw, bh) in boxes:
            x1 = (cx - bw / 2) * W; x2 = (cx + bw / 2) * W
            y1 = (cy - bh / 2) * H; y2 = (cy + bh / 2) * H
            c = img.crop((max(0, x1), max(0, y1), min(W, x2), min(H, y2)))
            if c.size[0] < 4 or c.size[1] < 4:
                c = img.crop((0, 0, W, H))
            crops.append(NORM(TOT(RESIZE(c))))
        if not crops:
            return np.zeros((0, 1280), dtype=np.float32), []
        rb = torch.stack(crops).to(device)
        with torch.no_grad():
            rf = backbone(rb).cpu().numpy().astype(np.float32)
        # write box by box; new_flags[i] is True when the entry was computed now, False on a cache hit
        shard = image_idx // SHARD_SIZE
        shard_dict = self.r_shards.setdefault(shard, {})
        new_flags = []
        for k, box in enumerate(boxes):
            key = (image_idx, box_key(box))
            is_new = key not in shard_dict
            if is_new:
                shard_dict[key] = rf[k]
                self.r_count += 1
            new_flags.append(is_new)
        return rf, new_flags

    # ---- lookup ----
    def get_g(self, image_idx):
        return self.g.get(image_idx)

    def has_r(self, image_idx, box):
        shard = image_idx // SHARD_SIZE
        shard_dict = self.r_shards.get(shard, {})
        return (image_idx, box_key(box)) in shard_dict

    def put_r(self, image_idx, box, r):
        shard = image_idx // SHARD_SIZE
        shard_dict = self.r_shards.setdefault(shard, {})
        key = (image_idx, box_key(box))
        if key not in shard_dict:
            shard_dict[key] = r
            self.r_count += 1

    def get_r(self, image_idx, boxes):
        shard = image_idx // SHARD_SIZE
        shard_dict = self.r_shards.get(shard, {})
        out = []
        for box in boxes:
            key = (image_idx, box_key(box))
            out.append(shard_dict.get(key))
        return out  # list of float16 array or None

    # ---- save ----
    def save(self):
        g_arr = np.zeros((max(self.g.keys()) + 1, 1280), dtype=np.float32)
        for i, g in self.g.items():
            g_arr[i] = g
        np.save(self.dir / "g_cache.npy", g_arr)
        manifest_r = []
        for shard, d in self.r_shards.items():
            with (self.dir / f"r_cache_shard_{shard}.pkl").open("wb") as f:
                pickle.dump(d, f, protocol=4)
            for (img_idx, bk), arr in d.items():
                manifest_r.append(dict(image_idx=img_idx, box=list(bk),
                                       sha256=sha256_bytes(arr)))
        manifest = dict(
            config=self.config,
            n_images=len(self.g),
            r_count=self.r_count,
            g_shape=list(g_arr.shape),
            g_sha256=sha256_bytes(g_arr),
            r_manifest=manifest_r,
        )
        (self.dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False))
        return manifest

    def load(self):
        g_arr = np.load(self.dir / "g_cache.npy")
        self.g = {i: g_arr[i] for i in range(g_arr.shape[0])}
        for p in self.dir.glob("r_cache_shard_*.pkl"):
            shard = int(p.stem.split("_")[-1])
            self.r_shards[shard] = pickle.loads(p.read_bytes())
        self.r_count = sum(len(d) for d in self.r_shards.values())
        return self
