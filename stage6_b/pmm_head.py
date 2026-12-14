#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Stage 6-B - A1: parameter-matched, non-gated fusion head (PMM).

Why
----
The Full arm carries 131,585 more trainable parameters than the other arms (+39.9%), so a
Full-vs-Stability difference admits two explanations at once: gating and capacity. This module
provides a head with a **matched parameter count and no gate**, which controls for capacity.

Two control variants
------------
variant="abs" (literal reading of the task description)
    h = MLP([g_p ; f_l]) ;  f = g_p + h
variant="res" (recommended: it starts from the same point as Stability)
    h = MLP([g_p ; f_l]) ;  f = g_p + f_l + h

init="zero_last": the last MLP layer is set to W = 0, b = 0, so h == 0:
    - the "abs" starting point is g_p (equivalent to Global)
    - the "res" starting point is g_p + f_l (equivalent to Stability), almost the Full start (alpha0 ~ 0.9975)
init="default": standard PyTorch initialisation (h is a small random vector).

Parameter matching
------------------
fuse = Linear(512,171,bias=False) → ReLU → Linear(171,256,bias=True)
     = 512*171 + 171*256 + 256 = 87,552 + 44,032 = **131,584**
Gate = Linear(512,256)+ReLU+Linear(256,1) = 131,328 + 257 = **131,585**
one parameter apart (-0.001%). Total trainable: PMM = 461,319 vs Full = 461,320.

Implementation constraints
--------------------------
- no per-image scalar alpha is produced and no sigmoid is used.
- proj / cls are initialised bit-identically to `stage3.train_batch2.make_head` for the same seed.
- no historical code, cache or result is modified; output goes to outputs/stage6_b/ only.
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn as nn

PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

D_IN = 1280
D = 256
N_CLASS = 7
HIDDEN = 171          # chosen only to match the parameter budget; see the module docstring
FUSE_PARAMS = D_IN * 0 + 512 * HIDDEN + HIDDEN * D + D   # 131,584


class HeadPMM(nn.Module):
    """Global branch plus a parameter-matched, non-gated MLP fusion branch."""

    def __init__(self, variant: str = "res", init: str = "zero_last"):
        super().__init__()
        assert variant in ("abs", "res"), variant
        assert init in ("zero_last", "default"), init
        self.variant = variant
        self.init_kind = init
        # same construction order as the stage3 Head: proj, then cls, then fuse
        self.proj = nn.Linear(D_IN, D)
        self.cls = nn.Linear(D, N_CLASS)
        self.fuse = nn.Sequential(
            nn.Linear(2 * D, HIDDEN, bias=False),
            nn.ReLU(),
            nn.Linear(HIDDEN, D, bias=True),
        )
        if init == "zero_last":
            nn.init.zeros_(self.fuse[-1].weight)
            nn.init.zeros_(self.fuse[-1].bias)

    # ---- same forward interface as stage3.Head.forward_full (alpha is always None) ----
    def forward_full(self, g, R, q):
        gp = self.proj(g)
        fl_list = []
        for r, qq in zip(R, q):
            if r is None or r.shape[0] == 0:
                fl_list.append(torch.zeros_like(gp[0]))
                continue
            rp = self.proj(r)
            w = qq.unsqueeze(1)
            fl_list.append((rp * w).sum(0) / (w.sum() + 1e-6))
        fl = torch.stack(fl_list)
        h = self.fuse(torch.cat([gp, fl], dim=1))
        if self.variant == "res":
            f = gp + fl + h
        else:
            f = gp + h
        return self.cls(f), None, gp, fl

    def forward(self, g, R, q):
        return self.forward_full(g, R, q)[0]


def make_head_pmm(seed: int, variant: str = "res", init: str = "zero_last",
                  device="cpu") -> HeadPMM:
    """Paired initialisation: bit-identical proj/cls starting values to stage3.make_head.

        stage3 seeds, builds a prototype (proj, cls[, gate]), builds the head and copies
        proto.proj/cls into it. Because proj and cls are the first two parameter initialisations
        after seeding, their values do not depend on the arm. The same order is used here,
        so proj/cls match stage3 exactly (verified by unit test T4).
    """
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    return HeadPMM(variant=variant, init=init).to(device)


def count_params(model: nn.Module) -> dict:
    def n(mod):
        return sum(p.numel() for p in mod.parameters())
    tot = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return dict(total=tot, proj=n(model.proj), cls=n(model.cls), fuse=n(model.fuse))


if __name__ == "__main__":
    for v in ("abs", "res"):
        m = make_head_pmm(11, variant=v)
        print(v, count_params(m))
