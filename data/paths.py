"""Resolve where the dataset lives.

Order of precedence:
  1. the TEALEAF_ROOT environment variable,
  2. ./data/TeaLeafDiseaseBD relative to the repository root (default).

The dataset is not redistributed with this repository; download TeaLeafDiseaseBD
(doi:10.17632/jcvxm4gh7d.3) and either put it at ./data/TeaLeafDiseaseBD or point
TEALEAF_ROOT at it. The expected layout is:

    <root>/Original images/<class name>/<image>.jpg
    <root>/...                       (YOLO label files, as distributed)

Classes: Algal leaf spot, Brown Blight, Gray Blight, Healthy, Helopelties,
Red Rust, Red Spider.
"""
from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ROOT = REPO_ROOT / "data" / "TeaLeafDiseaseBD"


def dataset_root() -> str:
    """Return the dataset root as a string (os.path-friendly)."""
    return os.environ.get("TEALEAF_ROOT", str(DEFAULT_ROOT))
