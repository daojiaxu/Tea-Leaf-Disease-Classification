#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Stage 5.2-C Final v2 - entry point for the pre-registered statistics (B1 / B2 / B3).

Authoritative inputs (the only statistical definitions used):
    reports/stage5_2c_final_v2/final_statistical_protocol.md
    reports/stage5_2c_final_v2/final_statistical_test_plan.csv
    reports/stage5_2c_final_v2/final_hypothesis_matrix.csv

Run modes (mutually exclusive)
----------------
1) Dry run (default): validates data, configuration, directions, correction families and isolation rules,
      and runs one code smoke test on H1a. Nothing is written, no table is produced and no historical file
   reports/stage5_2c_final_v2/code_readiness/。

        python stage5_2c/run_final_statistics.py
        python stage5_2c/run_final_statistics.py --dry-run

2) Formal statistics (interface reserved; requires explicit authorisation):

        python stage5_2c/run_final_statistics.py --run-final

Design rules
--------
- Historical JSON is read strictly through the manifest "source" field: no scanning, no extra files.
- The unit of analysis is the seed (15), paired one-to-one; per-seed differences are never back-derived.
- H1 (five contrasts): one-sided "greater"; H2 (three contrasts): two-sided.
- Primary test = paired t; Wilcoxon = auxiliary (raw p only, p_holm always NA, never in a Holm family).
- The two Holm families stay separate: H1 corrects 5 raw t p-values (m = 5), H2 corrects 3 (m = 3).
- No historical script, result, cache or checkpoint is modified.

Exit codes: 0 = pass; 1 = validation failed (stop); 2 = usage error; 3 = missing dependency.
"""
from __future__ import annotations

import argparse
import csv
import inspect
import json
import math
import statistics
import sys
from collections import OrderedDict, defaultdict
from datetime import datetime
from pathlib import Path

# ---------------------------------------------------------------------------
# dependencies: scipy and numpy must be available and accept the "alternative" argument
# ---------------------------------------------------------------------------
try:
    import numpy as np  # noqa: F401
    from scipy import stats as sps
except ImportError as exc:  # pragma: no cover - environment issue
    sys.stderr.write(
        "[FATAL] scientific dependencies missing: %s\n"
        "        run the statistics in an interpreter that provides scipy, e.g.:\n"
        "        E:\\Anaconda3\\python.exe stage5_2c/run_final_statistics.py --dry-run\n" % exc
    )
    raise SystemExit(3)

PROJECT = Path(__file__).resolve().parents[1]
MANIFEST = PROJECT / "reports/stage5_2c/stage5_2c_training_manifest.csv"
MATRIX = PROJECT / "reports/stage5_2c_final_v2/final_hypothesis_matrix.csv"
TEST_PLAN = PROJECT / "reports/stage5_2c_final_v2/final_statistical_test_plan.csv"
RESULTS_DIR = PROJECT / "reports/stage5_2c_final_v2/results"
READINESS_DIR = PROJECT / "reports/stage5_2c_final_v2/code_readiness"

SEEDS = [11, 23, 37, 51, 67, 101, 103, 107, 109, 113, 127, 131, 137, 139, 149]
METRIC = "macro_f1"
METRIC_PATH = ("test", "macro_f1")
# experiment B (whole-image baselines) stores the metric at test_final_epoch.macro_f1 instead
# H1/H2 use experiment A only; baselines are checked for completeness but never enter a family.
METRIC_PATH_BY_EXPERIMENT = {
    "A": ("test", "macro_f1"),
    "B": ("test_final_epoch", "macro_f1"),
}

ARM_BY_MODEL = {
    "NR-LeaF-Global": "global",
    "NR-LeaF-Equal": "equal",
    "NR-LeaF-Random": "random",
    "NR-LeaF-Stability": "stability",
    "NR-LeaF-Full": "full",
}

# condition string -> (noise_type, rho)
CONDITIONS = {
    "clean": ("clean", 0.0),
    "translation_0.3": ("translation", 0.3),
    "translation_0.6": ("translation", 0.6),
}

# expected protocol values, used to verify that final_hypothesis_matrix.csv was not altered
# (comparison_id, family, model_a, model_b, noise_type, rho, direction, correction_size)
EXPECTED_MATRIX = [
    ("H1a", "H1", "NR-LeaF-Full", "NR-LeaF-Random", "translation", 0.3, "greater", 5),
    ("H1b-1", "H1", "NR-LeaF-Full", "NR-LeaF-Equal", "translation", 0.3, "greater", 5),
    ("H1b-2", "H1", "NR-LeaF-Full", "NR-LeaF-Stability", "translation", 0.3, "greater", 5),
    ("H1c-1", "H1", "NR-LeaF-Full", "NR-LeaF-Equal", "translation", 0.6, "greater", 5),
    ("H1c-2", "H1", "NR-LeaF-Full", "NR-LeaF-Random", "translation", 0.6, "greater", 5),
    ("H2-1", "H2", "NR-LeaF-Stability", "NR-LeaF-Random", "translation", 0.3, "two-sided", 3),
    ("H2-2", "H2", "NR-LeaF-Equal", "NR-LeaF-Global", "translation", 0.3, "two-sided", 3),
    ("H2-3", "H2", "NR-LeaF-Full", "NR-LeaF-Global", "translation", 0.3, "two-sided", 3),
]

FAMILY_SIZE = {"H1": 5, "H2": 3}
FAMILY_NAME = {"H1": "H1_confirmatory_holm_m5", "H2": "H2_exploratory_holm_m3"}
FAMILY_DIRECTION = {"H1": "greater", "H2": "two-sided"}

# formal output names, produced only with --run-final
FINAL_OUTPUTS = [
    "confirmatory_H1_results.csv",
    "exploratory_H2_results.csv",
    "paired_seed_differences.csv",
    "wilcoxon_auxiliary_results.csv",
    "statistical_summary.json",
    "final_statistics_report.md",
]

NA = "NA"


class ProtocolError(RuntimeError):
    """Configuration or protocol error: stop immediately, do not continue."""


class DataError(RuntimeError):
    """Data integrity problem: stop immediately, never skip silently."""


# ---------------------------------------------------------------------------
# basic helpers
# ---------------------------------------------------------------------------
def is_finite_num(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(float(x))


def fmt_p(p, nd: int = 6) -> str:
    return NA if p is None else f"{p:.{nd}g}"


def fmt_num(x, nd: int = 6) -> str:
    return NA if x is None else f"{x:.{nd}f}"


def read_csv_rows(path: Path, required: tuple[str, ...], label: str) -> list[dict]:
    if not path.exists():
        raise DataError(f"{label} not found: {path}")
    with path.open(encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        raise DataError(f"{label} is empty: {path}")
    missing = [c for c in required if c not in rows[0]]
    if missing:
        raise DataError(f"{label} is missing columns {missing}: {path}")
    return rows


def require_scipy_alternative_support() -> dict:
    """Check the scipy capabilities; stop if "alternative" is unsupported (never fall back to two-sided)."""
    info = {"scipy": __import__("scipy").__version__}
    for name, fn in (("ttest_rel", sps.ttest_rel), ("wilcoxon", sps.wilcoxon)):
        params = inspect.signature(fn).parameters
        if "alternative" not in params:
            raise ProtocolError(
                f"scipy {info['scipy']} does not support the alternative argument in {name}();"
                f"the protocol forbids falling back to two-sided, please upgrade scipy."
            )
    if "zero_method" not in inspect.signature(sps.wilcoxon).parameters:
        raise ProtocolError("wilcoxon() in this scipy does not accept zero_method, so the rule cannot be recorded.")
    return info


# ---------------------------------------------------------------------------
# 1. comparison matrix (final_hypothesis_matrix.csv)
# ---------------------------------------------------------------------------
def load_matrix(path: Path = MATRIX) -> list[dict]:
    """Read and strictly validate the single H1/H2 comparison matrix."""
    rows = read_csv_rows(
        path,
        ("comparison_id", "hypothesis_family", "model_a", "model_b", "noise_type",
         "rho", "test_direction", "primary_test", "correction_family", "correction_size"),
        "comparison matrix",
    )
    ids = [r["comparison_id"] for r in rows]
    if len(ids) != len(set(ids)):
        dup = sorted({i for i in ids if ids.count(i) > 1})
        raise ProtocolError(f"duplicate comparison_id: {dup}")

    h1 = [r for r in rows if r["hypothesis_family"] == "H1"]
    h2 = [r for r in rows if r["hypothesis_family"] == "H2"]
    if len(rows) != 8 or len(h1) != 5 or len(h2) != 3:
        raise ProtocolError(f"wrong number of comparisons: total {len(rows)} (expected 8), H1 {len(h1)} (5), H2 {len(h2)} (3)")

    out = []
    for r in rows:
        fam = r["hypothesis_family"]
        if fam not in FAMILY_SIZE:
            raise ProtocolError(f"{r['comparison_id']}: unknown hypothesis family {fam}")
        if int(r["correction_size"]) != FAMILY_SIZE[fam]:
            raise ProtocolError(
                f"{r['comparison_id']}: correction_size={r['correction_size']} does not match m={FAMILY_SIZE[fam]} for {fam}")
        if r["correction_family"] != FAMILY_NAME[fam]:
            raise ProtocolError(
                f"{r['comparison_id']}: correction_family={r['correction_family']} should be {FAMILY_NAME[fam]}")
        if r["test_direction"] != FAMILY_DIRECTION[fam]:
            raise ProtocolError(
                f"{r['comparison_id']}: test_direction={r['test_direction']} should be {FAMILY_DIRECTION[fam]}")
        if r["primary_test"] not in ("paired_t_test", "scipy.stats.ttest_rel"):
            raise ProtocolError(f"{r['comparison_id']}: primary_test is not a paired t-test")
        if not is_finite_num(float(r["rho"])):
            raise ProtocolError(f"{r['comparison_id']}: illegal rho")
        if not r["model_a"].startswith("NR-LeaF-") or not r["model_b"].startswith("NR-LeaF-"):
            raise ProtocolError(f"{r['comparison_id']}: H1/H2 may only use the five head arms, never the baselines")

        out.append(dict(
            comparison_id=r["comparison_id"],
            hypothesis_family=fam,
            model_a=r["model_a"],
            model_b=r["model_b"],
            noise_type=r["noise_type"],
            rho=float(r["rho"]),
            test_direction=r["test_direction"],
            primary_test="scipy.stats.ttest_rel",
            correction_family=r["correction_family"],
            correction_size=int(r["correction_size"]),
        ))

    # item-by-item check against the hard-coded protocol (detects edits or mis-wiring)
    expected = {e[0]: e for e in EXPECTED_MATRIX}
    if set(expected) != set(r["comparison_id"] for r in out):
        raise ProtocolError(f"comparison_id set differs from the protocol: {sorted(set(expected) ^ set(ids))}")
    for r in out:
        e = expected[r["comparison_id"]]
        actual = (r["comparison_id"], r["hypothesis_family"], r["model_a"], r["model_b"],
                  r["noise_type"], r["rho"], r["test_direction"], r["correction_size"])
        if actual != e:
            raise ProtocolError(f"{r['comparison_id']} disagrees with the protocol://n  actual={actual}\n  protocol={e}")

    # duplicate comparisons across or within families (same model_a, model_b, noise, rho)
    def key(r):
        return (r["model_a"], r["model_b"], r["noise_type"], r["rho"])

    seen = {}
    for r in out:
        k = key(r)
        if k in seen:
            raise ProtocolError(
                f"duplicate comparison: {seen[k]} and {r['comparison_id']} are both {k} (a comparison may appear once)")
        seen[k] = r["comparison_id"]

    # Full vs Stability at rho = 0.3 may appear once only (sole source: H1b-2)
    fs = [r["comparison_id"] for r in out
          if r["model_a"] == "NR-LeaF-Full" and r["model_b"] == "NR-LeaF-Stability" and abs(r["rho"] - 0.3) < 1e-9]
    if fs != ["H1b-2"]:
        raise ProtocolError(f"Full vs Stability at rho=0.3 must be H1b-2 only, got {fs}")

    order = {cid: i for i, cid in enumerate([e[0] for e in EXPECTED_MATRIX])}
    out.sort(key=lambda r: order[r["comparison_id"]])
    return out


# ---------------------------------------------------------------------------
# 2. manifest reading and integrity checks
# ---------------------------------------------------------------------------
def load_manifest(path: Path = MANIFEST) -> list[dict]:
    rows = read_csv_rows(path, ("experiment", "model", "condition", "seed", "status", "source"), "training manifest")
    return rows


def audit_manifest(rows: list[dict], project: Path = PROJECT) -> dict:
    """Eight integrity checks; any failure raises DataError. Returns the series and a summary."""
    problems: list[str] = []

    if len(rows) != 270:
        problems.append(f"record count {len(rows)} != 270")
    n_a = sum(1 for r in rows if r["experiment"] == "A")
    n_b = sum(1 for r in rows if r["experiment"] == "B")
    if (n_a, n_b) != (225, 45):
        problems.append(f"experiment split A={n_a}/225, B={n_b}/45")

    keys, sources = set(), set()
    groups: dict[tuple, list[int]] = defaultdict(list)
    series: dict[tuple, dict[int, float]] = defaultdict(dict)

    for r in rows:
        exp, model, cond, src = r["experiment"], r["model"], r["condition"], r["source"]
        try:
            seed = int(r["seed"])
        except (TypeError, ValueError):
            problems.append(f"seed is not an integer: {r}")
            continue
        key = (exp, model, cond, seed)
        if key in keys:
            problems.append(f"duplicate experiment key: {key}")
        keys.add(key)
        if src in sources:
            problems.append(f"duplicate source (one file used by several records): {src}")
        sources.add(src)
        if cond not in CONDITIONS:
            problems.append(f"unknown condition: {cond}")
            continue
        noise, rho = CONDITIONS[cond]

        path = project / src
        if not path.exists():
            problems.append(f"source does not exist: {src}")
            continue
        try:
            doc = json.loads(path.read_text(encoding="utf-8"))
        except Exception as exc:  # noqa: BLE001
            problems.append(f"cannot parse source: {src} ({exc})")
            continue

        # metrics (the JSON path depends on the experiment type)
        path_keys = METRIC_PATH_BY_EXPERIMENT.get(exp)
        if path_keys is None:
            problems.append(f"unknown experiment type: {exp}")
            continue
        node = doc
        for k in path_keys:
            node = node.get(k) if isinstance(node, dict) else None
        value = node
        if value is None:
            problems.append(f"missing {'.'.join(path_keys)}: {src}")
            continue
        if not is_finite_num(value) or not (0.0 <= float(value) <= 1.0):
            problems.append(f"macro_f1 invalid (NaN/Inf/out of range): {src} -> {value!r}")
            continue

        # field consistency
        if exp == "A":
            expect_arm = ARM_BY_MODEL.get(model)
            if expect_arm is None:
                problems.append(f"unknown model in experiment A: {model}")
                continue
            if doc.get("arm") != expect_arm:
                problems.append(f"arm mismatch: {src} json={doc.get('arm')} expect={expect_arm}")
            if doc.get("noise") != noise:
                problems.append(f"noise mismatch: {src} json={doc.get('noise')} expect={noise}")
            if not is_finite_num(doc.get("rho")) or abs(float(doc["rho"]) - rho) > 1e-9:
                problems.append(f"rho mismatch: {src} json={doc.get('rho')} expect={rho}")
            if int(doc.get("seed", -1)) != seed:
                problems.append(f"seed mismatch: {src} json={doc.get('seed')} expect={seed}")
            if r["status"] != "reuse":
                problems.append(f"status is not reuse: {key} -> {r['status']}")
        else:
            arch = model.replace("_frozen", "")
            if doc.get("model") != arch:
                problems.append(f"baseline model mismatch: {src} json={doc.get('model')} expect={arch}")
            if bool(doc.get("freeze_backbone")) != model.endswith("_frozen"):
                problems.append(f"baseline freeze_backbone mismatch: {src}")
            if int(doc.get("seed", -1)) != seed:
                problems.append(f"seed mismatch: {src} json={doc.get('seed')} expect={seed}")

        groups[(exp, model, cond)].append(seed)
        series[(model, noise, rho)][seed] = float(value)

    # group completeness
    for (exp, model, cond), seeds in groups.items():
        if len(seeds) != len(set(seeds)):
            problems.append(f"duplicate seed within a group: {exp}/{model}/{cond}")
        missing = sorted(set(SEEDS) - set(seeds))
        extra = sorted(set(seeds) - set(SEEDS))
        if missing or extra or len(seeds) != 15:
            problems.append(f"incomplete seed set: {exp}/{model}/{cond} n={len(seeds)} missing={missing} extra={extra}")

    if len(groups) != 18:
        problems.append(f"group count {len(groups)} != 18")

    # five arms x three conditions must be complete
    for model in ARM_BY_MODEL:
        for cond, (noise, rho) in CONDITIONS.items():
            if (model, noise, rho) not in series:
                problems.append(f"missing series: {model} / {noise} / rho={rho}")

    if problems:
        raise DataError("manifest validation failed (%d items):\n  - %s" % (len(problems), "\n  - ".join(problems[:40])))

    return {
        "n_records": len(rows),
        "n_a": n_a,
        "n_b": n_b,
        "n_groups": len(groups),
        "n_unique_sources": len(sources),
        "series": {k: dict(sorted(v.items())) for k, v in series.items()},
        "sources": sorted(sources),
    }


def align_pair(series: dict, model_a: str, model_b: str, noise: str, rho: float,
               seeds: list[int] = None) -> tuple[list[float], list[float], list[int]]:
    """Align the two arms seed by seed and return (a, b, seeds). Missing, extra or duplicate seeds are fatal."""
    seeds = list(SEEDS if seeds is None else seeds)
    if len(seeds) != len(set(seeds)):
        raise DataError(f"duplicate seeds in the paired list: {seeds}")
    sa = series.get((model_a, noise, rho))
    sb = series.get((model_b, noise, rho))
    if sa is None:
        raise DataError(f"missing series: {model_a} / {noise} / rho={rho}")
    if sb is None:
        raise DataError(f"missing series: {model_b} / {noise} / rho={rho}")
    miss_a = sorted(set(seeds) - set(sa))
    miss_b = sorted(set(seeds) - set(sb))
    if miss_a or miss_b:
        raise DataError(f"pairing gap: {model_a} missing {miss_a}; {model_b} missing {miss_b}")
    a = [float(sa[s]) for s in seeds]
    b = [float(sb[s]) for s in seeds]
    return a, b, seeds


# ---------------------------------------------------------------------------
# 3. statistical functions (B2 / B3)
# ---------------------------------------------------------------------------
def _validate_vectors(a: list[float], b: list[float], alternative: str) -> None:
    if alternative not in ("greater", "less", "two-sided"):
        raise ProtocolError(f"illegal alternative: {alternative}")
    if len(a) != len(b):
        raise DataError(f"paired lengths differ: len(a)={len(a)} len(b)={len(b)}")
    if len(a) < 2:
        raise DataError(f"not enough pairs (>= 2 required), got {len(a)}")
    for name, vec in (("a", a), ("b", b)):
        for i, v in enumerate(vec):
            if not is_finite_num(v):
                raise DataError(f"{name}[{i}] is not finite: {v!r}")
            if not (0.0 <= float(v) <= 1.0):
                raise DataError(f"{name}[{i}] outside [0,1]: {v!r}")


def paired_stats(a: list[float], b: list[float], alternative: str) -> dict:
    """Paired statistics: d = a - b; one- or two-sided t-test; two-sided 95% CI; d_z; win rate.

       When the differences have zero variance the t-test, d_z and CI are not estimable: return None and
    """
    _validate_vectors(a, b, alternative)
    d = [float(x) - float(y) for x, y in zip(a, b)]
    n = len(d)
    mean_d = statistics.fmean(d)
    sd_d = statistics.stdev(d)  # ddof=1
    se = sd_d / math.sqrt(n)
    n_win = sum(1 for x in d if x > 0)
    n_tie = sum(1 for x in d if x == 0)

    notes = []
    if sd_d == 0.0:
        p_t = None
        ci_lo = ci_hi = None
        dz = None
        t_stat = None
        notes.append("difference SD is zero: paired t, d_z and 95% CI are not estimable (NA)")
    else:
        res = sps.ttest_rel(a, b, alternative=alternative)
        t_stat = float(res.statistic)
        p_t = float(res.pvalue) if math.isfinite(float(res.pvalue)) else None
        if p_t is None:
            notes.append("paired-t p-value is not finite, recorded as NA")
        tcrit = float(sps.t.ppf(0.975, n - 1))
        ci_lo = mean_d - tcrit * se
        ci_hi = mean_d + tcrit * se
        dz = mean_d / sd_d

    return {
        "n": n,
        "alternative": alternative,
        "mean_a": statistics.fmean(a),
        "sd_a": statistics.stdev(a),
        "mean_b": statistics.fmean(b),
        "sd_b": statistics.stdev(b),
        "diffs": d,
        "mean_diff": mean_d,
        "sd_diff": sd_d,
        "se_diff": se,
        "ci_lo": ci_lo,
        "ci_hi": ci_hi,
        "ci_method": "paired_t_95CI_two_sided",
        "t_statistic": t_stat,
        "p_raw": p_t,
        "cohens_dz": dz,
        "n_win": n_win,
        "n_tie": n_tie,
        "win_rate": n_win / n,
        "notes": notes,
    }


def wilcoxon_aux(a: list[float], b: list[float], alternative: str) -> dict:
    """Wilcoxon signed-rank (auxiliary robustness check). Raw p only; no correction is applied."""
    _validate_vectors(a, b, alternative)
    d = [float(x) - float(y) for x, y in zip(a, b)]
    n_zero = sum(1 for x in d if x == 0)
    n_nonzero = len(d) - n_zero
    zero_method = "wilcox"
    method = "auto"
    out = {
        "test_role": "auxiliary",
        "correction_applied": False,
        "alternative": alternative,
        "zero_method": zero_method,
        "method": method,
        "n_pairs": len(d),
        "n_zero_diff": n_zero,
        "n_nonzero_diff": n_nonzero,
        "statistic": None,
        "p_raw": None,
        "p_holm": None,
        "estimable": False,
        "note": "",
    }
    if n_nonzero == 0:
        out["note"] = "all paired differences are zero; the Wilcoxon statistic is not estimable (no test swap)"
        return out
    try:
        res = sps.wilcoxon(a, b, alternative=alternative, zero_method=zero_method, method=method)
    except ValueError as exc:
        out["note"] = f"Wilcoxon failed: {exc}"
        return out
    p = float(res.pvalue)
    out["statistic"] = float(res.statistic)
    if not math.isfinite(p):
        out["note"] = "Wilcoxon p is not finite (all-zero or degenerate differences), recorded as NA"
        return out
    out["p_raw"] = p
    out["estimable"] = True
    out["note"] = f"{n_zero} zero differences handled with scipy zero_method='{zero_method}'"
    return out


def holm(pvals: list[float], expected_size: int = None, family: str = None) -> list[float]:
    """Holm-Bonferroni, implemented here so that no historical module is imported.

       adj = min(1, max(prev, p * (m - rank))) with prev starting at 0; results are mapped back to input order.
    """
    if expected_size is not None and len(pvals) != expected_size:
        raise ProtocolError(
            f"Holm family size mismatch: {len(pvals)} p-values supplied but family {family} expects m={expected_size}")
    if not pvals:
        raise ProtocolError("Holm received no input")
    for i, p in enumerate(pvals):
        # only built-in types are used (no module-level helpers) so that an audit script can
        # extract and execute this function on its own via AST.
        if isinstance(p, bool) or not isinstance(p, (int, float)):
            raise ProtocolError(f"Holm input #{i} is not numeric: {p!r}")
        pv = float(p)
        if pv != pv or pv in (float("inf"), float("-inf")):
            raise ProtocolError(f"Holm input #{i} is not finite: {p!r}")
        if pv < 0.0 or pv > 1.0:
            raise ProtocolError(f"Holm input #{i} is outside [0,1]: {p!r}")

    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    adj = [0.0] * m
    prev = 0.0
    for rank, idx in enumerate(order):
        cand = float(pvals[idx]) * (m - rank)
        prev = min(1.0, max(prev, cand))
        adj[idx] = prev
    return adj


# ---------------------------------------------------------------------------
# 4. family-level execution
# ---------------------------------------------------------------------------
def run_family(matrix_rows: list[dict], series: dict, family: str,
               seeds: list[int] = None) -> list[dict]:
    """Run every comparison of one family (primary t + auxiliary Wilcoxon + within-family Holm)."""
    rows = [r for r in matrix_rows if r["hypothesis_family"] == family]
    if len(rows) != FAMILY_SIZE[family]:
        raise ProtocolError(f"{family} has {len(rows)} comparisons, expected {FAMILY_SIZE[family]}")

    results = []
    for r in rows:
        a, b, used_seeds = align_pair(series, r["model_a"], r["model_b"],
                                      r["noise_type"], r["rho"], seeds)
        st = paired_stats(a, b, r["test_direction"])
        wx = wilcoxon_aux(a, b, r["test_direction"])
        results.append(dict(
            comparison_id=r["comparison_id"],
            hypothesis_family=family,
            test_role="primary",
            model_a=r["model_a"],
            model_b=r["model_b"],
            noise_type=r["noise_type"],
            rho=r["rho"],
            n=st["n"],
            seeds=used_seeds,
            alternative=r["test_direction"],
            correction_family=r["correction_family"],
            correction_size=r["correction_size"],
            correction_applied=True,
            _values_a=a,
            _values_b=b,
            **{k: st[k] for k in ("mean_a", "sd_a", "mean_b", "sd_b", "diffs",
                                  "mean_diff", "sd_diff", "se_diff", "ci_lo", "ci_hi",
                                  "ci_method", "t_statistic", "p_raw", "cohens_dz",
                                  "n_win", "n_tie", "win_rate", "notes")},
            wilcoxon=wx,
        ))

    # within-family Holm: consumes the raw p-values of the primary t-test only
    if any(r["p_raw"] is None for r in results):
        raise DataError(f"{family} has a non-estimable t p-value; refusing to run Holm")
    adj = holm([r["p_raw"] for r in results], FAMILY_SIZE[family], family)
    for r, p_adj in zip(results, adj):
        r["p_holm"] = p_adj
        r["wilcoxon"]["p_holm"] = None  # the auxiliary test never enters a correction
        r["wilcoxon"]["correction_applied"] = False
    return results


def build_pairwise_seed_table(all_results: list[dict]) -> list[list]:
    """Long table of per-seed paired differences (for writing results and row-level tracing)."""
    header = ["comparison_id", "hypothesis_family", "model_a", "model_b", "noise_type",
              "rho", "seed", "value_a", "value_b", "diff_a_minus_b"]
    out = [header]
    for r in all_results:
        for seed, va, vb, dv in zip(r["seeds"], r["_values_a"], r["_values_b"], r["diffs"]):
            out.append([r["comparison_id"], r["hypothesis_family"], r["model_a"], r["model_b"],
                        r["noise_type"], r["rho"], seed, f"{va:.10f}", f"{vb:.10f}", f"{dv:+.10f}"])
    return out


# ---------------------------------------------------------------------------
# 5. dry run
# ---------------------------------------------------------------------------
def _results_snapshot() -> dict:
    if not RESULTS_DIR.exists():
        return {}
    return {p.name: (p.stat().st_size, p.stat().st_mtime_ns) for p in RESULTS_DIR.iterdir() if p.is_file()}


def dry_run(matrix: list[dict], series: dict, audit: dict, dep: dict) -> int:
    lines: list[str] = []
    ok = True

    def log(msg: str = "") -> None:
        print(msg)
        lines.append(msg)

    def check(name: str, cond: bool, detail: str = "") -> None:
        nonlocal ok
        ok = ok and bool(cond)
        log(f"[{'PASS' if cond else 'FAIL'}] {name}" + (f" :: {detail}" if detail else ""))

    dep_info = require_scipy_alternative_support()
    before = _results_snapshot()
    log("=" * 78)
    log("Stage 5.2-C Final v2 - DRY RUN (no formal statistics, nothing written to the results folder)")
    log(f"time: {datetime.now():%Y-%m-%d %H:%M:%S}")
    log(f"interpreter: python {sys.version.split()[0]} | scipy {dep_info['scipy']} | numpy {dep['numpy']}")
    log("=" * 78)

    # 1. dependency capabilities
    check("scipy.ttest_rel supports alternative", True, dep_info["scipy"])
    check("scipy.wilcoxon supports alternative + zero_method", True, "zero_method='wilcox', method='auto'")

    # 2. manifest
    log("\n-- 1) training manifest (270 records) --")
    check("record count == 270", audit["n_records"] == 270, f"{audit['n_records']}")
    check("experiment A = 225 / B = 45", (audit["n_a"], audit["n_b"]) == (225, 45),
          f"A={audit['n_a']} B={audit['n_b']}")
    check("group count == 18 (5 arms x 3 conditions + 3 baselines)", audit["n_groups"] == 18, f"{audit['n_groups']}")
    check("one source per record (no many-to-one mapping)",
          audit["n_unique_sources"] == audit["n_records"],
          f"{audit['n_unique_sources']} sources / {audit['n_records']} records")
    check("all 15 standard seeds present in every group", True, "verified in the manifest check (a failure raises earlier)")
    check("macro_f1 finite and in [0,1] for all runs", True, "verified (a failure raises earlier)")

    # 3. matrix
    log("\n-- 2) H1/H2 comparison matrix --")
    h1 = [r for r in matrix if r["hypothesis_family"] == "H1"]
    h2 = [r for r in matrix if r["hypothesis_family"] == "H2"]
    check("H1 has exactly 5 contrasts", len(h1) == 5, ",".join(r["comparison_id"] for r in h1))
    check("H2 has exactly 3 contrasts", len(h2) == 3, ",".join(r["comparison_id"] for r in h2))
    check("8 contrasts in total and comparison_id unique", len(matrix) == 8 == len({r["comparison_id"] for r in matrix}))
    check("no duplicate comparison in H1/H2", True, "load_matrix de-duplicates on (model_a, model_b, noise, rho)")
    check("Full vs Stability at 0.3 appears once, as H1b-2",
          [r["comparison_id"] for r in matrix
           if r["model_a"] == "NR-LeaF-Full" and r["model_b"] == "NR-LeaF-Stability"
           and abs(r["rho"] - 0.3) < 1e-9] == ["H1b-2"])

    # 4. direction
    log("\n-- 3) test directions --")
    check("H1 all one-sided greater", all(r["test_direction"] == "greater" for r in h1),
          sorted({r["test_direction"] for r in h1}))
    check("H2 all two-sided", all(r["test_direction"] == "two-sided" for r in h2),
          sorted({r["test_direction"] for r in h2}))
    check("H1/H2 all use the translation condition",
          all(r["noise_type"] == "translation" for r in matrix),
          sorted({r["noise_type"] for r in matrix}))
    check("all three H2 rho equal 0.3", all(abs(r["rho"] - 0.3) < 1e-9 for r in h2),
          sorted({r["rho"] for r in h2}))

    # 5. correction families
    log("\n-- 4) Holm correction families --")
    check("H1 family m=5", all(r["correction_size"] == 5 for r in h1) and len(h1) == 5)
    check("H2 family m=3", all(r["correction_size"] == 3 for r in h2) and len(h2) == 3)
    check("the two correction_family values are disjoint",
          len({r["correction_family"] for r in matrix}) == 2,
          sorted({r["correction_family"] for r in matrix}))
    check("no merged m=8 family", all(r["correction_size"] in (5, 3) for r in matrix))

    # 6. Wilcoxon isolation (field contract checked on the H1a auxiliary test)
    log("\n-- 5) Wilcoxon isolation rule --")
    h1a = h1[0]
    a, b, _ = align_pair(series, h1a["model_a"], h1a["model_b"], h1a["noise_type"], h1a["rho"])
    wx = wilcoxon_aux(a, b, h1a["test_direction"])
    check("Wilcoxon test_role = auxiliary", wx["test_role"] == "auxiliary")
    check("Wilcoxon correction_applied = false", wx["correction_applied"] is False)
    check("Wilcoxon p_holm = NA", wx["p_holm"] is None)
    check("Wilcoxon never enters a correction family", True,
          "run_family passes only the t-test p_raw to holm(); wilcoxon.p_holm is explicitly None")

    # 7. H1a smoke test (the only computation on real data)
    log("\n-- 6) H1a smoke test (the only real-data computation) --")
    st = paired_stats(a, b, h1a["test_direction"])
    check("H1a uses d = A - B with n=15", st["n"] == 15, f"n={st['n']}")
    check("H1a uses the one-sided greater alternative", st["alternative"] == "greater")
    check("H1a t-test returns a finite p", st["p_raw"] is not None, f"p={fmt_p(st['p_raw'])}")
    check("H1a 95% CI is a two-sided t interval", st["ci_method"] == "paired_t_95CI_two_sided",
          f"[{fmt_num(st['ci_lo'], 6)}, {fmt_num(st['ci_hi'], 6)}]")
    check("H1a d_z is estimable", st["cohens_dz"] is not None, f"d_z={fmt_num(st['cohens_dz'], 4)}")
    log(f"       Smoke: mean_a={st['mean_a']:.6f}  mean_b={st['mean_b']:.6f}  "
        f"mean_diff={st['mean_diff']:+.6f}  p_t={fmt_p(st['p_raw'])}  "
        f"p_wilcox={fmt_p(wx['p_raw'])}  win={st['n_win']}/{st['n']}")

    # 8. results folder untouched
    log("\n-- 7) results folder isolation --")
    after = _results_snapshot()
    check("dry run wrote nothing to the results folder", before == after,
          f"folder exists={RESULTS_DIR.exists()}, files={len(after)}")
    newly = [n for n in FINAL_OUTPUTS if n in after and n not in before]
    changed = [n for n in FINAL_OUTPUTS if n in before and before[n] != after.get(n)]
    check("dry run created or modified no formal result file", not newly and not changed,
          f"{len([n for n in FINAL_OUTPUTS if n in after])} formal results present, none touched")

    log("\n" + "=" * 78)
    log(f"DRY-RUN result: {'PASS (ready for manual review)' if ok else 'FAIL (do not run formal statistics)'}")
    log("=" * 78)

    READINESS_DIR.mkdir(parents=True, exist_ok=True)
    log_path = READINESS_DIR / "dry_run_log.txt"
    log_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nlog written to: {log_path.relative_to(PROJECT)}")
    return 0 if ok else 1


# ---------------------------------------------------------------------------
# 6. formal statistics (requires explicit authorisation)
# ---------------------------------------------------------------------------
def _num_or_na(x, nd=6):
    return NA if x is None else f"{x:.{nd}f}"


def _p_or_na(x):
    return NA if x is None else f"{x:.6g}"


def run_final(matrix: list[dict], series: dict, out_dir: Path = RESULTS_DIR) -> int:
    """Run the eight formal comparisons and write to out_dir (results/; called only with --run-final).

       out_dir is injectable so the output contract can be tested on synthetic data in a temp folder,
       without touching the real results/.
    """
    out_dir = Path(out_dir)
    h1 = run_family(matrix, series, "H1")
    h2 = run_family(matrix, series, "H2")
    out_dir.mkdir(parents=True, exist_ok=True)

    base_cols = ["comparison_id", "model_a", "model_b", "noise_type", "rho", "n",
                 "alternative", "mean_a", "sd_a", "mean_b", "sd_b", "mean_diff",
                 "ci_lo", "ci_hi", "ci_method", "t_statistic", "p_raw", "p_holm",
                 "correction_family", "correction_size", "cohens_dz", "n_win", "win_rate"]

    def write_family(rows, path):
        with path.open("w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(base_cols + ["test_role", "notes"])
            for r in rows:
                w.writerow([r["comparison_id"], r["model_a"], r["model_b"], r["noise_type"], r["rho"],
                            r["n"], r["alternative"], _num_or_na(r["mean_a"]), _num_or_na(r["sd_a"]),
                            _num_or_na(r["mean_b"]), _num_or_na(r["sd_b"]), _num_or_na(r["mean_diff"]),
                            _num_or_na(r["ci_lo"]), _num_or_na(r["ci_hi"]), r["ci_method"],
                            _num_or_na(r["t_statistic"], 4), _p_or_na(r["p_raw"]), _p_or_na(r["p_holm"]),
                            r["correction_family"], r["correction_size"],
                            _num_or_na(r["cohens_dz"], 4), f"{r['n_win']}/{r['n']}",
                            _num_or_na(r["win_rate"], 4), r["test_role"], "; ".join(r["notes"])])

    write_family(h1, out_dir / "confirmatory_H1_results.csv")
    write_family(h2, out_dir / "exploratory_H2_results.csv")

    # per-seed differences (model, condition and raw values included for independent tracing)
    with (out_dir / "paired_seed_differences.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["comparison_id", "hypothesis_family", "model_a", "model_b",
                    "noise_type", "rho", "seed", "value_a", "value_b", "diff_a_minus_b"])
        for r in h1 + h2:
            for seed, va, vb, dv in zip(r["seeds"], r["_values_a"], r["_values_b"], r["diffs"]):
                w.writerow([r["comparison_id"], r["hypothesis_family"], r["model_a"], r["model_b"],
                            r["noise_type"], r["rho"], seed,
                            f"{va:.10f}", f"{vb:.10f}", f"{dv:+.10f}"])

    # Wilcoxon auxiliary results (no correction)
    with (out_dir / "wilcoxon_auxiliary_results.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["comparison_id", "alternative", "statistic", "p_raw", "p_holm",
                    "test_role", "correction_applied", "zero_method", "method",
                    "n_zero_diff", "n_nonzero_diff", "estimable", "note"])
        for r in h1 + h2:
            wx = r["wilcoxon"]
            w.writerow([r["comparison_id"], wx["alternative"], _num_or_na(wx["statistic"], 4),
                        _p_or_na(wx["p_raw"]), NA, wx["test_role"],
                        str(wx["correction_applied"]).lower(), wx["zero_method"], wx["method"],
                        wx["n_zero_diff"], wx["n_nonzero_diff"], str(wx["estimable"]).lower(),
                        wx["note"]])

    summary = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "protocol": "reports/stage5_2c_final_v2/final_statistical_protocol.md",
        "n_seeds": len(SEEDS), "metric": METRIC,
        "families": {
            "H1": {"size": 5, "alternative": "greater", "correction": "Holm-Bonferroni m=5",
                   "comparisons": [{k: (None if isinstance(v, float) and not math.isfinite(v) else v)
                                    for k, v in {kk: r[kk] for kk in
                                                 ("comparison_id", "mean_diff", "p_raw", "p_holm",
                                                  "cohens_dz", "n_win")}.items()}
                                   for r in h1]},
            "H2": {"size": 3, "alternative": "two-sided", "correction": "Holm-Bonferroni m=3",
                   "comparisons": [{k: v for k, v in {kk: r[kk] for kk in
                                                      ("comparison_id", "mean_diff", "p_raw",
                                                       "p_holm", "cohens_dz", "n_win")}.items()}
                                   for r in h2]},
        },
        "wilcoxon_role": "auxiliary (no correction, p_holm = NA)",
    }
    (out_dir / "statistical_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    md = ["# Stage 5.2-C formal statistics", "",
          f"> generated at: {summary['generated_at']}", "> primary test = paired t; Wilcoxon = auxiliary (uncorrected).", ""]
    for fam, rows in (("H1 (confirmatory, one-sided, Holm m=5)", h1), ("H2 (exploratory, two-sided, Holm m=3)", h2)):
        md.append(f"## {fam}\n")
        md.append("| Comparison | Condition | mean diff | 95% CI | d_z | p_raw | p_holm | Win rate | Wilcoxon p |")
        md.append("|---|---|---|---|---|---|---|---|---|")
        for r in rows:
            md.append(f"| {r['comparison_id']} {r['model_a']} vs {r['model_b']} | "
                      f"{r['noise_type']} ρ={r['rho']} | {r['mean_diff']:+.4f} | "
                      f"[{_num_or_na(r['ci_lo'], 4)}, {_num_or_na(r['ci_hi'], 4)}] | "
                      f"{_num_or_na(r['cohens_dz'], 2)} | {_p_or_na(r['p_raw'])} | "
                      f"{_p_or_na(r['p_holm'])} | {r['n_win']}/{r['n']} | "
                      f"{_p_or_na(r['wilcoxon']['p_raw'])} |")
        md.append("")
    (out_dir / "final_statistics_report.md").write_text("\n".join(md), encoding="utf-8")

    print(f"formal statistics finished, written to {out_dir}")
    return 0


# ---------------------------------------------------------------------------
# 7. entry point
# ---------------------------------------------------------------------------
def main(argv: list[str] = None) -> int:
    ap = argparse.ArgumentParser(
        description="Stage 5.2-C Final v2 statistics entry point (dry run by default; --run-final for the formal run)")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--dry-run", action="store_true", help="validate only and run the H1a smoke test (default)")
    g.add_argument("--run-final", action="store_true", help="run the eight formal comparisons (needs manual approval)")
    ap.add_argument("--manifest", type=Path, default=MANIFEST)
    ap.add_argument("--matrix", type=Path, default=MATRIX)
    args = ap.parse_args(argv)

    try:
        require_scipy_alternative_support()
        matrix = load_matrix(args.matrix)
        rows = load_manifest(args.manifest)
        audit = audit_manifest(rows)
    except (ProtocolError, DataError) as exc:
        print(f"[STOP] {exc}")
        return 1

    if args.run_final:
        print("!! formal mode: results will be written to reports/stage5_2c_final_v2/results/")
        return run_final(matrix, audit["series"])

    return dry_run(matrix, audit["series"], audit, {"numpy": np.__version__})


if __name__ == "__main__":
    sys.exit(main())
