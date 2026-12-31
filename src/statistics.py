"""Participant-level statistical inference utilities:
20,000-draw percentile bootstrap CIs, exact two-sided Wilcoxon signed-rank tests,
and Holm-Bonferroni step-down multiplicity correction.
"""

from __future__ import annotations

import itertools
import numpy as np
from scipy.stats import rankdata


def bootstrap_mean_ci(
    values: np.ndarray,
    n_draws: int = 20000,
    alpha: float = 0.05,
    seed: int = 20260315,
) -> tuple[float, float, float]:
    """Return (mean, ci_low, ci_high) via participant-percentile bootstrap (PCG64)."""
    arr = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_draws, len(arr)))
    boot_means = arr[idx].mean(axis=1)
    lo = float(np.percentile(boot_means, 100.0 * alpha / 2.0))
    hi = float(np.percentile(boot_means, 100.0 * (1.0 - alpha / 2.0)))
    return float(arr.mean()), lo, hi


def exact_wilcoxon_p(diffs: np.ndarray, tol: float = 1e-12) -> float:
    """Exact two-sided Wilcoxon signed-rank p-value via exhaustive sign-flip enumeration."""
    d = np.asarray(diffs, dtype=np.float64)
    nz = d[np.abs(d) > tol]
    n = len(nz)
    if n == 0:
        return 1.0
    ranks = rankdata(np.abs(nz))
    obs_w = float(np.sum(ranks[nz > 0]))
    total_w = float(np.sum(ranks))
    obs_stat = min(obs_w, total_w - obs_w)
    extreme = 0
    for signs in itertools.product((0, 1), repeat=n):
        w = float(np.dot(ranks, signs))
        if min(w, total_w - w) <= obs_stat + tol:
            extreme += 1
    return min(1.0, extreme / float(2 ** n))


def holm_bonferroni(p_values: list[float]) -> list[float]:
    """Apply Holm-Bonferroni step-down adjustment preserving original ordering."""
    m = len(p_values)
    order = np.argsort(p_values)
    adjusted = np.zeros(m, dtype=np.float64)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = (m - rank) * p_values[idx]
        running_max = max(running_max, val)
        adjusted[idx] = min(1.0, running_max)
    return adjusted.tolist()
