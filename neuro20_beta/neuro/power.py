"""
Tier 3 — Power Analysis Module (PRD §25)

Effect size estimation and sample size guidance for longitudinal analytics.
Informs data collection strategy and prevents premature statistical claims.

All outputs are informational planning estimates, not confirmatory statistics.
"""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np


# ---------------------------------------------------------------------------
# 25.3  Effect size estimation
# ---------------------------------------------------------------------------

def estimate_effect_size(
    pre: Sequence[float],
    post: Sequence[float],
) -> dict:
    """
    Compute paired Cohen's d effect size from pre/post measurement arrays.

    Parameters
    ----------
    pre, post : array-like
        Paired measurements (same length, one per subject or session).

    Returns
    -------
    dict with keys: cohens_d, n_pairs, mean_diff, sd_diff, pooled_sd,
                    interpretation, ci_lower, ci_upper, note.

    Raises
    ------
    ValueError
        If arrays differ in length or fewer than 2 pairs.
    """
    pre_arr = np.asarray(pre, dtype=float)
    post_arr = np.asarray(post, dtype=float)

    if pre_arr.shape != post_arr.shape:
        raise ValueError(
            f"pre and post must have same shape; got {pre_arr.shape} vs {post_arr.shape}."
        )
    n = len(pre_arr)
    if n < 2:
        raise ValueError(f"Need at least 2 pairs; got {n}.")

    diffs = post_arr - pre_arr
    mean_diff = float(np.mean(diffs))
    sd_diff = float(np.std(diffs, ddof=1))

    sd_pre = float(np.std(pre_arr, ddof=1))
    sd_post = float(np.std(post_arr, ddof=1))
    pooled_sd = float(np.sqrt((sd_pre ** 2 + sd_post ** 2) / 2))

    # Paired Cohen's d (d_z)
    cohens_d = mean_diff / sd_diff if sd_diff > 0 else 0.0

    # Approximate 95 % CI (Hedges & Olkin)
    se_d = math.sqrt(1 / n + cohens_d ** 2 / (2 * n))
    ci_lower = cohens_d - 1.96 * se_d
    ci_upper = cohens_d + 1.96 * se_d

    abs_d = abs(cohens_d)
    if abs_d < 0.2:
        interpretation = "negligible"
    elif abs_d < 0.5:
        interpretation = "small"
    elif abs_d < 0.8:
        interpretation = "medium"
    elif abs_d < 1.2:
        interpretation = "large"
    else:
        interpretation = "very_large"

    return {
        "cohens_d": cohens_d,
        "n_pairs": n,
        "mean_diff": mean_diff,
        "sd_diff": sd_diff,
        "pooled_sd": pooled_sd,
        "interpretation": interpretation,
        "ci_lower": float(ci_lower),
        "ci_upper": float(ci_upper),
        "note": "Planning estimate only. Not confirmatory.",
    }


# ---------------------------------------------------------------------------
# 25.4  Power curve
# ---------------------------------------------------------------------------

def compute_power_curve(
    effect_size: float,
    alpha: float = 0.05,
    power_targets: list[float] | None = None,
) -> dict:
    """
    Compute required sample sizes (paired t-test, normal approximation).

    Parameters
    ----------
    effect_size : float  (positive)
    alpha : float        (two-sided)
    power_targets : list[float] or None

    Returns
    -------
    dict with keys: effect_size, alpha, power_targets, required_n, note.
    """
    if effect_size <= 0:
        raise ValueError(f"effect_size must be > 0; got {effect_size}.")
    if not (0 < alpha < 1):
        raise ValueError(f"alpha must be in (0, 1); got {alpha}.")

    if power_targets is None:
        power_targets = [0.70, 0.80, 0.90, 0.95]

    from scipy.stats import norm
    z_alpha = norm.ppf(1 - alpha / 2)

    required_n: dict[str, int] = {}
    for power in sorted(power_targets):
        if not (0 < power < 1):
            continue
        z_beta = norm.ppf(power)
        n_raw = ((z_alpha + z_beta) / effect_size) ** 2
        required_n[f"power_{int(power * 100):02d}"] = max(2, math.ceil(n_raw))

    return {
        "effect_size": effect_size,
        "alpha": alpha,
        "power_targets": power_targets,
        "required_n": required_n,
        "note": (
            "Sample sizes are planning estimates based on normal approximation "
            "to paired t-test. Not suitable for confirmatory justification "
            "without simulation validation."
        ),
    }


# ---------------------------------------------------------------------------
# Convenience
# ---------------------------------------------------------------------------

def power_summary_for_metric(
    pre: Sequence[float],
    post: Sequence[float],
    metric_name: str = "unnamed",
    alpha: float = 0.05,
) -> dict:
    """Combined effect size + power curve for a single metric."""
    es = estimate_effect_size(pre, post)
    abs_d = abs(es["cohens_d"])

    if abs_d > 0:
        pc = compute_power_curve(abs_d, alpha=alpha)
    else:
        pc = {
            "effect_size": 0.0, "alpha": alpha,
            "power_targets": [0.70, 0.80, 0.90, 0.95],
            "required_n": {},
            "note": "Effect size is zero; power analysis not meaningful.",
        }

    return {"metric_name": metric_name, "effect_size": es, "power_curve": pc}