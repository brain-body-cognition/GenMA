"""Analytical noncentral-t power and replication-study sample-size planning.

The formulas concern a prospective independent study at fixed population
parameters, not posterior-predictive assurance or selected publication.
"""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from scipy.stats import nct, t as student_t
from scipy.special import ndtr


DESIGN_GROUPS = {
    "one_sample": ((0,),),
    "two_group": ((0,), (1,)),
    "paired": ((0, 1),),
    "between_2x2": ((0,), (1,), (2,), (3,)),
    "mixed_2x2": ((0, 1), (2, 3)),
    "within_2x2": ((0, 1, 2, 3),),
}


def _sample_sizes(design: str, n: int | Sequence[int]) -> np.ndarray:
    if design not in DESIGN_GROUPS:
        raise ValueError(f"Unknown design: {design!r}")
    k = len(DESIGN_GROUPS[design])
    raw = np.asarray(n, dtype=float)
    if raw.ndim == 0:
        raw = np.repeat(raw, k)
    if raw.shape != (k,) or not np.all(np.isfinite(raw)) or np.any(raw != np.floor(raw)) or np.any(raw < 2):
        raise ValueError(f"n must be an integer >=2 or {k} such group sizes")
    return raw.astype(int)


def design_information(design: str, n: int | Sequence[int]) -> tuple[float, int]:
    """Return (n_eff, error df) for the canonical unit-weight design contrast.

    A scalar n is observations in each independent group: participants for a
    one-sample/paired/within design, per cell for between_2x2, per between-group
    for mixed_2x2. A sequence supplies each group's own n. For designs with
    multiple independent groups the common contrast-error variance is pooled.
    """
    sizes = _sample_sizes(design, n)
    return float(1.0 / np.sum(1.0 / sizes)), int(np.sum(sizes - 1))


def _validate_power_inputs(n_eff, df, delta, kappa, alpha, alternative):
    for value, name in ((n_eff, "n_eff"), (df, "df"), (delta, "delta"), (kappa, "kappa")):
        if not np.all(np.isfinite(value)):
            raise ValueError(f"{name} must be finite")
    if np.any(np.asarray(n_eff) <= 0) or np.any(np.asarray(df) <= 0) or np.any(np.asarray(kappa) <= 0):
        raise ValueError("n_eff, df and kappa must be positive")
    if not np.isscalar(alpha) or not 0 < alpha < 1:
        raise ValueError("alpha must be between 0 and 1")
    if alternative not in ("two-sided", "greater", "less"):
        raise ValueError("alternative must be 'two-sided', 'greater' or 'less'")


def contrast_power(delta, kappa, n_eff, df, *, alpha: float = .05, alternative: str = "two-sided"):
    """Exact rejection probability for a noncentral-t statistic.

    Broadcasts NumPy array inputs; signed delta is outcome-scale effect,
    kappa is contrast error SD / outcome SD. The noncentrality is
    sqrt(n_eff) * delta / kappa. For two-sided tests, power includes
    both rejection tails.
    """
    _validate_power_inputs(n_eff, df, delta, kappa, alpha, alternative)
    delta,kappa,n_eff,df=np.broadcast_arrays(delta,kappa,n_eff,df)
    with np.errstate(over="ignore"):
        nc = np.sqrt(n_eff) * delta / kappa
    if alternative == "two-sided":
        c = student_t.isf(alpha / 2, df)
        value = nct.cdf(-c, df, nc) + nct.sf(c, df, nc)
    elif alternative == "greater":
        value = nct.sf(student_t.isf(alpha, df), df, nc)
    else:
        value = nct.cdf(student_t.ppf(alpha, df), df, nc)
    value=np.asarray(value,dtype=float)
    bad=~np.isfinite(value)
    if np.any(bad):
        # Independent conditional-normal evaluation when the special-function
        # routine is outside its numerical range.
        from .likelihood import chi_quad_matrix
        S,_,w=chi_quad_matrix(df[bad].ravel(),Q=101)
        nc_bad=nc[bad].ravel()[:,None]
        critical=student_t.isf(alpha/(2 if alternative=="two-sided" else 1),df[bad])[:,None]
        plus=np.sum(w*ndtr(nc_bad-critical*S),axis=1)
        minus=np.sum(w*ndtr(-nc_bad-critical*S),axis=1)
        value[bad]=plus+minus if alternative=="two-sided" else (plus if alternative=="greater" else minus)
    return np.clip(value, 0.0, 1.0)


def design_power(design: str, n: int | Sequence[int], delta: float, kappa: float, **kwargs):
    """Convenience power interface using participant/group counts."""
    n_eff, df = design_information(design, n)
    return contrast_power(delta, kappa, n_eff, df, **kwargs)


def required_sample_size(
    design: str, delta: float, kappa: float, *, target_power: float = .8,
    alpha: float = .05, alternative: str = "two-sided", max_n: int = 1_000_000,
) -> int:
    """Smallest equal per-group participant count achieving target power.

    A count is per independent group (e.g. total sample size for a paired or
    within design; four times the returned count for a between 2 x 2 design).
    Raises ValueError if the target cannot be reached within max_n.
    """
    if not 0 < target_power < 1:
        raise ValueError("target_power must lie between 0 and 1")
    if isinstance(max_n, bool) or not isinstance(max_n, (int, np.integer)) or max_n < 2:
        raise ValueError("max_n must be an integer >= 2")
    # Validate design, hypothesis, and units before searching.
    at_min = design_power(design, 2, delta, kappa, alpha=alpha, alternative=alternative)
    if at_min >= target_power:
        return 2
    if delta == 0 or (alternative == "greater" and delta < 0) or (alternative == "less" and delta > 0):
        raise ValueError("target power is unattainable for the specified effect and alternative")

    def enough(n):
        return design_power(design, n, delta, kappa, alpha=alpha, alternative=alternative) >= target_power
    lo, hi = 2, min(4, max_n)
    while hi < max_n and not enough(hi):
        lo, hi = hi, min(2 * hi, max_n)
    if not enough(hi):
        raise ValueError(f"target power is unattainable with n <= {max_n}")
    while hi - lo > 1:
        mid = (hi + lo) // 2
        if enough(mid):
            hi = mid
        else:
            lo = mid
    return hi


def paired_measurement_parameters(
    raw_effect: float, person_sd: float, correlation: float, trial_sd: float,
    trials_per_condition: int,
) -> tuple[float, float]:
    """Outcome-standardised effect and kappa under a simple measurement model.

    Stable condition means have equal person_sd and correlation. Independent
    trial errors have common trial_sd and are independent of person effects.
    Averaging m independent trials per condition adds trial_sd²/m to each
    diagonal of the covariance matrix; the stable off-diagonal is unchanged.
    """
    vals = np.asarray([raw_effect, person_sd, correlation, trial_sd, trials_per_condition], dtype=float)
    if not np.all(np.isfinite(vals)) or person_sd < 0 or trial_sd < 0 or not -1 <= correlation <= 1:
        raise ValueError("Invalid measurement parameters")
    if trials_per_condition < 1 or trials_per_condition != int(trials_per_condition):
        raise ValueError("trials_per_condition must be a positive integer")
    variance = person_sd**2 + trial_sd**2 / trials_per_condition
    contrast_variance = 2 * (person_sd**2 * (1-correlation) + trial_sd**2 / trials_per_condition)
    if variance <= 0 or contrast_variance <= 0:
        raise ValueError("Outcome and contrast variances must be positive")
    return float(raw_effect / np.sqrt(variance)), float(np.sqrt(contrast_variance / variance))
