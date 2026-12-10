"""Identification diagnostics and prior-shift comparisons for design sensitivity."""
from __future__ import annotations

import numpy as np
import pandas as pd


def kappa_counts(blocks: dict[str, dict]) -> dict[str, int]:
    """Count observed and latent sensitivity ratios in validated likelihood blocks.

    Fixed-scale rows, including one-sample tests, have kappa=1 by definition;
    they are not observations of paired/factorial sensitivity. The tk and ck
    modes carry a reported or algebraically reconstructed sensitivity ratio.
    """
    out = {"n_kappa_fixed": 0}
    fixed = blocks.get("fixed", {})
    out["n_kappa_fixed"] = int(fixed.get("n_studies", 0) + sum(
        b["n_studies"] for b in fixed.get("other_modes", {}).values()
    ))
    for cls in ("paired", "within_2x2"):
        modes = blocks.get(cls, {}).get("modes", {})
        measured = sum(b["n_studies"] for key, b in modes.items() if key in ("tk", "ck"))
        latent = sum(b["n_studies"] for key, b in modes.items() if key not in ("tk", "ck"))
        out[f"n_{cls}_kappa_measured"] = int(measured)
        out[f"n_{cls}_kappa_latent"] = int(latent)
        out[f"n_{cls}_kappa_total"] = int(measured + latent)
    return out


def fit_kappa_prior_sensitivity(
    df: pd.DataFrame,
    *,
    kappa_class: str = "paired",
    shifts: tuple[float, ...] = (-1., 0., 1.),
    prior_map: dict[str, str] | None = None,
    method: str = "fast",
    seed: int = 20261209,
    fit_kwargs: dict | None = None,
) -> pd.DataFrame:
    """Compare otherwise identical fits with shifted logit-kappa prior centres.

    For the selected sensitivity class, each shift adds to the empirical
    hyperprior centre m_mean, not to kappa or to the outcome-scale effect.
    Hyperprior spreads and every other prior, likelihood and fit setting remain
    unchanged. Fast fits are deterministic; Bayesian fits use the same seed
    for each prior scenario to make their Monte Carlo comparison reproducible.

    This is an identification check, particularly for paired test-only
    reports where the statistic directly informs delta/kappa rather than both
    parameters separately. Returns one row per prior, with explicit prior
    settings, measured/latent ratio counts, and effect estimates.
    """
    from .likelihood import EMPIRICAL_KAPPA_PRIORS, fit_re_mle, prepare_studies

    if kappa_class not in ("paired", "within_2x2"):
        raise ValueError("kappa_class must be 'paired' or 'within_2x2'")
    if method not in ("fast", "bayesian"):
        raise ValueError("method must be 'fast' or 'bayesian'")
    levels = np.asarray(shifts, dtype=float)
    if levels.ndim != 1 or len(levels) < 2 or not np.isfinite(levels).all() or len(set(levels)) != len(levels):
        raise ValueError("shifts must contain at least two distinct finite values")
    blocks = prepare_studies(df)
    if kappa_class not in blocks:
        raise ValueError(f"No active {kappa_class!r} sensitivity class")
    mapping = dict(prior_map or {"paired": "broad_paired", "within_2x2": "broad_2x2"})
    if kappa_class not in mapping or mapping[kappa_class] not in EMPIRICAL_KAPPA_PRIORS:
        raise ValueError(f"Missing or unknown prior for {kappa_class!r}")
    prior = EMPIRICAL_KAPPA_PRIORS[mapping[kappa_class]]
    kwargs = dict(fit_kwargs or {})
    reserved = {"prior_map", "prior_overrides", "seed", "retain_draws"}
    if reserved.intersection(kwargs):
        raise ValueError(f"Do not include {sorted(reserved.intersection(kwargs))} in fit_kwargs")
    if method == "fast" and not kwargs.get("use_prior_penalties", True):
        raise ValueError("Fast prior sensitivity requires use_prior_penalties=True")
    if method == "bayesian":
        from .smc import fit_contrast_robma

    counts = kappa_counts(blocks)
    rows = []
    for shift in levels:
        centre = float(prior["m_mean"] + shift)
        overrides = {kappa_class: {"m_mean": centre}}
        if method == "fast":
            fit = fit_re_mle(df, prior_map=mapping, prior_overrides=overrides, **kwargs)
            keys = ("mu_hat", "tau_hat", "converged", f"{kappa_class}_median_kappa")
        else:
            fit = fit_contrast_robma(df, prior_map=mapping, prior_overrides=overrides,
                                    seed=seed, retain_draws=False, **kwargs)
            keys = ("mu_mean", "mu_lower", "mu_upper", "BF10_effect", "BF_heterogeneity",
                    "P_selection", "P_no_adjustment", f"kappa_{kappa_class}_median")
        rows.append({"method": method, "kappa_class": kappa_class,
                     "prior_name": mapping[kappa_class], "prior_shift": float(shift),
                     "prior_m_mean": centre, "prior_m_sd": float(prior["m_sd"]),
                     "prior_s_scale": float(prior["s_scale"]),
                     "seed": seed if method == "bayesian" else None,
                     "n_studies": len(df), **counts, **{k: fit[k] for k in keys}})
    return pd.DataFrame(rows)
