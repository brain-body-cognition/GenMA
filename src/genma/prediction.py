"""Predict a new, unselected experiment from joint GenMA posterior draws.

Fixed-parameter power describes a scientifically specified effect and design;
predictive assurance averages over uncertain effects, heterogeneity and (when
not specified by the user) a new study's error ratio kappa. Replication
prediction excludes the publication bias adjustment from the new study.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.special import expit, ndtr
from scipy.stats import nct, t as student_t

from .likelihood import gh_quad_nodes, chi_quad_matrix

_DESIGN_CLASSES = {
    "two_group": "fixed",
    "between_2x2": "fixed",
    "one_sample": "fixed",
    "paired": "paired",
    "mixed_2x2": "paired",
    "within_2x2": "within_2x2",
}
_MAX_KAPPA_SQ = {"paired": 4.0, "within_2x2": 16.0}


def _draws(fit_or_draws: dict | pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    draws = fit_or_draws.get("posterior_draws") if isinstance(fit_or_draws, dict) else fit_or_draws
    if not isinstance(draws, pd.DataFrame) or draws.empty:
        raise ValueError("Supply a fit with retained posterior_draws or a nonempty DataFrame.")
    if not {"mu", "tau"}.issubset(draws.columns):
        raise ValueError("Posterior draws must contain jointly sampled mu and tau.")
    weights = draws["draw_weight"].to_numpy(float) if "draw_weight" in draws else np.ones(len(draws))
    if not np.all(np.isfinite(weights)) or np.any(weights < 0.0) or not np.sum(weights) > 0.0:
        raise ValueError("Draw weights must be finite, nonnegative and have positive total weight.")
    keep = weights > 0
    draws, weights = draws.loc[keep].reset_index(drop=True), weights[keep]
    if not np.all(np.isfinite(draws[["mu", "tau"]])) or np.any(draws["tau"] < 0.0):
        raise ValueError("Positive-weight mu/tau draws must be finite, and tau nonnegative.")
    return draws, weights / weights.sum()


def _design_inputs(draws: pd.DataFrame, design: str, n_eff: float, df: float,
                   kappa: float | None, alpha: float, alternative: str):
    if design not in _DESIGN_CLASSES:
        raise ValueError(f"Unknown design: {design!r}")
    if not np.isfinite(n_eff) or n_eff <= 0 or not np.isfinite(df) or df <= 0:
        raise ValueError("n_eff and df must be positive finite numbers.")
    if not 0 < alpha < 1:
        raise ValueError("alpha must be strictly between 0 and 1.")
    if alternative not in {"two-sided", "greater", "less"}:
        raise ValueError("alternative must be 'two-sided', 'greater' or 'less'.")
    kclass = _DESIGN_CLASSES[design]
    if kappa is None and kclass == "fixed":
        kappa = 1.0
    if kappa is not None:
        maximum = np.sqrt(_MAX_KAPPA_SQ[kclass]) if kclass != "fixed" else 1.0
        if not np.isfinite(kappa) or not 0 < kappa <= maximum:
            raise ValueError(f"kappa must lie in (0, {maximum}] for {design}.")
        if kclass == "fixed" and kappa != 1.0:
            raise ValueError("Fixed-kappa designs require kappa=1 in the current model.")
        return kappa, None, None, None
    # Both class-specific hyperparameters are required. A posterior from an
    # unrelated design class cannot be transported without an explicit kappa.
    m_col, s_col = f"m_eta_{kclass}", f"s_eta_{kclass}"
    if not {m_col, s_col}.issubset(draws.columns):
        raise ValueError(f"No posterior for {kclass} error-ratio distribution; specify kappa.")
    m, s = draws[m_col].to_numpy(float), draws[s_col].to_numpy(float)
    if not np.all(np.isfinite(m)) or not np.all(np.isfinite(s)) or np.any(s < 0):
        raise ValueError("Positive-weight kappa hyperparameter draws must be finite, with s_eta >= 0.")
    return None, m, s, _MAX_KAPPA_SQ[kclass]


def predict_replication(
    fit_or_draws: dict | pd.DataFrame,
    design: str,
    n_eff: float,
    df: float,
    *,
    kappa: float | None = None,
    alpha: float = 0.05,
    alternative: str = "two-sided",
    Q_h: int = 31,
    predictive_draws: int = 10000,
    seed: int = 20261209,
) -> dict:
    """Predict an independent prospective replicate under the fitted model.

    Give effective sample size and error df for the future design, and optionally
    its true error ratio. Otherwise, paired/mixed or repeated 2×2 kappa is
    integrated over the fitted population distribution conditional on each joint
    posterior draw. No mean-correlation or median-kappa shortcut is used.

    Assurance is the posterior probability of a significant future test under
    the requested alternative. We integrate the new true effect analytically,
    and the new logit-kappa distribution by Gauss-Hermite quadrature; posterior
    particles carry their model-probability weights. For intervals and full
    predictive samples, we draw one new true effect, kappa, and t per resampled
    joint particle. All outputs concern a new study before any publication
    selection; PET/PEESE bias terms are not part of the generated true effect.

    Returns scalar assurance, each tail probability, true-effect and t predictive
    summaries and the retained joint predictive draws. No point estimate of
    kappa or mu is substituted, so assurance is distinct from classical power.
    """
    draws, weights = _draws(fit_or_draws)
    kappa, m_eta, s_eta, max_k_sq = _design_inputs(draws, design, n_eff, df, kappa, alpha, alternative)
    if not isinstance(Q_h, (int, np.integer)) or Q_h < 1:
        raise ValueError("Q_h must be a positive integer.")
    if not isinstance(predictive_draws, (int, np.integer)) or predictive_draws < 1:
        raise ValueError("predictive_draws must be a positive integer.")

    mu, tau = draws["mu"].to_numpy(float), draws["tau"].to_numpy(float)
    if kappa is None:
        z, _, w = gh_quad_nodes(Q_h)
        eta = m_eta[:, None] + s_eta[:, None] * z[None, :]
        k = np.sqrt(np.maximum(max_k_sq * expit(eta), np.finfo(float).tiny))
    else:
        k = np.full((len(draws), 1), kappa)
        w = np.array([1.0])

    # Let U be sqrt(chi-square_df/df). Marginalising the future true effect
    # delta ~ N(mu,tau^2), T=(sqrt(n_eff)/kappa*delta + Z)/U equals
    # sd * noncentral_t(df, nc/sd), where Z ~ N(0,1) independently.
    nc = np.sqrt(n_eff) * mu[:, None] / k
    sd = np.hypot(1.0, np.sqrt(n_eff) * tau[:, None] / k)
    critical = student_t.ppf(1.0 - alpha / (2.0 if alternative == "two-sided" else 1.0), df)
    p_greater = nct.sf(critical / sd, df, nc / sd)
    p_less = nct.cdf(-critical / sd, df, nc / sd)
    # SciPy's noncentral-t kernel can return NaN for extreme noncentralities,
    # which occur at the far Gauss-Hermite nodes of broad kappa draws. Recompute
    # those entries directly from the independent Normal/chi-square sampling law.
    bad = ~np.isfinite(p_greater) | ~np.isfinite(p_less)
    if np.any(bad):
        scales, _, weights_s = chi_quad_matrix(np.array([df]), Q=101)
        scales, weights_s = scales[0], weights_s[0]
        m = nc[bad] / sd[bad]
        c = critical / sd[bad]
        p_greater[bad] = ndtr(m[:,None]-c[:,None]*scales) @ weights_s
        p_less[bad] = ndtr(-m[:,None]-c[:,None]*scales) @ weights_s
    if not np.all(np.isfinite(p_greater)) or not np.all(np.isfinite(p_less)):
        raise FloatingPointError("Noncentral-t conditional tail calculation failed.")
    probabilities = {
        "p_significant_positive": float(np.sum(weights[:, None] * w[None, :] * p_greater)),
        "p_significant_negative": float(np.sum(weights[:, None] * w[None, :] * p_less)),
    }
    assurance = (sum(probabilities.values()) if alternative == "two-sided"
                 else probabilities["p_significant_positive" if alternative == "greater"
                                    else "p_significant_negative"])

    rng = np.random.default_rng(seed)
    i = rng.choice(len(draws), size=predictive_draws, p=weights)
    delta = rng.normal(mu[i], tau[i])
    if kappa is None:
        eta = rng.normal(m_eta[i], s_eta[i])
        k_new = np.sqrt(np.maximum(max_k_sq * expit(eta), np.finfo(float).tiny))
    else:
        k_new = np.full(predictive_draws, kappa)
    t_new = (np.sqrt(n_eff) * delta / k_new + rng.normal(size=predictive_draws)) / np.sqrt(
        rng.chisquare(df, predictive_draws) / df
    )
    future = pd.DataFrame({"posterior_index": i, "delta": delta, "kappa": k_new, "t": t_new})
    if "model_id" in draws:
        future["model_id"] = draws["model_id"].to_numpy()[i]

    def interval(x):
        return tuple(float(v) for v in np.quantile(x, [0.025, 0.5, 0.975]))

    return {
        "assurance": float(np.clip(assurance, 0.0, 1.0)),
        **probabilities,
        "delta_mean": float(np.mean(mu @ weights)),
        "delta_interval": interval(delta),
        "kappa_interval": interval(k_new),
        "t_interval": interval(t_new),
        "alpha": alpha,
        "alternative": alternative,
        "design": design,
        "n_eff": n_eff,
        "df": df,
        "predictive_draws": future,
    }
