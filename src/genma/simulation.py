"""Study generator extracted from the research simulations of 2 x 2 designs.

The covariance bank and the batch runner belong to the research project.
See docs/model.md for inputs and the assumptions of this generator.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t as student_t

C_INT = np.array([1.0, -1.0, -1.0, 1.0])


def load_covariance_bank(csv_path: Path) -> list[dict]:
    df = pd.read_csv(csv_path)
    bank = []
    for _, row in df.iterrows():
        sds = np.array([row["sd_a1b1"], row["sd_a1b2"], row["sd_a2b1"], row["sd_a2b2"]], dtype=float)
        R = np.array([
            [1.0, row["r_12"], row["r_13"], row["r_14"]],
            [row["r_12"], 1.0, row["r_23"], row["r_24"]],
            [row["r_13"], row["r_23"], 1.0, row["r_34"]],
            [row["r_14"], row["r_24"], row["r_34"], 1.0],
        ], dtype=float)
        Sigma = np.outer(sds, sds) * R
        if np.linalg.eigvalsh(Sigma).min() <= 1e-12:
            continue
        s_rms = float(np.sqrt(np.mean(sds ** 2)))
        r_bar = float((row["r_12"] + row["r_13"] + row["r_14"] + row["r_23"] + row["r_24"] + row["r_34"]) / 6.0)
        dom = row["outcome_type"]
        dom_grp = "rt" if "Response time" in dom else ("accuracy" if ("Accuracy" in dom or "Choice" in dom) else "other")
        bank.append({
            "Sigma": Sigma / (s_rms ** 2),  # unit RMS outcome SD so delta is directly in outcome SDs
            "sds_norm": sds / s_rms,
            "r_bar": r_bar,
            "r_12": float(row["r_12"]),
            "r_34": float(row["r_34"]),
            "domain": dom_grp,
            "true_kappa_2x2": float(np.sqrt(C_INT @ (Sigma / (s_rms ** 2)) @ C_INT)),
        })
    return bank


def simulate_one_study(rng: np.random.Generator, design: str, mu_true: float, tau_true: float, mat: dict, retain: float) -> dict:
    if design not in ("between_2x2", "mixed_2x2", "within_2x2"):
        raise ValueError(f"Unsupported legacy design: {design!r}")
    if not 0 <= retain <= 1 or not np.isfinite(mu_true) or not np.isfinite(tau_true) or tau_true < 0:
        raise ValueError("Invalid generating parameters or retention probability")
    Sigma = mat["Sigma"]
    sds = mat["sds_norm"]
    attempts = 0
    while True:
        attempts += 1
        if attempts > 100_000:
            raise RuntimeError("No retained study after 100000 attempts")
        delta_i = float(rng.normal(mu_true, tau_true))
        mu4 = np.array([0.0, 0.0, 0.0, delta_i])

        if design == "between_2x2":
            n_cell = int(rng.integers(16, 36))
            cells = [rng.normal(mu4[j], sds[j], size=n_cell) for j in range(4)]
            c_bar = float(cells[0].mean() - cells[1].mean() - cells[2].mean() + cells[3].mean())
            s_pool = float(np.sqrt(np.mean([c.var(ddof=1) for c in cells])))
            n_eff = float((4.0 / n_cell) ** (-1.0))
            df_val = float(4 * (n_cell - 1))
            t_val = c_bar / (s_pool / np.sqrt(n_eff))
            khat_full = np.nan
        elif design == "mixed_2x2":
            n_grp = int(rng.integers(18, 41))
            X1 = rng.multivariate_normal(mu4[:2], Sigma[:2, :2], size=n_grp)
            X2 = rng.multivariate_normal(mu4[2:], Sigma[2:, 2:], size=n_grp)
            d1, d2 = X1[:, 1] - X1[:, 0], X2[:, 1] - X2[:, 0]
            c_bar = float(d2.mean() - d1.mean())
            s_d = float(np.sqrt(0.5 * (d1.var(ddof=1) + d2.var(ddof=1))))
            s_ref = float(np.sqrt(0.25 * (X1.var(axis=0, ddof=1).sum() + X2.var(axis=0, ddof=1).sum())))
            n_eff = float((2.0 / n_grp) ** (-1.0))
            df_val = float(2 * (n_grp - 1))
            t_val = c_bar / (s_d / np.sqrt(n_eff))
            khat_full = float(np.clip(s_d / s_ref, 0.05, 1.98))
        else:  # within_2x2
            N = int(rng.integers(16, 41))
            X = rng.multivariate_normal(mu4, Sigma, size=N)
            cs = X @ C_INT
            c_bar = float(cs.mean())
            s_c = float(cs.std(ddof=1))
            s_ref = float(np.sqrt(np.mean(X.var(axis=0, ddof=1))))
            n_eff = float(N)
            df_val = float(N - 1)
            t_val = c_bar / (s_c / np.sqrt(n_eff))
            khat_full = float(np.clip(s_c / s_ref, 0.05, 3.95))

        p_two = float(2.0 * (1.0 - student_t.cdf(abs(t_val), df_val)))
        if retain >= 1.0 or p_two < 0.05 or rng.random() < retain:
            break

    J = 1.0 - 3.0 / (4.0 * df_val - 1.0)
    # Test-aligned raw standardised score: g_test = J * t / sqrt(n_eff)
    g_test = J * t_val / np.sqrt(n_eff)
    v_test = (J ** 2) * (1.0 / n_eff + ((t_val / np.sqrt(n_eff)) ** 2) / (2.0 * (df_val + 1.0)))

    # Conventional r = .50 outcome-scale conversion
    k_cs50 = 1.0 if design == "between_2x2" else (1.0 if design == "mixed_2x2" else np.sqrt(2.0))
    g_cs50 = g_test * k_cs50
    v_cs50 = (k_cs50 ** 2) * v_test

    # Oracle mean-correlation conversion
    r_m = 0.5 * (mat["r_12"] + mat["r_34"]) if design == "mixed_2x2" else mat["r_bar"]
    k_rm = 1.0 if design == "between_2x2" else (
        np.sqrt(2.0 * max(1e-4, 1.0 - r_m)) if design == "mixed_2x2" else 2.0 * np.sqrt(max(1e-4, 1.0 - r_m))
    )
    g_rmean = g_test * k_rm
    v_rmean = (k_rm ** 2) * v_test

    return {
        "design": design,
        "n_eff": n_eff,
        "df": df_val,
        "t": t_val,
        "khat_full": khat_full,
        "khat": khat_full,
        "delta_true": delta_i,
        "mu_true": mu_true,
        "tau_true": tau_true,
        "retain": retain,
        "attempts": attempts,
        "population_covariance": tuple(tuple(x) for x in Sigma),
        "n_groups": ((n_cell,) * 4 if design == "between_2x2" else ((n_grp,) * 2 if design == "mixed_2x2" else (N,))),
        "g_naive": g_test,
        "se_naive": np.sqrt(v_test),
        "g_cs50": g_cs50,
        "se_cs50": np.sqrt(v_cs50),
        "g_rmean": g_rmean,
        "se_rmean": np.sqrt(v_rmean),
        "J": J,
        "v_test": v_test,
    }


# Canonical contrast weights, in the same cell order as load_covariance_bank.
C_PAIRED = np.array([-1.0, 1.0])
_CONTRASTS = {
    "one_sample": np.array([1.0]),
    "two_group": C_PAIRED,
    "paired": C_PAIRED,
    "between_2x2": C_INT,
    "mixed_2x2": C_INT,
    "within_2x2": C_INT,
}


def simulate_study(
    rng: np.random.Generator, design: str, n: int | list[int] | tuple[int, ...],
    covariance: np.ndarray, mu_true: float, tau_true: float = 0.0, *,
    retain: float = 1.0, alpha: float = .05, alternative: str = "two-sided",
    max_attempts: int = 100_000, return_participants: bool = False,
) -> dict:
    """Generate one estimator-ready, independent study.

    n is the number of participants in each independent group, or a sequence of
    per-group counts. Covariance is on the raw cell outcome scale; only blocks
    within the same independent group are sampled jointly. A single latent
    study effect delta ~ N(mu_true, tau_true²) is in pooled RMS outcome SDs.
    Independent group contributions to the reference are weighted by group
    residual df; repeated conditions within a group receive equal weights.
    Cell means are positioned along the canonical contrast to give that delta.

    In designs with independent groups the t statistic uses a common pooled
    contrast error variance. Unequal group error variances are allowed as a
    stress test of the common-variance likelihood assumption. Repeated designs
    report khat from the pooled contrast error SD and the RMS cell sample SD.
    No observed kappa is reported for fixed-class independent designs.

    Selection retains significant tests and otherwise retains with probability
    retain. Rejected simulations are re-drawn, including the study effect.
    """
    from .power import DESIGN_GROUPS, _sample_sizes, design_information

    sizes = _sample_sizes(design, n)
    n_eff, df_val = design_information(design, sizes)
    groups = DESIGN_GROUPS[design]
    weights = _CONTRASTS[design]
    c = len(weights)
    Sigma = np.asarray(covariance, dtype=float)
    if c == 1 and Sigma.ndim == 0:
        Sigma = Sigma.reshape(1, 1)
    if Sigma.shape != (c, c) or not np.all(np.isfinite(Sigma)) or not np.allclose(Sigma, Sigma.T):
        raise ValueError(f"covariance must be a finite symmetric {c} by {c} matrix")
    if np.linalg.eigvalsh(Sigma).min() <= 0:
        raise ValueError("covariance must be positive definite")
    if not np.isfinite(mu_true) or not np.isfinite(tau_true) or tau_true < 0:
        raise ValueError("mu_true must be finite and tau_true must be finite and non-negative")
    if not 0 <= retain <= 1 or not 0 < alpha < 1:
        raise ValueError("retain must be in [0, 1] and alpha in (0, 1)")
    if alternative not in ("two-sided", "greater", "less"):
        raise ValueError("alternative must be 'two-sided', 'greater' or 'less'")
    if not isinstance(max_attempts, (int, np.integer)) or max_attempts < 1:
        raise ValueError("max_attempts must be a positive integer")

    sigma_ref = float(np.sqrt(sum((ng-1)*np.mean(np.diag(Sigma)[list(g)])
                                  for g,ng in zip(groups,sizes))/df_val))
    error_variances = np.array([
        weights[list(g)] @ Sigma[np.ix_(g, g)] @ weights[list(g)] for g in groups
    ])
    # Signs of unit group contrasts are already encoded in weights. For
    # heterogeneous groups, define the actual variance of the contrast mean.
    true_kappa = float(np.sqrt(n_eff * np.sum(error_variances / sizes)) / sigma_ref)
    fixed = design in ("one_sample", "two_group", "between_2x2")

    for attempt in range(1, max_attempts + 1):
        delta = float(rng.normal(mu_true, tau_true))
        means = weights * (delta * sigma_ref / (weights @ weights))
        sampled_groups = [rng.multivariate_normal(means[list(g)], Sigma[np.ix_(g, g)], size=ng)
                          for g, ng in zip(groups, sizes)]
        contrast_groups = [x @ weights[list(g)] for x, g in zip(sampled_groups, groups)]
        contrast_mean = float(sum(x.mean() for x in contrast_groups))
        s_error = float(np.sqrt(sum((ng-1)*x.var(ddof=1) for x, ng in zip(contrast_groups, sizes))/df_val))
        s_ref = float(np.sqrt(sum((ng-1)*x.var(axis=0,ddof=1).mean()
                                  for ng,x in zip(sizes,sampled_groups))/df_val))
        if s_error <= 0 or s_ref <= 0:
            continue
        t_val = contrast_mean * np.sqrt(n_eff) / s_error
        if alternative == "two-sided":
            p = float(2 * student_t.sf(abs(t_val), df_val))
        elif alternative == "greater":
            p = float(student_t.sf(t_val, df_val))
        else:
            p = float(student_t.cdf(t_val, df_val))
        if p < alpha or retain == 1 or rng.random() < retain:
            break
    else:
        raise RuntimeError(f"No retained study after {max_attempts} attempts")
    k_observed = np.nan if fixed else s_error / s_ref
    row = {
        "design": design, "kappa_class": "fixed" if fixed else ("within_2x2" if c == 4 and len(groups) == 1 else "paired"),
        "n_eff": n_eff, "df": df_val, "t": float(t_val), "khat": k_observed,
        "khat_full": k_observed, "d_obs": contrast_mean / s_ref,
        "n_groups": tuple(int(x) for x in sizes), "n_total": int(sizes.sum()),
        "mu_true": mu_true, "tau_true": tau_true, "delta_true": delta,
        "kappa_true": true_kappa, "sigma_ref_true": sigma_ref,
        "contrast_mean": contrast_mean, "s_error": s_error, "s_ref": s_ref,
        "population_means": tuple(means), "population_covariance": tuple(tuple(x) for x in Sigma),
        "group_contrast_variances": tuple(error_variances), "p": p, "alpha": alpha,
        "alternative": alternative, "retain": retain, "attempts": attempt,
    }
    if return_participants:
        row["participants"] = tuple(sampled_groups)
    return row


def simulate_studies(rng: np.random.Generator, specs: list[dict]) -> pd.DataFrame:
    """Simulate independent studies from explicit dictionaries of simulate_study inputs."""
    return pd.DataFrame([simulate_study(rng, **spec) for spec in specs])
