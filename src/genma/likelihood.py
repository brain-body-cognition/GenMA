"""Exact (t, kappa) marginal likelihood, quadrature, and baseline estimators."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, gammaln, logit, logsumexp, ndtr
from scipy.stats import norm, t as student_t, chi2

from .reporting import censored_intervals, validate_intervals, reporting_bins, exact_reporting_logprob
from .exact_modes import joint_loglik_backend
from .diagnostics import kappa_counts

LOG_2PI = float(np.log(2.0 * np.pi))

# Empirically calibrated priors on eta = logit(kappa^2 / M_c) from 344 cognitive 2x2 datasets
EMPIRICAL_KAPPA_PRIORS: dict[str, dict[str, float]] = {
    "broad_paired":    {"M_c": 4.0,  "c_eff": 1.0, "m_mean": -1.470, "m_sd": 1.112, "s_scale": 0.49},
    "rt_paired":       {"M_c": 4.0,  "c_eff": 1.0, "m_mean": -2.197, "m_sd": 0.979, "s_scale": 0.49},
    "accuracy_paired": {"M_c": 4.0,  "c_eff": 1.0, "m_mean": -1.142, "m_sd": 0.966, "s_scale": 0.49},
    "broad_2x2":       {"M_c": 16.0, "c_eff": 1.6, "m_mean": -2.770, "m_sd": 1.099, "s_scale": 0.49},
    "rt_2x2":          {"M_c": 16.0, "c_eff": 1.6, "m_mean": -3.600, "m_sd": 1.132, "s_scale": 0.49},
    "accuracy_2x2":    {"M_c": 16.0, "c_eff": 1.6, "m_mean": -2.348, "m_sd": 0.839, "s_scale": 0.49},
}

# RoBMA 4.0 PSMA 9 publication-bias specifications
BIAS_SPECS: list[dict] = [
    {"name": "none",          "family": "none",      "weight": 0.5,      "kind": "none"},
    {"name": "two_05",        "family": "selection", "weight": 1.0 / 24, "kind": "two", "steps": [0.05]},
    {"name": "two_05_10",     "family": "selection", "weight": 1.0 / 24, "kind": "two", "steps": [0.05, 0.10]},
    {"name": "one_05",        "family": "selection", "weight": 1.0 / 24, "kind": "one", "steps": [0.05]},
    {"name": "one_025_05",    "family": "selection", "weight": 1.0 / 24, "kind": "one", "steps": [0.025, 0.05]},
    {"name": "one_05_50",     "family": "selection", "weight": 1.0 / 24, "kind": "one", "steps": [0.05, 0.50]},
    {"name": "one_025_05_50", "family": "selection", "weight": 1.0 / 24, "kind": "one", "steps": [0.025, 0.05, 0.50]},
    {"name": "pet",           "family": "pet",       "weight": 0.125,    "kind": "pet"},
    {"name": "peese",         "family": "peese",     "weight": 0.125,    "kind": "peese"},
]


def chi_quad_matrix(df_arr: np.ndarray, Q: int = 41) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Gauss-Legendre quadrature on y = log S for df * S^2 ~ chi2(df)."""
    df_arr = np.asarray(df_arr, dtype=np.float64)
    x, w = np.polynomial.legendre.leggauss(Q)
    k = len(df_arr)
    s_mat = np.empty((k, Q), dtype=np.float64)
    log_w_mat = np.empty((k, Q), dtype=np.float64)
    for i, df in enumerate(df_arr):
        # Adapt to the actual chi-square concentration; fixed broad log bounds
        # leave far too few quadrature nodes near S=1 at large df.
        y_lo, y_hi = 0.5 * np.log(chi2.ppf([1e-12, 1.0-1e-12], df) / df)
        y = 0.5 * (y_hi - y_lo) * x + 0.5 * (y_hi + y_lo)
        dy = 0.5 * (y_hi - y_lo) * w
        log_p = (
            np.log(2.0)
            + 0.5 * df * np.log(0.5 * df)
            - gammaln(0.5 * df)
            + df * y
            - 0.5 * df * np.exp(2.0 * y)
        )
        lw = log_p + np.log(dy)
        lw -= logsumexp(lw)
        s_mat[i] = np.exp(y)
        log_w_mat[i] = lw
    return s_mat, log_w_mat, np.exp(log_w_mat)


def gh_quad_nodes(Q_h: int = 31) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Gauss-Hermite nodes z ~ Normal(0, 1) with log-weights and weights."""
    if Q_h == 1:
        return np.array([0.0]), np.array([0.0]), np.array([1.0])
    x, w = np.polynomial.hermite.hermgauss(Q_h)
    z = np.sqrt(2.0) * x
    lw = np.log(w) - 0.5 * np.log(np.pi)
    lw -= logsumexp(lw)
    return z, lw, np.exp(lw)


def prep_selection_bins(
    t_obs: np.ndarray, df_arr: np.ndarray, spec: dict, direction: float = 1.0
) -> tuple[np.ndarray, np.ndarray]:
    """Precompute exact t-distribution cutoffs (k, M) and bin indices (k,)."""
    t_dir = direction * np.asarray(t_obs, dtype=np.float64)
    df_arr = np.asarray(df_arr, dtype=np.float64)
    steps = spec["steps"]
    if spec["kind"] == "one":
        t_crits = np.stack([student_t.ppf(1.0 - c, df_arr) for c in steps], axis=1)
        bin_idx = np.sum(t_dir[:, None] < t_crits, axis=1).astype(np.int64)
    else:
        t_crits = np.stack([student_t.ppf(1.0 - 0.5 * c, df_arr) for c in steps], axis=1)
        bin_idx = np.sum(np.abs(t_dir)[:, None] < t_crits, axis=1).astype(np.int64)
    return t_crits, bin_idx


def prepare_studies(
    df: pd.DataFrame, Q_fixed: int = 61, Q_latent: int = 35
) -> dict[str, dict]:
    """Organise study summary rows into precomputed quadrature blocks by kappa_class.

    Expected columns in df:
      - design: 'two_group', 'between_2x2', 'one_sample', 'paired', 'mixed_2x2', 'within_2x2'
      - n_eff: effective sample-size multiplier such that SE(C_bar) = sigma_error / sqrt(n_eff)
      - df: error degrees of freedom nu_i
      - t: observed signed 1-df test statistic (missing for censored or descriptive rows)
      - khat: observed s_error / s_ref (NaN when fixed or missing)
      - d_obs: observed Delta_bar / s_ref (when no exact or censored test)
      - t_intervals or report: censored observation with explicit metadata
      - kappa_class (optional): 'fixed', 'paired', or 'within_2x2'
    """
    work = df.copy()
    work = work.reset_index(drop=True)
    if work.empty:
        raise ValueError("At least one study is needed")
    cls_map = {
        "two_group": "fixed", "between_2x2": "fixed", "one_sample": "fixed",
        "paired": "paired", "mixed_2x2": "paired", "within_2x2": "within_2x2",
    }
    if not {"design", "n_eff", "df"}.issubset(work.columns):
        raise ValueError("design, n_eff and df are required")
    if not work["design"].isin(cls_map).all():
        raise ValueError("Unknown study design")
    expected = work["design"].map(cls_map)
    if "kappa_class" not in work:
        work["kappa_class"] = expected
    elif not work["kappa_class"].eq(expected).all():
        raise ValueError("kappa_class is inconsistent with design")
    for key in ("t", "khat", "d_obs"):
        if key not in work:
            work[key] = np.nan
        work[key] = pd.to_numeric(work[key], errors="raise")
        if np.isinf(work[key]).any():
            raise ValueError(f"{key} must be finite or missing")
    for key in ("n_eff", "df"):
        work[key] = pd.to_numeric(work[key], errors="raise")
        if not (np.isfinite(work[key]) & (work[key] > 0)).all():
            raise ValueError(f"{key} must be positive and finite")
    intervals = []
    report_bin_rows = []
    def optional(row, name):
        v = row.get(name)
        return None if v is None or (pd.api.types.is_scalar(v) and pd.isna(v)) else v
    for _, row in work.iterrows():
        iv = optional(row, "t_intervals")
        rep = optional(row, "report")
        if iv is not None and rep is not None:
            raise ValueError("Supply t_intervals or report, not both")
        if rep is not None:
            iv = censored_intervals(rep, float(row["df"]),
                         sidedness=optional(row, "sidedness"),
                         direction=optional(row, "observed_direction"),
                         alpha=optional(row, "alpha"), test=optional(row, "test") or "t")
        if iv is not None:
            iv = validate_intervals(iv)
        if pd.notna(row["t"]) and iv is not None:
            raise ValueError("Exact t and interval censoring are mutually exclusive")
        if pd.isna(row["t"]) and iv is None and pd.isna(row["d_obs"]):
            raise ValueError("Missing exact t, censored report and descriptive effect")
        if pd.isna(row["t"]) and iv is not None and pd.notna(row["d_obs"]):
            raise ValueError("Joint censoring and d_obs not supported; choose one observation")
        if pd.isna(row["t"]) and iv is None and pd.notna(row["khat"]):
            raise ValueError("d_obs and khat together reconstruct t; supply exact t")
        intervals.append(iv)
        report_bin_rows.append(reporting_bins(float(row["df"]),
             significant=optional(row,"report_prob_sig"), nonsignificant=optional(row,"report_prob_ns"),
             alpha=optional(row,"report_alpha"), sidedness=optional(row,"report_sidedness")))
    work["t_intervals"] = intervals
    work["_report_bins"] = report_bin_rows
    work["_has_interval"] = [x is not None for x in intervals]

    def entry_for(part, mode, Q, c_eff, M_c):
        n_eff = part["n_eff"].to_numpy(dtype=np.float64, copy=True)
        df_arr = part["df"].to_numpy(dtype=np.float64, copy=True)
        s_mat, lw_mat, w_mat = chi_quad_matrix(df_arr, Q=Q)
        entry = {
            "n_studies": len(part), "n_eff": n_eff, "sqrt_n": np.sqrt(n_eff), "df": df_arr,
            "s_mat": s_mat, "log_s_mat": np.log(s_mat), "lw_mat": lw_mat,
            "lwls_mat": lw_mat + np.log(s_mat), "w_mat": w_mat,
            "report_bins": list(part["_report_bins"]),
        }
        if mode in ("tk", "t_only"):
            t_arr = part["t"].to_numpy(dtype=np.float64, copy=True)
            entry["t"] = t_arr
            entry["sel"] = {b["name"]: prep_selection_bins(t_arr, df_arr, b)
                            for b in BIAS_SPECS if b["family"] == "selection"}
        if mode in ("tk", "ck"):
            kh = part["khat"].to_numpy(dtype=np.float64, copy=True)
            max_k = np.sqrt(M_c)
            if not ((kh > 0) & (kh <= max_k)).all():
                raise ValueError(f"khat outside valid range (0, {max_k}]")
            # A rounded value at the upper endpoint receives a small interior offset.
            kh = np.where(kh >= max_k, max_k - 1e-3, kh)
            eta_hat = 2*np.log(kh)-np.log(M_c-kh**2)
            nu_orth = c_eff * df_arr
            log_jac = np.log(2.0*M_c)-np.log(kh)-np.log(M_c-kh**2)
            const_k = -0.5 * nu_orth * np.log(2.0) - gammaln(0.5 * nu_orth) + log_jac
            entry.update(khat=kh, eta_hat=eta_hat, nu_orth=nu_orth,
                         log_nu_orth=np.log(nu_orth), const_k=const_k)
        if mode in ("c_only", "ck"):
            entry["t_intervals"] = list(part["t_intervals"])
        if mode == "d_only":
            entry["d_obs"] = part["d_obs"].to_numpy(dtype=np.float64, copy=True)
            if M_c is not None:
                u, lu, _ = chi_quad_matrix(c_eff * df_arr, Q=Q)
                entry.update(u_mat=u, lu_mat=lu, orth_df=c_eff * df_arr)
        return entry

    blocks = {}
    for k_cls in ("fixed", "paired", "within_2x2"):
        sub = work[work["kappa_class"] == k_cls]
        if sub.empty:
            continue
        has_t = sub["t"].notna().to_numpy()
        has_k = sub["khat"].notna().to_numpy()
        has_c = sub["_has_interval"].to_numpy()
        if k_cls == "fixed":
            if has_k.any():
                # Fixed-scale kappa may be explicitly reported as 1.
                if not np.allclose(sub.loc[has_k, "khat"], 1.):
                    raise ValueError("fixed-scale design requires kappa=1")
            base = entry_for(sub[has_t], "t_only", Q_fixed, None, None)
            base["other_modes"] = {}
            for mode, mask in [("c_only", has_c), ("d_only", ~has_t & ~has_c)]:
                if mask.any():
                    base["other_modes"][mode] = entry_for(sub[mask], mode, Q_fixed, None, None)
            blocks[k_cls] = base
        else:
            M_c = 4. if k_cls == "paired" else 16.
            c_eff = 1. if k_cls == "paired" else 1.6
            masks = [
                ("tk", has_t & has_k), ("t_only", has_t & ~has_k),
                ("ck", has_c & has_k), ("c_only", has_c & ~has_k),
                ("d_only", ~has_t & ~has_c),
            ]
            modes = {mode: entry_for(sub[mask], mode, Q_latent, c_eff, M_c)
                     for mode, mask in masks if mask.any()}
            blocks[k_cls] = {"M_c": M_c, "c_eff": c_eff, "modes": modes}

    return blocks


def joint_loglik_np(
    blocks: dict[str, dict],
    mu: float,
    tau: float,
    eta_params: dict[str, tuple[float, float]] | None = None,
    bias_kind: str = "none",
    bias_param: float | np.ndarray = 0.0,
    sel_name: str | None = None,
    direction: float = 1.0,
    Q_h: int = 31,
) -> float:
    """Exact NumPy evaluation of total marginal log-likelihood across all study blocks."""
    if not np.isfinite(mu) or not np.isfinite(tau) or tau < 0:
        raise ValueError("mu must be finite and tau must be finite/nonnegative")
    if bias_kind not in ("none","pet","peese","selection") or direction not in (-1,1):
        raise ValueError("Unknown bias kind or direction")
    eta_params = eta_params or {}
    for m,s in eta_params.values():
        if not np.isfinite(m) or not np.isfinite(s) or s < 0:
            raise ValueError("Invalid eta population parameters")
    if bias_kind == "selection":
        spec = next((s for s in BIAS_SPECS if s["name"] == sel_name and s["family"] == "selection"),None)
        if spec is None:
            raise ValueError("selection requires a valid selection specification")
        omega = np.asarray(bias_param,dtype=float)
        if omega.shape != (len(spec["steps"])+1,) or not np.all((omega > 0) & (omega <= 1)):
            raise ValueError("selection weights must be positive <=1, one per bin")
        bias_param=omega
    else:
        spec={"kind":bias_kind}
        if bias_kind in ("pet","peese") and not np.isfinite(float(bias_param)):
            raise ValueError("bias coefficient must be finite")
    if not isinstance(Q_h,(int,np.integer)) or Q_h<1:
        raise ValueError("Q_h must be a positive integer")
    active={c:eta_params.get(c,(-1.39 if c=="paired" else -2.77,0.))
            for c in ("paired","within_2x2") if c in blocks}
    return float(joint_loglik_backend(blocks,mu,tau,active,spec,bias_param,direction,
                                     Q_h,gh_quad_nodes,backend="numpy"))


def fit_re_mle(
    df: pd.DataFrame,
    prior_map: dict[str, str] | None = None,
    use_prior_penalties: bool = True,
    Q_h: int = 31,
    prior_overrides: dict[str, dict] | None = None,
    *, bias_kind: str = "none", bias_param=0., sel_name: str | None = None,
    direction: float = 1.,
) -> dict:
    """Fast penalised-MLE/MAP; optional fixed bias parameters for sensitivity fits.

    The publication weights or PET/PEESE coefficient are stipulated rather than
    estimated here. Use the Bayesian ensemble to infer unknown bias parameters.
    """
    blocks = prepare_studies(df)
    prior_map = prior_map or {"paired": "broad_paired", "within_2x2": "broad_2x2"}
    active_cls = [c for c in ["paired", "within_2x2"] if c in blocks]
    priors = {c: EMPIRICAL_KAPPA_PRIORS[prior_map[c]].copy() for c in active_cls}
    for c, override in (prior_overrides or {}).items():
        if c not in priors:
            raise ValueError(f"No active class {c!r} to override")
        if set(override) - {"m_mean","m_sd","s_scale"}:
            raise ValueError("Only m_mean, m_sd and s_scale may be overridden")
        priors[c].update(override)
    for p in priors.values():
        if not np.isfinite(p["m_mean"]) or not np.isfinite(p["m_sd"]) or not np.isfinite(p["s_scale"]) or min(p["m_sd"],p["s_scale"]) <= 0:
            raise ValueError("Invalid prior parameters")
    x0 = [0.2, np.log(0.10)]
    for c in active_cls:
        p = priors[c]
        x0.extend([p["m_mean"], np.log(0.20)])

    def neg_obj(x: np.ndarray) -> float:
        mu = float(x[0])
        tau = float(np.exp(np.clip(x[1], -8.0, 2.0)))
        eta_p = {}
        pen = 0.0
        idx = 2
        for c in active_cls:
            m_e = float(np.clip(x[idx], -7.0, 5.0))
            s_e = float(np.exp(np.clip(x[idx + 1], -6.0, 1.2)))
            eta_p[c] = (m_e, s_e)
            if use_prior_penalties:
                p = priors[c]
                pen += -0.5 * ((m_e - p["m_mean"]) / p["m_sd"]) ** 2 - 0.5 * (s_e / p["s_scale"]) ** 2
            idx += 2
        ll = joint_loglik_np(blocks, mu=mu, tau=tau, eta_params=eta_p, Q_h=Q_h,
                             bias_kind=bias_kind,bias_param=bias_param,
                             sel_name=sel_name,direction=direction)
        return -(ll + pen)

    bounds = [(None,None), (-8.,2.)] + [(-7.,5.),(-6.,1.2)]*len(active_cls)
    opt = minimize(neg_obj, np.array(x0, dtype=np.float64), method="L-BFGS-B", bounds=bounds)
    out = {"mu_hat": float(opt.x[0]), "tau_hat": float(np.exp(np.clip(opt.x[1], -8.0, 2.0))),
           "fun": float(opt.fun), "converged": bool(opt.success), "message": str(opt.message),
           "n_studies": len(df), **kappa_counts(blocks)}
    idx = 2
    for c in active_cls:
        M_c = blocks[c]["M_c"]
        m_e = float(np.clip(opt.x[idx], -7.0, 5.0))
        s_e = float(np.exp(np.clip(opt.x[idx + 1], -6.0, 1.2)))
        out[f"{c}_m_eta"] = m_e
        out[f"{c}_s_eta"] = s_e
        out[f"{c}_median_kappa"] = float(np.sqrt(M_c * expit(m_e)))
        idx += 2
    return out


def reml_normal_meta(yi: np.ndarray, vi: np.ndarray) -> dict[str, float]:
    """Standard restricted maximum likelihood (REML) normal random-effects meta-analysis."""
    yi = np.asarray(yi, dtype=np.float64)
    vi = np.asarray(vi, dtype=np.float64)

    def nll_reml(log_tau2: np.ndarray) -> float:
        tau2 = float(np.exp(np.clip(log_tau2[0], -20.0, 6.0)))
        w = 1.0 / (vi + tau2)
        sw = np.sum(w)
        mu = np.sum(w * yi) / sw
        return 0.5 * (np.sum(np.log(vi + tau2)) + np.log(sw) + np.sum(w * (yi - mu) ** 2))

    res = minimize(nll_reml, np.array([-4.0]), method="BFGS")
    tau2 = float(np.exp(np.clip(res.x[0], -20.0, 6.0)))
    # Check boundary tau2 = 0
    w0 = 1.0 / vi
    mu0 = np.sum(w0 * yi) / np.sum(w0)
    nll0 = 0.5 * (np.sum(np.log(vi)) + np.log(np.sum(w0)) + np.sum(w0 * (yi - mu0) ** 2))
    if nll0 < res.fun:
        tau2 = 0.0
    w = 1.0 / (vi + tau2)
    sw = np.sum(w)
    mu = float(np.sum(w * yi) / sw)
    se = float(1.0 / np.sqrt(sw))
    return {
        "mu": mu,
        "se": se,
        "lower": mu - 1.959964 * se,
        "upper": mu + 1.959964 * se,
        "tau": float(np.sqrt(tau2)),
    }
