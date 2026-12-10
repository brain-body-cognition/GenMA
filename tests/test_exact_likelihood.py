"""Mathematical and statistical verification tests for genma."""

import numpy as np
import pandas as pd
from scipy.integrate import dblquad, quad
from genma.likelihood import (
    chi_quad_matrix,
    fit_re_mle,
    joint_loglik_np,
    prepare_studies,
)


def test_joint_density_integrates_to_one():
    """Verify int int p(t, khat | mu, tau, m_eta, s_eta) dt dkhat == 1.0 to high precision."""
    for k_cls, M_c in [("paired", 4.0), ("within_2x2", 16.0)]:
        max_k = np.sqrt(M_c)
        base_df = pd.DataFrame([{
            "design": "paired" if k_cls == "paired" else "within_2x2",
            "n_eff": 18.0,
            "df": 17.0,
            "t": 1.0,
            "khat": 0.8,
            "kappa_class": k_cls,
        }])
        blocks = prepare_studies(base_df, Q_latent=35)
        mb = blocks[k_cls]["modes"]["tk"]
        nu_o = mb["nu_orth"][0]

        def density(kh: float, tv: float) -> float:
            mb["t"][0] = tv
            mb["khat"][0] = kh
            mb["eta_hat"][0] = np.log((kh ** 2 / M_c) / (1.0 - kh ** 2 / M_c))
            mb["const_k"][0] = (
                -0.5 * nu_o * np.log(2.0)
                - float(__import__("scipy.special").special.gammaln(0.5 * nu_o))
                + np.log(2.0 * M_c / (kh * (M_c - kh ** 2)))
            )
            ll = joint_loglik_np(
                blocks,
                mu=0.55,
                tau=0.20,
                eta_params={k_cls: (-1.4 if k_cls == "paired" else -2.6, 0.35)},
                Q_h=9,
            )
            return float(np.exp(ll))

        val, _ = dblquad(density, -8.0, 14.0, lambda _: 0.02, lambda _: max_k - 0.02, epsabs=1e-4, epsrel=1e-4)
        assert abs(val - 1.0) < 5e-4, f"2D integral for {k_cls} was {val}"


def test_selection_density_integrates_to_one():
    """Verify selected density integrates to 1 under one- and two-sided step selection."""
    omega = np.array([1.0, 0.35, 0.10])
    base_df = pd.DataFrame([{
        "design": "paired",
        "n_eff": 15.0,
        "df": 14.0,
        "t": 1.0,
        "khat": np.nan,
        "kappa_class": "paired",
    }])
    blocks = prepare_studies(base_df, Q_latent=35)
    mb = blocks["paired"]["modes"]["t_only"]
    for sel_name in ["two_05_10", "one_025_05"]:
        def density_t_only(tv: float) -> float:
            mb["t"][0] = tv
            ll = joint_loglik_np(
                blocks,
                mu=0.45,
                tau=0.15,
                eta_params={"paired": (-1.5, 0.30)},
                bias_kind="selection",
                bias_param=omega,
                sel_name=sel_name,
                Q_h=9,
            )
            return float(np.exp(ll))

        val, _ = quad(density_t_only, -10.0, 16.0, limit=100)
        assert abs(val - 1.0) < 5e-4, f"Selected integral for {sel_name} was {val}"


def test_d_only_density_integrates_to_one():
    """Verify descriptives-only (d_obs without t or khat) density integrates to 1."""
    base_df = pd.DataFrame([{
        "design": "paired",
        "n_eff": 20.0,
        "df": 19.0,
        "t": np.nan,
        "khat": np.nan,
        "d_obs": 0.5,
        "kappa_class": "paired",
    }])
    blocks = prepare_studies(base_df, Q_latent=35)
    mb = blocks["paired"]["modes"]["d_only"]

    def density_d(dv: float) -> float:
        mb["d_obs"][0] = dv
        ll = joint_loglik_np(
            blocks,
            mu=0.60,
            tau=0.18,
            eta_params={"paired": (-1.6, 0.25)},
            Q_h=9,
        )
        return float(np.exp(ll))

    val, _ = quad(density_d, -4.0, 5.0, limit=100)
    assert abs(val - 1.0) < 5e-4, f"d_only integral was {val}"


def test_multidesign_recovery_with_missing_sds():
    """Verify unbiased recovery across between-2x2, mixed-2x2, and within-2x2 with 50% missing SDs."""
    rng = np.random.default_rng(20261209)
    delta_true = 0.50
    c_int = np.array([1.0, -1.0, -1.0, 1.0])
    # Strictly positive-definite non-compound-symmetric 4x4 matrix (r_s = 0.65, r_o = 0.75)
    R4 = np.array([
        [1.00, 0.75, 0.75, 0.65],
        [0.75, 1.00, 0.65, 0.75],
        [0.75, 0.65, 1.00, 0.75],
        [0.65, 0.75, 0.75, 1.00],
    ])
    assert np.linalg.eigvalsh(R4).min() > 0.10
    sds = np.array([90.0, 105.0, 95.0, 110.0])
    Sigma4 = np.outer(sds, sds) * R4
    sigma_rms = np.sqrt(np.mean(sds ** 2))
    mu4 = np.array([0.0, 0.0, 0.0, delta_true * sigma_rms])

    rows = []
    for _ in range(20):
        n_cell = 20
        cells = [rng.normal(mu4[j], sds[j], size=n_cell) for j in range(4)]
        c_bar = cells[0].mean() - cells[1].mean() - cells[2].mean() + cells[3].mean()
        s_pool = np.sqrt(np.mean([c.var(ddof=1) for c in cells]))
        n_eff = (4.0 / n_cell) ** (-1.0)
        rows.append({"design": "between_2x2", "n_eff": n_eff, "df": 4 * (n_cell - 1), "t": c_bar / (s_pool / np.sqrt(n_eff)), "khat": np.nan})

    for idx in range(20):
        n_grp = 24
        X1 = rng.multivariate_normal(mu4[:2], Sigma4[:2, :2], size=n_grp)
        X2 = rng.multivariate_normal(mu4[2:], Sigma4[2:, 2:], size=n_grp)
        d1, d2 = X1[:, 1] - X1[:, 0], X2[:, 1] - X2[:, 0]
        s_d = np.sqrt(0.5 * (d1.var(ddof=1) + d2.var(ddof=1)))
        s_ref = np.sqrt(0.25 * (X1.var(axis=0, ddof=1).sum() + X2.var(axis=0, ddof=1).sum()))
        n_eff = (2.0 / n_grp) ** (-1.0)
        rows.append({"design": "mixed_2x2", "n_eff": n_eff, "df": 2 * (n_grp - 1), "t": (d2.mean() - d1.mean()) / (s_d / np.sqrt(n_eff)), "khat": (s_d / s_ref) if (idx % 2 == 0) else np.nan})

    for idx in range(30):
        N = 28
        X = rng.multivariate_normal(mu4, Sigma4, size=N)
        cs = X @ c_int
        s_ref = np.sqrt(np.mean(X.var(axis=0, ddof=1)))
        rows.append({"design": "within_2x2", "n_eff": float(N), "df": float(N - 1), "t": cs.mean() / (cs.std(ddof=1) / np.sqrt(N)), "khat": (cs.std(ddof=1) / s_ref) if (idx % 2 == 0) else np.nan})

    df_sim = pd.DataFrame(rows)
    fit = fit_re_mle(df_sim)
    assert abs(fit["mu_hat"] - delta_true) < 0.04, f"Expected ~{delta_true}, got {fit}"
