import numpy as np
import pandas as pd
import pytest

from genma.diagnostics import kappa_counts, fit_kappa_prior_sensitivity
from genma.likelihood import EMPIRICAL_KAPPA_PRIORS, prepare_studies, fit_re_mle


def test_kappa_diagnostics_from_observation_modes():
    rows = pd.DataFrame([
        dict(design="one_sample", n_eff=30, df=29, t=2.0),
        dict(design="two_group", n_eff=20, df=78, d_obs=.3),
        dict(design="paired", n_eff=30, df=29, t=2.0, khat=.8),
        dict(design="paired", n_eff=30, df=29, t=2.5),
        dict(design="paired", n_eff=30, df=29, khat=.7,
             t_intervals=[(-2.04, 2.04)]),
        dict(design="paired", n_eff=30, df=29, d_obs=.3),
        dict(design="within_2x2", n_eff=30, df=29, t=2.0, khat=1.2),
        dict(design="within_2x2", n_eff=30, df=29, t=2.2),
    ])
    expected = dict(n_kappa_fixed=2, n_paired_kappa_measured=2,
                    n_paired_kappa_latent=2, n_paired_kappa_total=4,
                    n_within_2x2_kappa_measured=1,
                    n_within_2x2_kappa_latent=1,
                    n_within_2x2_kappa_total=2)
    assert kappa_counts(prepare_studies(rows)) == expected
    fit = fit_re_mle(rows)
    assert {key: fit[key] for key in expected} == expected


def _test_only():
    return pd.DataFrame(dict(design=["paired"] * 8, n_eff=[40] * 8, df=[39] * 8,
                             t=[2.4, 2.7, 3.2, 2.5, 3.1, 2.8, 3.0, 2.9]))


def test_prior_sensitivity_fast_exact_test_only():
    rows = _test_only()
    prior_before = EMPIRICAL_KAPPA_PRIORS["broad_paired"].copy()
    original = rows.copy(deep=True)
    fits = fit_kappa_prior_sensitivity(rows)
    assert len(fits) == 3
    assert fits.prior_shift.tolist() == [-1., 0., 1.]
    assert np.allclose(fits.prior_m_mean, prior_before["m_mean"] + fits.prior_shift)
    assert (fits.prior_m_sd == prior_before["m_sd"]).all()
    assert (fits.prior_s_scale == prior_before["s_scale"]).all()
    assert (fits.n_paired_kappa_measured == 0).all()
    assert (fits.n_paired_kappa_latent == 8).all()
    assert fits.mu_hat.iloc[2] > fits.mu_hat.iloc[0]
    assert fits.mu_hat.iloc[2] - fits.mu_hat.iloc[0] > .1
    assert fits.converged.all()
    repeated = fit_kappa_prior_sensitivity(rows)
    pd.testing.assert_frame_equal(fits, repeated)
    pd.testing.assert_frame_equal(rows, original)
    assert EMPIRICAL_KAPPA_PRIORS["broad_paired"] == prior_before
    zero = fit_re_mle(rows)
    assert fits.loc[fits.prior_shift == 0., "mu_hat"].item() == pytest.approx(zero["mu_hat"])


def test_prior_sensitivity_invalid_setup():
    rows = _test_only()
    with pytest.raises(ValueError, match="active"):
        fit_kappa_prior_sensitivity(rows.assign(design="one_sample"))
    with pytest.raises(ValueError, match="distinct"):
        fit_kappa_prior_sensitivity(rows, shifts=(0., 0.))
    with pytest.raises(ValueError, match="prior_penalties"):
        fit_kappa_prior_sensitivity(rows, fit_kwargs={"use_prior_penalties": False})


def test_prior_sensitivity_bayesian_uses_seed_and_overrides(monkeypatch):
    pytest.importorskip("pymc")
    pytest.importorskip("pytensor")
    from genma import smc
    seen = []
    def mock(df, **kwargs):
        seen.append(kwargs)
        return dict(mu_mean=.4, mu_lower=.1, mu_upper=.8,
                    BF10_effect=4., BF_heterogeneity=1., P_selection=.1,
                    P_no_adjustment=.8, kappa_paired_median=.9)
    monkeypatch.setattr(smc, "fit_contrast_robma", mock)
    fits = fit_kappa_prior_sensitivity(_test_only(), method="bayesian", seed=501,
                                        fit_kwargs={"draws": 123, "chains": 2})
    assert len(fits) == len(seen) == 3
    assert all(x["seed"] == 501 and x["draws"] == 123 and x["chains"] == 2
               and not x["retain_draws"] for x in seen)
    assert [x["prior_overrides"]["paired"]["m_mean"] for x in seen] == fits.prior_m_mean.tolist()
    assert (fits.n_paired_kappa_measured == 0).all()


def _moderator_rows():
    # Both levels have fixed kappa=1. The previous API could not distinguish
    # them despite a scientific moderator with both levels present.
    return pd.DataFrame(dict(design=["one_sample"] * 12, n_eff=[100] * 12, df=[99] * 12,
                             t=[.5,.7,1.,1.2,.8,.9,12.,13.,12.6,12.7,13.2,12.8],
                             protocol=["A"] * 6 + ["B"] * 6, effect_scale=["score SD"] * 12))


def test_transport_validation_rejects_invalid_comparisons(monkeypatch):
    pytest.importorskip("pymc")
    pytest.importorskip("pytensor")
    from genma import smc
    def fail(*a, **kw):
        pytest.fail("An invalid scientific comparison must not launch sampling")
    monkeypatch.setattr(smc.pm, "sample_smc", fail)
    df = _moderator_rows()
    args = dict(moderator_col="protocol", levels=("A", "B"), common_effect_scale="score SD")
    with pytest.raises(ValueError, match="moderator_col"):
        smc.fit_design_transport_bf(df)
    with pytest.raises(ValueError, match="Both moderator levels"):
        smc.fit_design_transport_bf(df[df.protocol == "A"], **args)
    with pytest.raises(ValueError, match="levels"):
        smc.fit_design_transport_bf(df.assign(protocol="C"), **args)
    with pytest.raises(ValueError, match="levels"):
        smc.fit_design_transport_bf(df.assign(protocol=[None]+df.protocol.tolist()[1:]), **args)
    with pytest.raises(ValueError, match="distinct"):
        smc.fit_design_transport_bf(df, **{**args, "levels": ("A", "A")})
    with pytest.raises(ValueError, match="common_effect_scale"):
        smc.fit_design_transport_bf(df, **{**args, "common_effect_scale": ""})
    with pytest.raises(ValueError, match="common effect scale"):
        smc.fit_design_transport_bf(df.assign(effect_scale=["A SD"] * 6 + ["B SD"] * 6), **args)
    with pytest.raises(ValueError, match="statistic or sensitivity class"):
        smc.fit_design_transport_bf(df.assign(kappa_class="fixed"), **{**args,"moderator_col":"kappa_class"})


def test_transport_actual_moderator_not_sensitivity_block():
    pytest.importorskip("pymc")
    pytest.importorskip("pytensor")
    from genma.smc import fit_design_transport_bf
    out = fit_design_transport_bf(_moderator_rows(), moderator_col="protocol",
                                  levels=("A","B"), common_effect_scale="score SD",
                                  draws=150, chains=2, seed=8241)
    assert out["n_level0"] == out["n_level1"] == 6
    assert out["level0_counts"]["n_kappa_fixed"] == out["level1_counts"]["n_kappa_fixed"] == 6
    assert np.isfinite(out["log_BF01_invariance"])
    assert out["BF10_moderation"] > 1.
    assert out["delta_design_mean"] > .5
