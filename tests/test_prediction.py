"""Joint posterior storage and exact prospective prediction checks."""
import numpy as np
import pandas as pd
import pytest
from scipy.stats import nct, t

from genma.prediction import predict_replication


def test_fixed_effect_assurance_is_ordinary_power():
    posterior = pd.DataFrame({"mu": [0.5], "tau": [0.0]})
    for alternative in ["two-sided", "greater", "less"]:
        prediction = predict_replication(posterior, "paired", 30, 29, kappa=0.8,
                                         alternative=alternative, predictive_draws=50)
        crit = t.ppf(.975 if alternative == "two-sided" else .95, 29)
        nc = np.sqrt(30) * .5 / .8
        left, right = nct.cdf(-crit, 29, nc), nct.sf(crit, 29, nc)
        target = {"two-sided": left + right, "greater": right, "less": left}[alternative]
        assert prediction["assurance"] == pytest.approx(target, abs=1e-12)


def test_prior_predictive_assurance_integrates_heterogeneity_and_latent_kappa():
    # Highly correlated posterior rows. Shuffling kappa or tau separately
    # would materially change prediction.
    posterior = pd.DataFrame({
        "mu": [0.15, 0.8], "tau": [0.05, 0.5],
        "m_eta_paired": [-3.0, 0.7], "s_eta_paired": [0.4, 0.6],
        "draw_weight": [0.7, 0.3], "model_id": ["a", "b"],
    })
    out = predict_replication(posterior, "paired", 40, 39, alternative="greater",
                              predictive_draws=120000, seed=111)
    sample = out["predictive_draws"]
    assert abs(out["assurance"] - np.mean(sample["t"] > t.ppf(.95, 39))) < .005
    assert abs((sample["model_id"] == "a").mean() - .7) < .005
    assert (sample.loc[sample["model_id"] == "b", "kappa"].mean()
            > sample.loc[sample["model_id"] == "a", "kappa"].mean())
    assert (sample.loc[sample["model_id"] == "b", "delta"].mean()
            > sample.loc[sample["model_id"] == "a", "delta"].mean())


def test_weighted_model_and_effect_null():
    posterior = pd.DataFrame({"mu": [0., 0.7, 100.], "tau": [0., 0., 0.],
                              "draw_weight": [1., 3., 0.]})
    out = predict_replication({"posterior_draws": posterior}, "one_sample", 20, 19,
                              alternative="two-sided", predictive_draws=100)
    crit = t.ppf(.975, 19)
    power = nct.sf(crit, 19, .7*np.sqrt(20)) + nct.cdf(-crit, 19, .7*np.sqrt(20))
    assert out["assurance"] == pytest.approx(.25*.05 + .75*power, abs=1e-12)
    assert out["delta_mean"] == pytest.approx(.75*.7)


def test_predictive_input_guards():
    p = pd.DataFrame({"mu": [0.4], "tau": [0.2]})
    with pytest.raises(ValueError, match="No posterior"):
        predict_replication(p, "within_2x2", 30, 29)
    with pytest.raises(ValueError, match="Unknown design"):
        predict_replication(p, "nope", 30, 29)
    with pytest.raises(ValueError, match="Fixed-kappa"):
        predict_replication(p, "two_group", 30, 29, kappa=0.9)
    with pytest.raises(ValueError, match="jointly sampled"):
        predict_replication(p.drop(columns="tau"), "two_group", 10, 9)
    with pytest.raises(ValueError, match="positive"):
        predict_replication(p.assign(draw_weight=0.), "one_sample", 30, 29)


def test_ensemble_particle_indices_and_weights():
    pytest.importorskip("pymc")
    from genma.smc import _summarise_ensemble
    models = []
    for has_mu, has_tau, weight in [(False, False, .3), (True, True, .7)]:
        mu = np.array([0., 0.]) if not has_mu else np.array([.1, .9])
        tau = np.array([0., 0.]) if not has_tau else np.array([.2, .4])
        m_eta = np.array([-2., 1.])
        s_eta = np.array([.21, .19])
        kappa = np.sqrt(4/(1+np.exp(-m_eta)))
        models.append(dict(has_mu=has_mu, has_tau=has_tau, bias="none", family="none",
                           prior_w=weight, log_ml=0., mu_draws=mu, tau_draws=tau,
                           kappa_draws={"paired": kappa},
                           particles=dict(mu=mu, tau=tau, m_eta_paired=m_eta,
                                          s_eta_paired=s_eta, kappa_paired_median=kappa)))
    result = _summarise_ensemble(models, ["paired"], seed=77)
    p = result["posterior_draws"]
    assert len(p) == 4
    assert p["draw_weight"].sum() == pytest.approx(1.)
    assert p.loc[p.has_mu, "draw_weight"].sum() == pytest.approx(.7)
    assert p.loc[p.has_mu, ["mu", "tau", "m_eta_paired", "s_eta_paired"]].values.tolist() == [
        [.1, .2, -2., .21], [.9, .4, 1., .19]]
    assert np.array_equal(p.loc[p.has_mu, "particle_index"], [0, 1])
    assert "posterior_draws" not in _summarise_ensemble(models, ["paired"], seed=77,
                                                       retain_draws=False)


def test_extract_particles_preserves_chain_and_draw_alignment():
    pytest.importorskip("pymc")
    import xarray as xr
    from types import SimpleNamespace
    from genma.smc import _extract_particles
    mu = np.arange(6.).reshape(2, 3)
    eta = np.stack([np.full_like(mu, .6), np.full_like(mu, .4)], axis=-1)
    idata = SimpleNamespace(posterior=xr.Dataset({
        "mu": (("chain", "draw"), mu),
        "tau": (("draw", "chain"), (mu + .7).T),
        "m_eta_paired": (("chain", "draw"), mu-3),
        "eta_sel": (("draw", "chain", "bin"), eta.transpose(1, 0, 2)),
    }))
    p = _extract_particles(idata, True, True, {"kind": "one"}, ["paired"],
                           {"paired": {"M_c": 4}}, pool_kappa_only=True)
    assert np.array_equal(p["mu"], mu.ravel())
    assert np.array_equal(p["tau"], (mu+.7).ravel())
    assert np.array_equal(p["m_eta_paired"], (mu-3).ravel())
    assert np.all(p["s_eta_paired"] == 0)
    assert np.allclose(p["omega_0"], 1.)
    assert np.allclose(p["omega_1"], .4)

def test_extreme_kappa_quadrature_nodes_do_not_break_assurance():
    posterior=pd.DataFrame({"mu":[.5,-.5,0.],"tau":[0.,0.,0.],
                            "m_eta_paired":[-120.,-120.,-120.],"s_eta_paired":[1.,1.,1.],
                            "draw_weight":[.4,.4,.2]})
    out=predict_replication(posterior,"paired",40,39,predictive_draws=100)
    # Vanishing error produces almost sure rejection for either nonzero
    # effect, and the ordinary .05 null rejection probability otherwise.
    assert out["assurance"]==pytest.approx(.81,abs=1e-6)

def test_smc_marginal_likelihood_uses_final_value_once_per_chain():
    pytest.importorskip("pymc")
    import xarray as xr
    from types import SimpleNamespace
    from genma.smc import _extract_smc_lml
    from scipy.special import logsumexp
    stats=xr.Dataset({
        "log_marginal_likelihood":(("chain","stage"),[[np.nan,-8,-5],[np.nan,-8,-7]]),
        "beta":(("chain","stage"),[[.3,.8,1],[.2,.7,1]])
    })
    assert _extract_smc_lml(SimpleNamespace(sample_stats=stats))==pytest.approx(logsumexp([-5,-7])-np.log(2))
    stats["beta"].values[0,-1]=.9
    with pytest.raises(ValueError,match="failed to reach"):
        _extract_smc_lml(SimpleNamespace(sample_stats=stats))
