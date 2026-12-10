"""PyMC Sequential Monte Carlo (SMC) 36-model Bayesian model averaging for (t, kappa)."""

from __future__ import annotations

import os
os.environ.setdefault("PYTENSOR_FLAGS", "cxx=")
import gc

import numpy as np
import pandas as pd
from scipy.special import expit, logsumexp
from scipy.stats import norm

import pymc as pm
import pytensor.tensor as pt

from .likelihood import (
    BIAS_SPECS,
    EMPIRICAL_KAPPA_PRIORS,
    LOG_2PI,
    gh_quad_nodes,
    joint_loglik_np,
    prepare_studies,
)

from .diagnostics import kappa_counts
from .incomplete import incomplete_loglik
from .reporting import exact_reporting_logprob

MU_SD = float(1.0 / np.sqrt(2.0))     # RoBMA 4.0 Normal(0, 1/sqrt(2))
TAU_SD = float(1.0 / np.sqrt(8.0))    # RoBMA 4.0 HalfNormal(0, 1/sqrt(8))
INV_SQRT2 = float(1.0 / np.sqrt(2.0))


def pt_norm_cdf(z):
    return 0.5 * pt.erfc(-z * INV_SQRT2)


def build_exact_loglik_pt(
    blocks: dict[str, dict],
    mu, tau,
    eta_vars: dict[str, tuple],
    bias_spec: dict,
    bias_var=None,
    direction: float = 1.0,
    Q_h: int = 31,
):
    """Build the same stable likelihood as the numerical backend in PyTensor."""
    from .exact_modes import joint_loglik_backend
    return joint_loglik_backend(blocks,mu,tau,eta_vars,bias_spec,bias_var,direction,
                                Q_h,gh_quad_nodes,backend="pytensor")


def build_exact_loglik_op(blocks,mu,tau,eta_vars,bias_spec,bias_var=None,
                          direction=1.,Q_h=31):
    """A deterministic NumPy likelihood Op for gradient-free PyMC SMC.

    The full symbolic builder remains available and evaluates the same law.
    Encapsulating the adaptive quadrature avoids compiling a large graph
    separately for each of 36 SMC models.
    """
    from pytensor.graph.op import Op
    from pytensor.graph.basic import Apply
    active=[c for c in ("paired","within_2x2") if c in blocks]
    selection=bias_spec["kind"] in ("one","two")
    kind="selection" if selection else bias_spec["kind"]

    class NumericalLikelihood(Op):
        def make_node(self,*args):
            vals=[pt.cast(pt.as_tensor_variable(x),"float64") for x in args]
            if any(v.ndim!=0 for v in vals[:-1]) or vals[-1].ndim!=(1 if selection else 0):
                raise TypeError("Unexpected likelihood parameter dimensions")
            return Apply(self,vals,[pt.dscalar()])

        def perform(self,node,inputs,outputs):
            scalar=inputs[:2+2*len(active)]
            valid=all(np.isfinite(x) for x in scalar)
            m,t=map(float,scalar[:2])
            pars={c:(float(scalar[2+2*j]),float(scalar[3+2*j])) for j,c in enumerate(active)}
            bias=inputs[-1]
            valid=valid and t>=0 and all(v[1]>=0 for v in pars.values()) and np.all(np.isfinite(bias))
            if selection:
                valid=valid and np.all((bias>0)&(bias<=1))
            if not valid:
                value=-np.inf
            else:
                value=joint_loglik_np(blocks,m,t,pars,bias_kind=kind,bias_param=bias,
                    sel_name=bias_spec.get("name"),direction=direction,Q_h=Q_h)
                if np.isnan(value):
                    raise FloatingPointError("Numerical likelihood returned NaN")
            outputs[0][0]=np.asarray(value,dtype="float64")

        def infer_shape(self,fgraph,node,shapes):
            return [()]

    args=[mu,tau]
    for c in active:args.extend(eta_vars[c])
    args.append(0. if bias_var is None else bias_var)
    return NumericalLikelihood()(*args)


def _sample_exact_smc(likelihood_backend,**kwargs):
    if likelihood_backend=="symbolic":
        return pm.sample_smc(**kwargs)
    # The adaptive numeric kernel is a Python Op, so request the Python
    # linker explicitly rather than a JIT backend that cannot lower it.
    import inspect
    from pytensor.compile.mode import Mode
    if "compile_kwargs" in inspect.signature(pm.sample_smc).parameters:
        return pm.sample_smc(compile_kwargs={"mode":Mode(linker="py",optimizer="fast_compile")},**kwargs)
    import pytensor
    with pytensor.config.change_flags(mode="FAST_COMPILE",linker="py"):
        return pm.sample_smc(**kwargs)


def _terminal_by_chain(stats, name):
    dat = stats[name]
    if "chain" not in dat.dims:
        raise ValueError(f"SMC {name} has no chain axis")
    raw = dat.transpose("chain", ...).values
    terminal = []
    for chain in raw:
        values = np.concatenate([np.asarray(v,dtype=float).ravel() for v in np.ravel(chain)])
        if not len(values) or not np.isfinite(values[-1]):
            raise ValueError(f"SMC chain has no finite terminal {name}")
        terminal.append(float(values[-1]))
    return tuple(terminal)


def _extract_smc_diagnostics(idata):
    stats = idata.sample_stats
    terminal = _terminal_by_chain(stats, "log_marginal_likelihood")
    if "beta" in stats:
        beta = _terminal_by_chain(stats, "beta")
        if len(beta) != len(terminal) or not np.allclose(beta, 1., rtol=0., atol=1e-8):
            raise ValueError("SMC chain failed to reach the posterior (beta=1)")
    return terminal


def _extract_smc_lml(idata) -> float:
    terminal = _extract_smc_diagnostics(idata)
    return float(logsumexp(terminal)-np.log(len(terminal)))


def _extract_particles(idata, has_mu, has_tau, bias_spec, active_cls=(), blocks=None,
                       pool_kappa_only=False):
    """Flatten chain/draw axes together, retaining all parameters of each particle."""
    pp = idata.posterior
    n = pp.sizes["chain"] * pp.sizes["draw"]

    def scalar(name):
        return pp[name].transpose("chain", "draw").values.reshape(n).astype(float)

    values = {
        "mu": scalar("mu") if has_mu else np.zeros(n),
        "tau": scalar("tau") if has_tau else np.zeros(n),
        "chain_index": np.repeat(np.arange(pp.sizes["chain"]),pp.sizes["draw"]),
        "draw_index": np.tile(np.arange(pp.sizes["draw"]),pp.sizes["chain"]),
    }
    for c in active_cls:
        me = scalar(f"m_eta_{c}")
        se = np.zeros(n) if pool_kappa_only else scalar(f"s_eta_{c}")
        values[f"m_eta_{c}"] = me
        values[f"s_eta_{c}"] = se
        # This describes the population median, not a future study's kappa.
        values[f"kappa_{c}_median"] = np.sqrt(blocks[c]["M_c"] * expit(me))
    if bias_spec["kind"] in ("pet", "peese"):
        values["bias_parameter"] = scalar(bias_spec["kind"])
    elif bias_spec["kind"] in ("one", "two"):
        eta = pp["eta_sel"]
        extra = [d for d in eta.dims if d not in ("chain", "draw")]
        eta = eta.transpose("chain", "draw", *extra).values.reshape(n, -1)
        omega = np.cumsum(eta[:, ::-1], axis=1)[:, ::-1]
        for j in range(omega.shape[1]):
            values[f"omega_{j}"] = omega[:, j]
    return values


def fit_contrast_robma(
    df: pd.DataFrame,
    prior_map: dict[str, str] | None = None,
    direction: float = 1.0,
    draws: int = 750,
    chains: int = 2,
    seed: int = 20261209,
    Q_fixed: int = 61,
    Q_latent: int = 35,
    Q_h: int = 31,
    pool_kappa_only: bool = False,
    retain_draws: bool = True,
    prior_overrides: dict[str, dict] | None = None,
    likelihood_backend: str = "numpy",
) -> dict:
    """Fit the full ensemble, returning scalar summaries and joint weighted draws.

    Set retain_draws=False if only the scalar summaries are wanted.
    The default numerical Op and optional symbolic backend share the same
    adaptive likelihood; SMC does not require gradients.
    """
    if likelihood_backend not in ("numpy","symbolic"):
        raise ValueError("likelihood_backend must be 'numpy' or 'symbolic'")
    builder=build_exact_loglik_op if likelihood_backend=="numpy" else build_exact_loglik_pt
    blocks = prepare_studies(df, Q_fixed=Q_fixed, Q_latent=Q_latent)
    prior_map = prior_map or {"paired": "broad_paired", "within_2x2": "broad_2x2"}
    active_cls = [c for c in ["paired", "within_2x2"] if c in blocks]
    q_h_use = 1 if pool_kappa_only else Q_h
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

    results = []
    for has_mu in [False, True]:
        for has_tau in [False, True]:
            for b_idx, b in enumerate(BIAS_SPECS):
                prior_w = 0.25 * b["weight"]
                m_seed = int(seed) + 100 * (int(has_mu) * 2 + int(has_tau)) + b_idx

                # Analytic 0-parameter shortcut when only fixed-kappa studies exist
                if (not active_cls) and (not has_mu) and (not has_tau) and b["kind"] == "none":
                    lml = joint_loglik_np(blocks, mu=0.0, tau=0.0)
                    results.append({
                        "has_mu": False, "has_tau": False, "bias": "none", "family": "none",
                        "prior_w": prior_w, "log_ml": lml,
                        "mu_draws": np.zeros(draws * chains), "tau_draws": np.zeros(draws * chains),
                        "kappa_draws": {},
                        "particles": {"mu": np.zeros(1), "tau": np.zeros(1)},
                    })
                    continue

                with pm.Model():
                    mu = pm.Normal("mu", mu=0.0, sigma=MU_SD) if has_mu else pt.as_tensor_variable(0.0)
                    tau = pm.HalfNormal("tau", sigma=TAU_SD) if has_tau else pt.as_tensor_variable(0.0)

                    eta_vars = {}
                    for c in active_cls:
                        pr = priors[c]
                        m_e = pm.Normal(f"m_eta_{c}", mu=pr["m_mean"], sigma=pr["m_sd"])
                        s_e = (
                            pt.as_tensor_variable(0.0)
                            if pool_kappa_only
                            else pm.HalfNormal(f"s_eta_{c}", sigma=pr["s_scale"])
                        )
                        eta_vars[c] = (m_e, s_e)

                    if b["kind"] == "none":
                        b_var = None
                    elif b["kind"] == "pet":
                        b_var = pm.HalfCauchy("pet", beta=1.0)
                    elif b["kind"] == "peese":
                        b_var = pm.HalfCauchy("peese", beta=5.0)
                    else:
                        K_bins = len(b["steps"]) + 1
                        eta_d = pm.Dirichlet("eta_sel", a=np.ones(K_bins))
                        b_var = pt.cumsum(eta_d[::-1])[::-1]

                    ll = builder(blocks,mu,tau,eta_vars,b,bias_var=b_var,direction=direction,Q_h=q_h_use)
                    pm.Potential("lik", ll)
                    idata = _sample_exact_smc(likelihood_backend,
                        draws=draws, chains=chains, cores=1, random_seed=m_seed, progressbar=False
                    )
                    chain_lmls = _extract_smc_diagnostics(idata)
                    lml = float(logsumexp(chain_lmls)-np.log(len(chain_lmls)))
                    particles = _extract_particles(idata, has_mu, has_tau, b, active_cls,
                                                   blocks, pool_kappa_only)
                    mu_d, tau_d = particles["mu"], particles["tau"]
                    kd = {c: particles[f"kappa_{c}_median"] for c in active_cls}
                    del idata
                    results.append({
                        "has_mu": has_mu, "has_tau": has_tau, "bias": b["name"], "family": b["family"],
                        "prior_w": prior_w, "log_ml": lml,
                        "mu_draws": mu_d, "tau_draws": tau_d, "kappa_draws": kd,
                        "particles": particles, "chain_log_ml": chain_lmls,
                    })
            gc.collect()
    gc.collect()

    summaries = _summarise_ensemble(results, active_cls, seed=seed, retain_draws=retain_draws)
    summaries.update(n_studies=len(df),likelihood_backend=likelihood_backend, **kappa_counts(blocks))
    return summaries


def _summarise_ensemble(results: list[dict], active_cls: list[str], seed: int,
                        retain_draws: bool = True) -> dict:
    log_post = np.array([np.log(r["prior_w"]) + r["log_ml"] for r in results])
    if not np.any(np.isfinite(log_post)) or np.any(np.isnan(log_post)) or np.any(np.isposinf(log_post)):
        raise ValueError("Invalid ensemble log marginal likelihoods; inspect model fits.")
    post_w = np.exp(log_post - logsumexp(log_post))

    p_eff = float(sum(w for w, r in zip(post_w, results) if r["has_mu"]))
    p_het = float(sum(w for w, r in zip(post_w, results) if r["has_tau"]))
    p_none = float(sum(w for w, r in zip(post_w, results) if r["family"] == "none"))
    p_sel = float(sum(w for w, r in zip(post_w, results) if r["family"] == "selection"))
    p_pet = float(sum(w for w, r in zip(post_w, results) if r["family"] == "pet"))
    p_peese = float(sum(w for w, r in zip(post_w, results) if r["family"] == "peese"))

    def odds(p: float) -> float:
        p = float(np.clip(p, 1e-12, 1.0 - 1.0e-12))
        return p / (1.0 - p)

    rng = np.random.default_rng(seed)
    n_mix = 10000
    # Sample model once, then sample a single row of that model's posterior.
    # All marginal summaries below use that exact joint resample.
    counts = rng.multinomial(n_mix, post_w)
    indices = [rng.integers(len(r["mu_draws"]), size=cnt) if cnt > 0 else np.array([], dtype=int)
               for cnt, r in zip(counts, results)]
    mix_mu = np.concatenate([r["mu_draws"][idx] for idx, r in zip(indices, results)])

    alt_w = np.array([w if r["has_mu"] else 0.0 for w, r in zip(post_w, results)])
    if alt_w.sum() > 0:
        alt_counts = rng.multinomial(n_mix, alt_w / alt_w.sum())
        cond_mu = np.concatenate([
            rng.choice(r["mu_draws"], size=cnt, replace=True)
            for cnt, r in zip(alt_counts, results) if cnt > 0
        ])
    else:
        cond_mu = np.array([np.nan])

    # Unadjusted random-effects posterior (has_mu=True, has_tau=True, bias='none')
    re_entry = next(r for r in results if r["has_mu"] and r["has_tau"] and r["bias"] == "none")
    re_mu = re_entry["mu_draws"]

    out = {
        "mu_mean": float(np.mean(mix_mu)),
        "mu_lower": float(np.quantile(mix_mu, 0.025)),
        "mu_upper": float(np.quantile(mix_mu, 0.975)),
        "mu_conditional_mean": float(np.mean(cond_mu)),
        "re_mu_mean": float(np.mean(re_mu)),
        "re_mu_lower": float(np.quantile(re_mu, 0.025)),
        "re_mu_upper": float(np.quantile(re_mu, 0.975)),
        "BF10_effect": odds(p_eff),
        "BF_heterogeneity": odds(p_het),
        "BF_bias": odds(1.0 - p_none),
        "P_no_adjustment": p_none,
        "P_selection": p_sel,
        "P_PET": p_pet,
        "P_PEESE": p_peese,
        "P_PET_PEESE": p_pet + p_peese,
    }

    for c in active_cls:
        k_mix = np.concatenate([
            r["kappa_draws"][c][idx]
            for idx, r in zip(indices, results)
        ])
        out[f"kappa_{c}_median"] = float(np.median(k_mix))
        out[f"kappa_{c}_lower"] = float(np.quantile(k_mix, 0.025))
        out[f"kappa_{c}_upper"] = float(np.quantile(k_mix, 0.975))

    if retain_draws:
        model_rows, frames = [], []
        for r, weight in zip(results, post_w):
            mid = f"mu{int(r['has_mu'])}_tau{int(r['has_tau'])}_{r['bias']}"
            metadata = {"model_id": mid, "has_mu": r["has_mu"], "has_tau": r["has_tau"],
                        "bias": r["bias"], "family": r["family"], "model_weight": weight}
            chain_lmls = r.get("chain_log_ml",())
            model_rows.append({**metadata, "prior_weight": r["prior_w"], "log_ml": r["log_ml"],
                               "chain_log_ml": chain_lmls,
                               "chain_log_ml_range": float(np.ptp(chain_lmls)) if chain_lmls else np.nan})
            frame = pd.DataFrame(r["particles"])
            if frame.empty:
                raise ValueError(f"Model {mid} has no posterior particles.")
            for col, value in metadata.items():
                frame[col] = value
            frame["particle_index"] = np.arange(len(frame))
            frame["draw_weight"] = weight / len(frame)
            frames.append(frame)
        out["posterior_draws"] = pd.concat(frames, ignore_index=True)
        out["posterior_model_weights"] = pd.DataFrame(model_rows)
    return out


def fit_normal_robma_smc(
    yi: np.ndarray,
    sei: np.ndarray,
    prec: np.ndarray | None = None,
    direction: float = 1.0,
    draws: int = 600,
    chains: int = 2,
    seed: int = 20261209,
    retain_draws: bool = True,
) -> dict:
    """Fit the 36-model normal-likelihood RoBMA 4.0 specification on (yi, sei) via PyMC SMC."""
    yi = np.asarray(yi, dtype=np.float64)
    sei = np.asarray(sei, dtype=np.float64)
    vi = sei ** 2
    prec_arr = np.asarray(prec if prec is not None else sei, dtype=np.float64)
    prec2_arr = prec_arr ** 2

    y_pt = pt.as_tensor_variable(yi)
    v_pt = pt.as_tensor_variable(vi)
    p_pt = pt.as_tensor_variable(prec_arr)
    p2_pt = pt.as_tensor_variable(prec2_arr)

    sel_cache = {}
    y_dir = direction * yi
    for b in BIAS_SPECS:
        if b["family"] == "selection":
            steps = b["steps"]
            if b["kind"] == "one":
                z_crits = np.array([norm.ppf(1.0 - c) for c in steps])
                y_crits = sei[:, None] * z_crits[None, :]
                bin_idx = np.sum(y_dir[:, None] < y_crits, axis=1).astype(np.int64)
            else:
                z_crits = np.array([norm.ppf(1.0 - 0.5 * c) for c in steps])
                y_crits = sei[:, None] * z_crits[None, :]
                bin_idx = np.sum(np.abs(y_dir)[:, None] < y_crits, axis=1).astype(np.int64)
            sel_cache[b["name"]] = (y_crits, bin_idx)

    results = []
    for has_mu in [False, True]:
        for has_tau in [False, True]:
            for b_idx, b in enumerate(BIAS_SPECS):
                prior_w = 0.25 * b["weight"]
                m_seed = int(seed) + 100 * (int(has_mu) * 2 + int(has_tau)) + b_idx

                if (not has_mu) and (not has_tau) and b["kind"] == "none":
                    lml = float(np.sum(-0.5 * LOG_2PI - 0.5 * np.log(vi) - 0.5 * (yi ** 2) / vi))
                    results.append({
                        "has_mu": False, "has_tau": False, "bias": "none", "family": "none",
                        "prior_w": prior_w, "log_ml": lml,
                        "mu_draws": np.zeros(draws * chains), "tau_draws": np.zeros(draws * chains),
                        "kappa_draws": {},
                        "particles": {"mu": np.zeros(1), "tau": np.zeros(1)},
                    })
                    continue

                with pm.Model():
                    mu = pm.Normal("mu", mu=0.0, sigma=MU_SD) if has_mu else pt.as_tensor_variable(0.0)
                    tau = pm.HalfNormal("tau", sigma=TAU_SD) if has_tau else pt.as_tensor_variable(0.0)
                    tot_v = v_pt + tau ** 2
                    tot_sd = pt.sqrt(tot_v)

                    if b["kind"] == "none":
                        ll = pt.sum(-0.5 * LOG_2PI - 0.5 * pt.log(tot_v) - 0.5 * ((y_pt - mu) ** 2) / tot_v)
                    elif b["kind"] == "pet":
                        pet = pm.HalfCauchy("pet", beta=1.0)
                        mu_vec = mu + direction * pet * p_pt
                        ll = pt.sum(-0.5 * LOG_2PI - 0.5 * pt.log(tot_v) - 0.5 * ((y_pt - mu_vec) ** 2) / tot_v)
                    elif b["kind"] == "peese":
                        peese = pm.HalfCauchy("peese", beta=5.0)
                        mu_vec = mu + direction * peese * p2_pt
                        ll = pt.sum(-0.5 * LOG_2PI - 0.5 * pt.log(tot_v) - 0.5 * ((y_pt - mu_vec) ** 2) / tot_v)
                    else:
                        y_crits, bin_idx = sel_cache[b["name"]]
                        K_bins = len(b["steps"]) + 1
                        eta_d = pm.Dirichlet("eta_sel", a=np.ones(K_bins))
                        omega = pt.cumsum(eta_d[::-1])[::-1]
                        base_ll = pt.sum(-0.5 * LOG_2PI - 0.5 * pt.log(tot_v) - 0.5 * ((y_pt - mu) ** 2) / tot_v)
                        from .quadrature import log_normal_interval
                        yc_pt = pt.as_tensor_variable(y_crits)
                        mu_dir = direction * mu
                        # Work directly on disjoint signed normal intervals
                        # rather than flooring differences of CDF values.
                        pieces=[]
                        for j in range(K_bins):
                            hi=yc_pt[:,j-1] if j>0 else pt.ones_like(tot_sd)*np.inf
                            lo=yc_pt[:,j] if j<K_bins-1 else (
                                pt.zeros_like(tot_sd) if b["kind"]=="two" else pt.ones_like(tot_sd)*(-np.inf))
                            pos=log_normal_interval((lo-mu_dir)/tot_sd,(hi-mu_dir)/tot_sd,"pytensor")
                            if b["kind"]=="two":
                                neg=log_normal_interval((-hi-mu_dir)/tot_sd,(-lo-mu_dir)/tot_sd,"pytensor")
                                pos=pt.logaddexp(pos,neg)
                            pieces.append(pos+pt.log(omega[j]))
                        log_z=pt.logsumexp(pt.stack(pieces,axis=1),axis=1)
                        ll=base_ll+pt.sum(pt.log(omega[bin_idx])-log_z)


                    pm.Potential("lik", ll)
                    idata = pm.sample_smc(
                        draws=draws, chains=chains, cores=1, random_seed=m_seed, progressbar=False
                    )
                    chain_lmls = _extract_smc_diagnostics(idata)
                    lml = float(logsumexp(chain_lmls)-np.log(len(chain_lmls)))
                    particles = _extract_particles(idata, has_mu, has_tau, b)
                    mu_d, tau_d = particles["mu"], particles["tau"]
                    del idata
                    results.append({
                        "has_mu": has_mu, "has_tau": has_tau, "bias": b["name"], "family": b["family"],
                        "prior_w": prior_w, "log_ml": lml,
                        "mu_draws": mu_d, "tau_draws": tau_d, "kappa_draws": {},
                        "particles": particles, "chain_log_ml": chain_lmls,
                    })
            gc.collect()
    gc.collect()

    return _summarise_ensemble(results, [], seed=seed, retain_draws=retain_draws)


def fit_design_transport_bf(
    df: pd.DataFrame,
    prior_map: dict[str, str] | None = None,
    delta_sd: float = 0.50,
    draws: int = 1000,
    chains: int = 2,
    seed: int = 20261209,
    *,
    moderator_col: str | None = None,
    levels: tuple | None = None,
    common_effect_scale: str | None = None,
    likelihood_backend: str = "numpy",
) -> dict:
    """Compare invariant and two-level moderated outcome-scale effects via SMC.

    The moderator is explicitly supplied, never inferred from kappa class.
    With ordered levels (A, B), delta_design represents mu_B - mu_A.
    common_effect_scale must declare the scientific contrast/reference-SD
    scale shared by both levels; if an effect_scale column is present, it must
    agree for every row. The caller remains responsible for harmonising effects.
    This compares unadjusted random-effects models with shared heterogeneity
    and shared sensitivity hyperparameters, not publication-bias models.
    """
    if likelihood_backend not in ("numpy","symbolic"):
        raise ValueError("likelihood_backend must be 'numpy' or 'symbolic'")
    builder=build_exact_loglik_op if likelihood_backend=="numpy" else build_exact_loglik_pt
    if not isinstance(moderator_col, str) or not moderator_col or moderator_col not in df:
        raise ValueError("Specify a scientific moderator_col present in the data")
    if moderator_col in {"kappa_class", "khat", "d_obs", "t", "df", "n_eff"}:
        raise ValueError("moderator_col must describe a scientific design comparison, not an observed statistic or sensitivity class")
    if not isinstance(levels, (tuple, list)) or len(levels) != 2:
        raise ValueError("Specify exactly two ordered moderator levels")
    if not all(pd.api.types.is_scalar(x) and pd.notna(x) for x in levels) or levels[0] == levels[1]:
        raise ValueError("Moderator levels must be distinct, nonmissing scalars")
    if not isinstance(common_effect_scale, str) or not common_effect_scale.strip():
        raise ValueError("Declare the common_effect_scale shared across both levels")
    if "effect_scale" in df and (df["effect_scale"].isna().any() or
                                 not df["effect_scale"].eq(common_effect_scale).all()):
        raise ValueError("All rows must have the declared common effect scale")
    moderator = df[moderator_col]
    if moderator.isna().any() or not moderator.isin(levels).all():
        raise ValueError("All rows must have one of the two declared moderator levels")
    masks = [moderator.eq(level) for level in levels]
    if not all(mask.any() for mask in masks):
        raise ValueError("Both moderator levels must be represented by observed studies")
    if not np.isfinite(delta_sd) or delta_sd <= 0:
        raise ValueError("delta_sd must be finite and positive")
    blocks = [prepare_studies(df.loc[mask]) for mask in masks]
    prior_map = prior_map or {"paired": "broad_paired", "within_2x2": "broad_2x2"}
    active_cls = [c for c in ["paired", "within_2x2"] if any(c in b for b in blocks)]
    none_spec = BIAS_SPECS[0]

    lmls = {}
    delta_draws = None
    for mod_name, has_shift in [("invariant", False), ("moderated", True)]:
        with pm.Model():
            mu = pm.Normal("mu", mu=0.0, sigma=MU_SD)
            tau = pm.HalfNormal("tau", sigma=TAU_SD)
            d_shift = pm.Normal("delta_design", mu=0.0, sigma=delta_sd) if has_shift else pt.as_tensor_variable(0.0)
            eta_vars = {}
            for c in active_cls:
                pr = EMPIRICAL_KAPPA_PRIORS[prior_map[c]]
                m_e = pm.Normal(f"m_eta_{c}", mu=pr["m_mean"], sigma=pr["m_sd"])
                s_e = pm.HalfNormal(f"s_eta_{c}", sigma=pr["s_scale"])
                eta_vars[c] = (m_e, s_e)
            ll = (builder(blocks[0],mu-.5*d_shift,tau,eta_vars,none_spec)
                  + builder(blocks[1],mu+.5*d_shift,tau,eta_vars,none_spec))
            pm.Potential("lik", ll)
            idata = _sample_exact_smc(likelihood_backend,
                draws=draws, chains=chains, cores=1, random_seed=seed + (17 if has_shift else 0), progressbar=False
            )
            lmls[mod_name] = _extract_smc_lml(idata)
            if has_shift:
                delta_draws = idata.posterior["delta_design"].values.ravel().astype(np.float64)

    log_bf_01 = float(lmls["invariant"] - lmls["moderated"])
    counts = [kappa_counts(b) for b in blocks]
    return {
        "BF01_invariance": float(np.exp(np.clip(log_bf_01, -745., 709.))),
        "BF10_moderation": float(np.exp(np.clip(-log_bf_01, -745., 709.))),
        "log_BF01_invariance": log_bf_01,
        "delta_design_mean": float(np.mean(delta_draws)),
        "delta_design_lower": float(np.quantile(delta_draws, 0.025)),
        "delta_design_upper": float(np.quantile(delta_draws, 0.975)),
        "moderator_col": moderator_col, "moderator_levels": tuple(levels),
        "common_effect_scale": common_effect_scale,
        "likelihood_backend": likelihood_backend,
        "n_level0": int(masks[0].sum()), "n_level1": int(masks[1].sum()),
        "level0_counts": counts[0], "level1_counts": counts[1],
        "n_studies": len(df),
        **{key: counts[0][key] + counts[1][key] for key in counts[0]},
    }
