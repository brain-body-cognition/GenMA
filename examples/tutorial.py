"""Fit a synthetic mixed-design literature and render a worked tutorial.

Run from the repository root after installing .[bayesian,plots].
"""
import argparse
import json
import platform
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from genma import fit_re_mle, simulate_studies, predict_replication
from genma.smc import fit_contrast_robma
import pymc

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "examples" / "tutorial"
MU, TAU, SEED = .45, .14, 20261210


def generate():
    rng = np.random.default_rng(SEED)
    # All three designs estimate a contrast in reference outcome SDs.
    specs = [
        dict(design="two_group", n=n, covariance=np.eye(2), mu_true=MU, tau_true=TAU)
        for n in (50, 60, 75, 80)
    ]
    specs += [
        dict(design="paired", n=n, covariance=np.array([[1.,r],[r,1.]]), mu_true=MU, tau_true=TAU)
        for n,r in zip((30,35,45,55,60,70,75,90),(.3,.5,.6,.7,.75,.8,.6,.75))
    ]
    specs += [
        dict(design="mixed_2x2", n=n, covariance=np.array([[1.,r,0.,0.],[r,1.,0.,0.],[0.,0.,1.,r],[0.,0.,r,1.]]), mu_true=MU,tau_true=TAU)
        for n,r in zip((40,45,50,60),(.45,.6,.7,.75))
    ]
    sim = simulate_studies(rng, specs)
    data=sim[["design","n_eff","df","t","khat"]].copy()
    full=data.copy()
    data.loc[[5,9,13],"khat"]=np.nan
    data.insert(0,"study",[f"S{i+1:02d}" for i in range(len(data))])
    full.insert(0,"study",data.study)
    full["d_observed"]=sim["d_obs"]
    full["delta_true"]=sim["delta_true"]
    return data,full


def summary(fit, pred, data, fast, draws, chains):
    w=fit["posterior_model_weights"]
    p=fit["posterior_draws"]
    incl=lambda key: float(w.loc[w[key],"model_weight"].sum())
    result={"seed":SEED,"true_mu":MU,"true_tau":TAU,"n_studies":len(data),"draws_per_chain":draws,
            "chains":chains,"n_models":len(w),"n_particles":len(p),
            "software":{"python":platform.python_version(),"pymc":pymc.__version__,"numpy":np.__version__},
            "fast":{k:float(fast[k]) for k in ["mu_hat","tau_hat","paired_median_kappa"]},
            "bayesian":{k:float(fit[k]) for k in ["mu_mean","mu_lower","mu_upper","mu_conditional_mean","re_mu_mean","re_mu_lower","re_mu_upper","P_no_adjustment","P_selection","P_PET","P_PEESE"]},
            "P_effect":incl("has_mu"),"P_heterogeneity":incl("has_tau"),
            "tau_mean":float(np.average(p.tau,weights=p.draw_weight)),
            "prediction":{k:pred[k] for k in ["assurance","delta_interval","t_interval","kappa_interval","p_significant_positive","p_significant_negative"]},
            "max_chain_log_ml_range":float(w.chain_log_ml_range.max())}
    # Between-chain sensitivity: recompute model weights and pooled posterior summaries
    # using each independent SMC chain's marginal likelihoods and particles.
    # This assesses numerical reproducibility, not statistical sampling uncertainty.
    chain_results=[]
    for chain in range(chains):
        logw=np.log(w.prior_weight.to_numpy())+np.array([v[chain] for v in w.chain_log_ml])
        ww=np.exp(logw-np.logaddexp.reduce(logw))
        pp=p[p.chain_index==chain].copy()
        lookup=dict(zip(w.model_id,ww))
        pp["draw_weight"]=pp.model_id.map(lookup)/draws
        order=np.argsort(pp.mu.to_numpy())
        v=pp.mu.to_numpy()[order]; cum=np.cumsum(pp.draw_weight.to_numpy()[order])
        chain_results.append({"mu_mean":float(np.average(pp.mu,weights=pp.draw_weight)),
                              "mu_interval":np.interp([.025,.975],cum,v).tolist(),
                              "P_effect":float(ww[w.has_mu].sum()),"P_heterogeneity":float(ww[w.has_tau].sum())})
    result["chain_checks"]=chain_results
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--draws",type=int,default=500)
    parser.add_argument("--chains",type=int,default=2)
    args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    data,full=generate()
    data.to_csv(OUT/"studies.csv",index=False)
    full.to_csv(OUT/"simulation_truth.csv",index=False)
    fast=fit_re_mle(data)
    assert fast["converged"],fast
    print("Fast fit",fast["mu_hat"],fast["tau_hat"],flush=True)
    fit=fit_contrast_robma(data,draws=args.draws,chains=args.chains,seed=SEED)
    pred=predict_replication(fit,"paired",n_eff=60,df=59,kappa=np.sqrt(.6),predictive_draws=30000,seed=SEED)
    result=summary(fit,pred,data,fast,args.draws,args.chains)
    assert np.isclose(fit["posterior_draws"].draw_weight.sum(),1)
    fit["posterior_draws"].to_csv(OUT/"posterior.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    fit["posterior_model_weights"].to_csv(OUT/"model_weights.csv",index=False)
    pred["predictive_draws"].to_csv(OUT/"prediction.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    (OUT/"results.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(json.dumps(result,indent=2),flush=True)
    from tutorial_plots import render
    render(OUT)

if __name__=="__main__":
    main()
