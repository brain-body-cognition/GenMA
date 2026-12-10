"""Fit GenMA to the same 42 change-score experiments as the PET case."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from genma import fit_re_mle, predict_replication
from genma.smc import fit_contrast_robma
from genma.likelihood import reml_normal_meta
import pymc

HERE=Path(__file__).resolve().parent
SEED=20261210

def interval(v,w):
    order=np.argsort(v);v=np.asarray(v)[order];w=np.asarray(w)[order]
    return np.interp([.025,.975],np.cumsum(w)/w.sum(),v).tolist()

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--draws",type=int,default=750)
    p.add_argument("--chains",type=int,default=2)
    args=p.parse_args()
    data=pd.read_csv(HERE/"studies.csv")
    assert len(data)==42 and data.study.is_unique and data.reference.nunique()==23
    assert np.allclose(data.t,data.dy*np.sqrt(data.n_eff))
    fast=fit_re_mle(data)
    assert fast["converged"]
    # Numerical verification of the paper's conventional REML (z interval).
    reml=reml_normal_meta(data.dy,data.vi)
    paper=pd.read_csv(HERE/"pet-paper-case.csv").iloc[0]
    assert abs(reml["mu"]-paper.unadjusted)<1e-4
    assert abs(reml["lower"]-paper.unadjusted_lower)<1e-4
    assert abs(reml["upper"]-paper.unadjusted_upper)<1e-4
    print("Fast:",fast["mu_hat"],fast["tau_hat"],"REML:",reml,flush=True)
    fit=fit_contrast_robma(data,draws=args.draws,chains=args.chains,seed=SEED)
    post=fit["posterior_draws"]; models=fit["posterior_model_weights"]
    pred=predict_replication(fit,"one_sample",40,39,predictive_draws=30000,seed=SEED+1)
    assert len(models)==36 and len(post)==35*args.draws*args.chains+1
    assert np.isclose(post.draw_weight.sum(),1) and np.isfinite(models.log_ml).all()
    normal=post[post.has_mu & post.has_tau & post.bias.eq("none")]
    result={"source_commit":"81380c6c290d2ed28c0870610b73dd295dd52210",
            "n_experiments":len(data),"n_articles":data.reference.nunique(),
            "n_min":int(data.n.min()),"n_max":int(data.n.max()),
            "seed":SEED,"pymc":pymc.__version__,"draws_per_chain":args.draws,"chains":args.chains,
            "models":len(models),"particles":len(post),
            "fast":{k:float(fast[k]) for k in ["mu_hat","tau_hat"]},
            "reml":reml,
            "bayesian":{k:float(fit[k]) for k in ["mu_mean","mu_lower","mu_upper","mu_conditional_mean","P_no_adjustment","P_selection","P_PET","P_PEESE","re_mu_mean","re_mu_lower","re_mu_upper"]},
            "unadjusted_tau_mean":float(normal.tau.mean()),
            "probability_effect":float(models.loc[models.has_mu,"model_weight"].sum()),
            "probability_heterogeneity":float(models.loc[models.has_tau,"model_weight"].sum()),
            "tau_mean":float(np.average(post.tau,weights=post.draw_weight)),
            "tau_interval":interval(post.tau,post.draw_weight),
            "prediction":{k:pred[k] for k in ["assurance","delta_interval","t_interval","p_significant_positive","p_significant_negative"]},
            "max_chain_log_ml_range":float(models.chain_log_ml_range.max())}
    checks=[]
    for chain in range(args.chains):
        vals=np.array([v[chain] if len(v)>0 else l for v,l in zip(models.chain_log_ml,models.log_ml)])
        logw=np.log(models.prior_weight)+vals
        probs=np.exp(logw-np.logaddexp.reduce(logw))
        pp=post[(post.chain_index==chain)|post.chain_index.isna()].copy()
        pmap=dict(zip(models.model_id,probs))
        pp["w"]=pp.model_id.map(pmap)/np.where(pp.chain_index.isna(),1,args.draws)
        assert np.isclose(pp.w.sum(),1)
        checks.append(dict(mu_mean=float(np.average(pp.mu,weights=pp.w)),
                           mu_interval=interval(pp.mu,pp.w),
                           probability_effect=float(probs[models.has_mu].sum())))
    result["chain_checks"]=checks
    (HERE/"results.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    post.to_csv(HERE/"posterior.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    models.to_csv(HERE/"model-weights.csv",index=False)
    pred["predictive_draws"].to_csv(HERE/"prediction.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    print(json.dumps(result,indent=2),flush=True)
    from plot import render
    render(HERE)

if __name__=="__main__":
    main()
