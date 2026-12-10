"""Two-step choice from OpenCogData matrices in the pinned public archive."""
from pathlib import Path
import argparse
import hashlib
import json
from io import BytesIO
from urllib.request import urlopen
import numpy as np
import pandas as pd
from genma import fit_re_mle, predict_replication
from genma.smc import fit_contrast_robma

OUT = Path(__file__).resolve().parent
URL = "https://raw.githubusercontent.com/shanelindsay/single-correlation-variance/7d3ad8e83033980650e38d91d7e41d3714de16e9/data/matrices.csv"
SHA = "dafdb90a4f9170d2ee5dbaffd180d63a1fd2b9a4741767a0a32ccb4dd50f4fb5"
CASES = {
 ("decker2016", "Decker in-lab cohort (via Nussenbaum et al. reanalysis)"): ("Decker et al. (2016)",80,("loss","win","rare","common")),
 ("potter2017","N74"): ("Potter et al. (2017)",74,("Rewarded","Unrewarded","Common","Rare")),
 ("dasilva2020","magic_carpet"): ("da Silva & Hare (2020), magic carpet",24,("Rewarded","Unrewarded","Common","Rare")),
 ("dasilva2020","spaceship"): ("da Silva & Hare (2020), spaceship",21,("Rewarded","Unrewarded","Common","Rare")),
 ("seow2021","seow2021 twostep"): ("Seow et al. (2021)",192,("rewarded","non_rewarded","common","rare")),
}

def extract(data):
    assert hashlib.sha256(data).hexdigest()==SHA
    archive=pd.read_csv(BytesIO(data)); source=archive[archive.source.eq("OpenCogData")]
    rows=[]; cells=["a1b1","a1b2","a2b1","a2b2"]; c=np.array([1.,-1.,-1.,1.])
    for (key,sample),(study,n,labels) in CASES.items():
        match=source[source.citation_key.eq(key)&source["sample"].eq(sample)]
        assert len(match)==1, (key,sample)
        r=match.iloc[0]
        assert tuple(r[x] for x in ["a1","a2","b1","b2"])==labels
        assert int(r.n)==n and r.outcome in {"stay probability","stay mean"}
        assert r.factor_a in {"reward","previous_reward"} and r.factor_b in {"transition","previous_transition"}
        sd=r[[f"sd_{x}" for x in cells]].to_numpy(float)
        means=r[[f"mean_{x}" for x in cells]].to_numpy(float)
        R=np.eye(4); R[np.triu_indices(4,1)]=r[["r_12","r_13","r_14","r_23","r_24","r_34"]].to_numpy(float)
        R=R+R.T-np.eye(4); S=R*np.outer(sd,sd)
        assert np.linalg.eigvalsh(S).min()>0
        # The Hartley lab original source recodes lasttransR -1 as common, +1 as rare.
        # The archive inverted these labels for Decker and Potter; reverse those interactions.
        sign = -1 if key in {"decker2016", "potter2017"} else 1
        interaction=float(sign * means@c); ref=float(np.sqrt(np.mean(sd**2))); err=float(np.sqrt(c@S@c))
        rows.append(dict(study=study,citation_key=key,matrix_id=r.matrix_id,n=n,design="within_2x2",
                         n_eff=n,df=n-1,t=interaction*np.sqrt(n)/err,khat=err/ref,
                         raw_interaction=interaction,reference_sd=ref,contrast_sd=err,d_obs=interaction/ref))
    return pd.DataFrame(rows)

def wquantile(v,w,p):
    i=np.argsort(v); c=np.cumsum(np.asarray(w)[i]); return np.interp(p,c/c[-1],np.asarray(v)[i]).tolist()

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument("--archive",type=Path)
    p.add_argument("--draws",type=int,default=500); p.add_argument("--chains",type=int,default=2)
    args=p.parse_args()
    data=args.archive.read_bytes() if args.archive else urlopen(URL,timeout=30).read()
    df=extract(data); df.to_csv(OUT/"studies.csv",index=False)
    inputs=df[["design","n_eff","df","t","khat"]]
    fast=fit_re_mle(inputs)
    print(df.to_string(index=False),flush=True); print("Fast",fast,flush=True)
    fit=fit_contrast_robma(inputs,draws=args.draws,chains=args.chains,seed=20261211)
    posterior=fit["posterior_draws"]; weights=fit["posterior_model_weights"]
    pred=predict_replication(fit,"within_2x2",n_eff=100,df=99,predictive_draws=30000,seed=20261211)
    assert len(weights)==36 and np.isfinite(weights.log_ml).all() and np.isclose(posterior.draw_weight.sum(),1)
    summary=dict(n_studies=len(df),n_participants=int(df.n.sum()),draws=args.draws,chains=args.chains,
        particles=len(posterior),fast={k:float(fast[k]) for k in ("mu_hat","tau_hat","within_2x2_median_kappa")},
        bayes={k:float(fit[k]) for k in ("mu_mean","mu_lower","mu_upper","mu_conditional_mean","P_no_adjustment","P_selection","P_PET","P_PEESE")},
        P_effect=float(weights.loc[weights.has_mu,"model_weight"].sum()),P_heterogeneity=float(weights.loc[weights.has_tau,"model_weight"].sum()),
        tau_mean=float(np.average(posterior.tau,weights=posterior.draw_weight)),tau_interval=wquantile(posterior.tau,posterior.draw_weight,[.025,.975]),
        prediction={k:pred[k] for k in ("assurance","delta_interval","kappa_interval","t_interval")},
        max_chain_log_ml_range=float(weights.chain_log_ml_range.max()))
    cc=[]
    for chain in range(args.chains):
        l=np.log(weights.prior_weight.to_numpy())+np.array([v[chain] for v in weights.chain_log_ml])
        w=np.exp(l-np.logaddexp.reduce(l)); sub=posterior[posterior.chain_index==chain].copy()
        sub["w"]=sub.model_id.map(dict(zip(weights.model_id,w)))/args.draws
        cc.append(dict(mu=float(np.average(sub.mu,weights=sub.w)),mu_interval=wquantile(sub.mu,sub.w,[.025,.975]),P_effect=float(w[weights.has_mu].sum())))
    summary["chain_checks"]=cc
    (OUT/"results.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")
    posterior.to_csv(OUT/"posterior.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    weights.to_csv(OUT/"model_weights.csv",index=False)
    pred["predictive_draws"].to_csv(OUT/"prediction.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    print(json.dumps(summary,indent=2),flush=True)
    from plot import render
    render(OUT)

if __name__=="__main__":
    main()
