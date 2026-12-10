"""Reproducible participant-level and publication-holdout checks for GenMA.

The pinned public matrices supply covariance geometries; no participant raw
data are needed for this validation. Nothing is written unless --output is used.
"""
from pathlib import Path
import argparse
import hashlib
import json
from io import BytesIO
from urllib.request import urlopen
import sys
import numpy as np
import pandas as pd
from scipy.special import logit,expit,logsumexp
from scipy.stats import f, nct, t
from genma import fit_re_mle
from genma.likelihood import gh_quad_nodes, reml_normal_meta, prepare_studies, joint_loglik_np
from genma.simulation import simulate_study, C_INT, C_PAIRED

URL = "https://raw.githubusercontent.com/shanelindsay/single-correlation-variance/7d3ad8e83033980650e38d91d7e41d3714de16e9/data/matrices.csv"
SHA256 = "dafdb90a4f9170d2ee5dbaffd180d63a1fd2b9a4741767a0a32ccb4dd50f4fb5"
CELLS = ["a1b1","a1b2","a2b1","a2b2"]
SEED = 20261210

def load(path):
    data = Path(path).read_bytes() if path else urlopen(URL, timeout=30).read()
    if hashlib.sha256(data).hexdigest()!=SHA256:
        raise ValueError("Covariance archive checksum mismatch")
    d=pd.read_csv(BytesIO(data)); rows=[]
    for _,r in d.iterrows():
        sd=r[[f"sd_{x}" for x in CELLS]].to_numpy(float)
        R=np.eye(4)
        R[np.triu_indices(4,1)]=r[["r_12","r_13","r_14","r_23","r_24","r_34"]].to_numpy(float)
        R=R+R.T-np.eye(4); S=R*np.outer(sd,sd)
        if np.linalg.eigvalsh(S).min() <= 1e-12:
            continue
        ref=np.sqrt(np.mean(sd**2)); k=np.sqrt(C_INT@S@C_INT)/ref
        means=r[[f"mean_{x}" for x in CELLS]].to_numpy(float)
        d_obs=means@C_INT/ref
        if not 0<k<4: continue
        rows.append(dict(publication=r["citation_key"], n=int(r["n"]), S=S/ref**2,k=float(k),d=float(d_obs)))
    return rows

def geometry_check(rng,S,c,n,B=12000):
    dim=len(c); M=float(dim**2); nu=n-1; ce=1 if dim==2 else 1.6
    delta=.4; ref=np.sqrt(np.trace(S)/dim); k=np.sqrt(c@S@c)/ref
    X=rng.multivariate_normal(c*delta*ref/(c@c),S,size=(B,n))
    contrast=X@c
    err=contrast.std(axis=1,ddof=1); obs=err/np.sqrt(X.var(axis=1,ddof=1).mean(axis=1))
    tt=contrast.mean(axis=1)*np.sqrt(n)/err
    eta=logit((k*k)/M)
    observed=logit(np.clip(obs**2/M,1e-12,1-1e-12))-eta
    approx=f.ppf([.025,.5,.975],nu,ce*nu)
    q=np.log(approx)
    T=nct.ppf([.025,.975],nu,np.sqrt(n)*delta/k)
    return dict(n=n,kappa=float(k),t_coverage=float(np.mean((tt>T[0])&(tt<T[1]))),
                eta_coverage=float(np.mean((observed>q[0])&(observed<q[-1]))),
                eta_mean=float(observed.mean()),
                eta_sd=float(observed.std(ddof=1)), approximate_eta_sd=float(np.sqrt(
                    __import__("scipy.special").special.polygamma(1,nu/2)+
                    __import__("scipy.special").special.polygamma(1,ce*nu/2))),
                eta_interval=[float(x) for x in np.quantile(observed,[.025,.975])])

def holdout_check(rows,rng):
    pubs=np.unique([r["publication"] for r in rows]); test=set(rng.choice(pubs,len(pubs)//4,replace=False))
    tr=[r for r in rows if r["publication"] not in test]
    te=[r for r in rows if r["publication"] in test]
    eta=np.array([logit(r["k"]**2/16) for r in tr])
    m,s=eta.mean(),eta.std(ddof=1)
    z,lw,_=gh_quad_nodes(41)
    def evaluate(center,spread):
        log_scores=[]; recon_errors=[]
        for r in te:
            h=logit(r["k"]**2/16); nu=r["n"]-1
            eta_nodes=center+spread*z
            lograt=h-eta_nodes
            # eta_hat | eta is eta + log(F(df, 1.6df)).
            log_scores.append(float(logsumexp(lw+f.logpdf(np.exp(lograt),nu,1.6*nu)+lograt)))
            # Expected sample standardised effect from signed t with no observed
            # kappa, using population median kappa proxy; target is sample d,
            # not the unknown true study effect.
            k_predict=np.sqrt(16*expit(center))
            recon_errors.append((r["d"]*k_predict/r["k"]-r["d"])**2)
        return dict(mean_eta_log_score=float(np.mean(log_scores)), sample_d_proxy_rmse=float(np.sqrt(np.mean(recon_errors))))
    return {
        "train_publications":len(pubs)-len(test),"test_publications":len(test),"train_rows":len(tr),"test_rows":len(te),
        "train_eta_mean":float(m),"train_eta_sd":float(s),
        "models":{"train_only":evaluate(m,s),"shift_minus_1":evaluate(m-1,s),
                  "shift_plus_1":evaluate(m+1,s),"narrow_half_sd":evaluate(m,s/2),
                  "fixed_r_half":evaluate(logit(2/16),0)},
        "test_publication_keys":sorted(test),
    },tr,te

def literature_check(rng,bank,train_mean,train_sd,repetitions=20,k=30):
    # Every literature shares known delta scale; use actual covariance patterns
    # but simulate new independent participants and effects. Truth is not
    # inferred from unrelated real experimental contrasts.
    result=[]
    for sample_size in [12,35]:
        for rep in range(repetitions):
            studies=[]; true_mu=.4; true_tau=.12
            for i in range(k):
                cov=bank[int(rng.integers(len(bank)))]["S"]
                s=simulate_study(rng,"within_2x2",sample_size,cov,true_mu,true_tau)
                studies.append(s)
            d=pd.DataFrame(studies)
            mask=rng.random(k)<.5
            observed=d.copy(); observed.loc[mask,"khat"]=np.nan
            pr={"m_mean":train_mean,"m_sd":train_sd,"s_scale":train_sd/2}
            gen=fit_re_mle(observed,prior_overrides={"within_2x2":pr})
            shifted_minus=fit_re_mle(observed,prior_overrides={"within_2x2":{**pr,"m_mean":train_mean-1}})
            shifted_plus=fit_re_mle(observed,prior_overrides={"within_2x2":{**pr,"m_mean":train_mean+1}})
            n_eff=d.n_eff.to_numpy(); tvals=d.t.to_numpy(); df=d.df.to_numpy()
            J=1-3/(4*df-1)
            g=J*tvals/np.sqrt(n_eff)
            v=J**2*(1/n_eff+(tvals/np.sqrt(n_eff))**2/(2*(df+1)))
            naive=reml_normal_meta(g,v)
            common=reml_normal_meta(g*np.sqrt(2),2*v)
            actual=d.khat.to_numpy()
            used=np.where(mask,np.median(actual[~mask]) if (~mask).any() else np.sqrt(2),actual)
            plugin=reml_normal_meta(g*used,v*used**2)
            # Known true kappa is an unattainable benchmark, not a competing estimator.
            oracle=reml_normal_meta(g*d.kappa_true,v*d.kappa_true**2)
            result.append(dict(n=sample_size,mu=true_mu,converged=gen["converged"],
                genma=gen["mu_hat"],genma_shift_minus=shifted_minus["mu_hat"],genma_shift_plus=shifted_plus["mu_hat"],naive_t=naive["mu"],r_half=common["mu"],
                observed_kappa_plugin=plugin["mu"],oracle_kappa=oracle["mu"]))
    q=pd.DataFrame(result)
    out={}
    for n,sub in q.groupby("n"):
        out[str(n)]={"n_literatures":len(sub),"genma_optimizer_success":int(sub.converged.sum()),"estimators":{}}
        for c in ["genma","genma_shift_minus","genma_shift_plus","naive_t","r_half","observed_kappa_plugin","oracle_kappa"]:
            error=sub[c]-sub.mu
            out[str(n)]["estimators"][c]={"bias":float(error.mean()),"rmse":float(np.sqrt((error**2).mean()))}
    return out

def selection_check(rng):
    # Compare correctly selected likelihood with an unadjusted likelihood.
    # Source reports are sampled independently after publication.
    results={}
    for design, cov in [("paired",np.array([[1.,.7],[.7,1.]])),("within_2x2",.6*np.ones((4,4))+.4*np.eye(4))]:
        c=C_PAIRED if design=="paired" else C_INT; M=len(c)**2
        k=np.sqrt(c@cov@c)/np.sqrt(np.mean(np.diag(cov)))
        eta=logit(k**2/M); n=24; df=n-1; mu=.35;tau=.12
        raw=[simulate_study(rng,design,n,cov,mu,tau,retain=.2) for _ in range(160)]
        work=[]
        for i,r in enumerate(raw):
            obs={"design":design,"n_eff":r["n_eff"],"df":r["df"]}
            if i%3==0: obs["t"]=r["t"]
            elif i%3==1: obs.update(report="p < .05" if r["p"]<.05 else "ns",sidedness="two-sided",alpha=.05)
            else: obs["d_obs"]=r["d_obs"]
            work.append(obs)
        blocks=prepare_studies(pd.DataFrame(work))
        theta=np.linspace(-.1,.85,96); e={design:(eta,0.)}; w=np.array([1.,.2])
        ls=np.array([joint_loglik_np(blocks,x,tau,e,"selection",w,"two_05",Q_h=1) for x in theta])
        ln=np.array([joint_loglik_np(blocks,x,tau,e,Q_h=1) for x in theta])
        results[design]={"mu_true":mu,"adjusted_grid_mu":float(theta[ls.argmax()]),"unadjusted_grid_mu":float(theta[ln.argmax()])}
    return results

def all_test_prior_check(rng,bank,train_mean,train_sd,repetitions=20,k=30):
    results=[]
    p0={"m_mean":train_mean,"m_sd":train_sd,"s_scale":train_sd/2}
    for _ in range(repetitions):
        data=pd.DataFrame([simulate_study(rng,"within_2x2",35,bank[int(rng.integers(len(bank)))]["S"],.4,.12)
                           for _ in range(k)])
        data["khat"]=np.nan
        out={}
        for shift in [-1,0,1]:
            fit=fit_re_mle(data,prior_overrides={"within_2x2":{**p0,"m_mean":train_mean+shift}})
            out[str(shift)]=float(fit["mu_hat"])
        results.append(out)
    d=pd.DataFrame(results)
    return {c:{"mean_mu":float(d[c].mean()),"rmse":float(np.sqrt(((d[c]-.4)**2).mean()))} for c in d}

def informative_reporting_check(rng):
    design="paired"; cov=np.array([[1.,.7],[.7,1.]])
    k=np.sqrt(C_PAIRED@cov@C_PAIRED)
    eta=logit(k**2/4);n=24;mu=.35;tau=.12
    reports=[]
    for _ in range(240):
        r=simulate_study(rng,design,n,cov,mu,tau,retain=.2)
        exact=rng.random() < (.8 if r["p"]<.05 else .25)
        info=dict(design=design,n_eff=r["n_eff"],df=r["df"],report_alpha=.05,report_sidedness="two-sided")
        if exact: info.update(t=r["t"],report_prob_sig=.8,report_prob_ns=.25)
        else: info.update(d_obs=r["d_obs"],report_prob_sig=.2,report_prob_ns=.75)
        reports.append(info)
    dat=pd.DataFrame(reports)
    b=prepare_studies(dat)
    b_ign=prepare_studies(dat.drop(columns=["report_prob_sig","report_prob_ns","report_alpha","report_sidedness"]))
    e={design:(eta,0.)};w=np.array([1.,.2]);theta=np.linspace(.05,.75,71)
    ll=lambda blocks:np.array([joint_loglik_np(blocks,x,tau,e,"selection",w,"two_05",Q_h=1) for x in theta])
    return {"truth":mu,"known_report_mechanism_mu":float(theta[ll(b).argmax()]),
            "ignorable_reporting_mu":float(theta[ll(b_ign).argmax()]),"n":len(reports)}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive",type=Path);p.add_argument("--output",type=Path)
    p.add_argument("--replications",type=int,default=30)
    args=p.parse_args(); rows=load(args.archive); rng=np.random.default_rng(SEED)
    hold,tr,te=holdout_check(rows,rng)
    paired=np.array([[1.,.7],[.7,1.]])
    cs=.65*np.ones((4,4))+.35*np.eye(4)
    # Deliberately select a high unequal-SD geometry for model stress test.
    stressed=max(te,key=lambda x:np.linalg.cond(x["S"]))["S"]
    geometry={name:[geometry_check(rng,S,c,n) for n in (8,20,100)] for name,S,c in [
        ("paired_equal_variance",paired,C_PAIRED),("within_compound_symmetry",cs,C_INT),
        ("within_heldout_high_condition_number",stressed,C_INT)]}
    report={"seed":SEED,"archive_sha256":SHA256,"usable_rows":len(rows),"holdout":hold,
            "participant_geometry":geometry,"literatures":literature_check(rng,te,hold["train_eta_mean"],hold["train_eta_sd"],args.replications),
            "selection":selection_check(rng),
            "all_test_only_prior":all_test_prior_check(rng,te,hold["train_eta_mean"],hold["train_eta_sd"]),
            "informative_reporting":informative_reporting_check(rng)}
    txt=json.dumps(report,indent=2,allow_nan=False)
    if args.output: args.output.write_text(txt+"\n")
    print(txt)

if __name__=="__main__":main()
