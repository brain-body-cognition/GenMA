"""MetaLab infant-directed speech preference: fit a documented tutorial subset."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path
import sys
from urllib.request import urlopen

import numpy as np
import pandas as pd
from genma import fit_re_mle, predict_replication

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
SOURCE = "https://raw.githubusercontent.com/langcog/metalab/52626ac65c93436afe6a774615a24735e4c860d1/resources/csv/infant_directed_speech_preference.csv"
SHA256 = "f1ed1215fed93b3a17474ef1b61340ad43ee3df6b3d2d36fd90a2834e8924d59"
SEED = 20261210


def prepare(source_path=None):
    """Explicit signed t and covariance extraction; no imputed correlations."""
    payload = Path(source_path).read_bytes() if source_path else urlopen(SOURCE, timeout=30).read()
    assert hashlib.sha256(payload).hexdigest() == SHA256, "MetaLab source changed"
    source = pd.read_csv(io.BytesIO(payload))
    eligible = source[
        (source.dependent_measure == "looking_time")
        & (source.test_lang == "native")
        & (source.infant_type == "typical")
        & source.participant_design.isin(["within_two", "between"])
        & source["t"].notna()
    ].copy()
    # Jusczyk (1992) contrasts prosodic coincidence effects, not IDS and ADS
    # looking times directly. Wang (2017), row 110, implies an impossible
    # correlation (using its coded means, SDs, n and t).
    eligible = eligible[~eligible.study_ID.isin(["Jusczyk1992", "Wang2017"])]
    chosen = eligible.sort_values("unique_row").drop_duplicates("study_ID")
    assert chosen.unique_row.tolist() == [4, 10, 22, 42, 50, 85, 119], chosen.unique_row.tolist()
    rows = []
    for row in chosen.to_dict("records"):
        is_paired = row["participant_design"] == "within_two"
        n = int(row["n_1"])
        tval = float(row["t"])
        d_raw = row["x_1"] - row["x_2"]
        if np.isfinite(d_raw) and d_raw != 0:
            assert np.sign(tval) == np.sign(d_raw)
        k, obs, info = np.nan, np.nan, "signed t only"
        if not is_paired:
            n2 = int(row["n_2"])
            n_eff = 1 / (1 / n + 1 / n2)
            df = n + n2 - 2
            obs = tval / np.sqrt(n_eff)
            info = "signed t; fixed kappa=1"
        else:
            n_eff, df = n, n - 1
            sd1, sd2 = row["SD_1"], row["SD_2"]
            if np.all(np.isfinite([d_raw, sd1, sd2])):
                ref = np.sqrt((sd1**2 + sd2**2) / 2)
                if np.isfinite(row["corr"]):
                    # Use the source's coded correlation rather than
                    # divide rounded mean differences by near-zero tests.
                    diff_sd = np.sqrt(sd1**2 + sd2**2 - 2*row["corr"]*sd1*sd2)
                    info = "signed t + source correlation and SDs"
                    assert abs(d_raw*np.sqrt(n)/diff_sd - tval) < .025
                else:
                    diff_sd = d_raw*np.sqrt(n)/tval
                    implied_r = (sd1**2 + sd2**2 - diff_sd**2) / (2*sd1*sd2)
                    assert -1 <= implied_r <= 1 and diff_sd > 0
                    info = "signed t + difference and SDs"
                k = diff_sd / ref
                assert 0 < k < 2
                obs = tval*k/np.sqrt(n_eff)
        rows.append({
            "source_row": int(row["unique_row"]),
            "study": row["study_ID"],
            "citation": row["long_cite"],
            "cohort": row["same_infant"],
            "condition": row["expt_condition"],
            "age_months": row["mean_age_months"],
            "design": "paired" if is_paired else "two_group",
            "n_eff": n_eff,
            "df": df,
            "t": tval,
            "khat": k,
            "d_observed": obs,
            "information": info,
        })
    data = pd.DataFrame(rows)
    assert data.study.is_unique
    # Complete reports allow a like-for-like conventional and GenMA comparison.
    data=data.loc[data.d_observed.notna()].reset_index(drop=True)
    assert data.source_row.tolist()==[4,10,22,42,50,85]
    return data


def render(data, posterior, prediction, summary):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.stats import t
    sys.path.insert(0, str(ROOT / "validation"))
    from pub_style import apply_style, PALETTE, mm
    apply_style(9.5)
    model, ink, grey = PALETTE["vermilion"], PALETTE["slate"], PALETTE["grey"]
    sys.path.insert(0,str(ROOT/"examples"))
    from forest_plot import render_forest
    labels = ["Cooper & Aslin (1994)","Droucker et al. (2013)","Hayashi et al. (2001)",
              "Robertson et al. (2013)","Singh et al. (2002)","Newman (unpublished)"]
    render_forest("metalab",data,posterior,summary,OUT/"study-effects.png",labels,
                  "IDS − ADS (outcome SDs)")

    fig, axes = plt.subplots(1,2,figsize=(mm(183),mm(92)))
    fig.subplots_adjust(left=.11,bottom=.22,right=.98,wspace=.32,top=.85)
    sys.path.insert(0,str(ROOT/"examples"))
    from posterior_plot import plot_effect_density
    plot_effect_density(axes[0],posterior.mu,posterior.tau,posterior.draw_weight,prediction.delta,
                        mean_color=model,future_color=ink)
    axes[0].set_title("a   Posterior effects",loc="left",fontweight="bold")
    axes[0].set_xlabel("Effect in outcome SDs")
    ax=axes[1]
    crit=t.ppf(.975,39)
    lo,hi=np.quantile(prediction.t,[.0005,.9995]); lo=min(lo,-crit-.5); hi=max(hi,crit+.5)
    bins=np.linspace(lo,hi,41)
    h=np.histogram(np.clip(prediction.t,bins[0],bins[-1]),bins=bins)[0]/len(prediction)
    ax.stairs(h,bins,fill=True,color=ink,alpha=.20)
    ax.stairs(h,bins,color=ink,lw=1.5)
    for val in (-crit,crit): ax.axvline(val,color=model,ls="--",lw=1)
    ax.set_title("b   Predicted paired test",loc="left",fontweight="bold")
    ax.set_xlabel("Signed t statistic")
    ax.set_ylabel("Probability per bin")
    ax.set_ylim(0, ax.get_ylim()[1]*1.25)
    ax.text(.98,.95,f"Assurance {summary['prediction']['assurance']:.0%}",ha="right",va="top",transform=ax.transAxes,color=model)
    fig.text(.04,.07,"a: Continuous densities are weighted by their posterior masses; exact-zero probabilities shown separately.",fontsize=8)
    fig.text(.04,.025,"b: 40 infants, κ = 1, two-sided α = .05. Extreme tail values enter outer bins.",fontsize=8)
    fig.savefig(OUT/"posterior-prediction.png",dpi=300,bbox_inches="tight")
    plt.close(fig)


def weighted_interval(values, weights):
    order=np.argsort(values)
    x=np.asarray(values)[order]
    cumulative=np.cumsum(np.asarray(weights)[order])
    return np.interp([.025,.975], cumulative/cumulative[-1], x).tolist()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path)
    parser.add_argument("--draws",type=int,default=500)
    parser.add_argument("--chains",type=int,default=2)
    args=parser.parse_args()
    from genma.smc import fit_contrast_robma
    import pymc
    data=prepare(args.source)
    data.to_csv(OUT/"studies.csv",index=False)
    cols=["design","n_eff","df","t","khat"]
    fast=fit_re_mle(data[cols])
    assert fast["converged"]
    print("Fast fit",fast["mu_hat"],fast["tau_hat"],flush=True)
    fit=fit_contrast_robma(data[cols],seed=SEED,draws=args.draws,chains=args.chains)
    post=fit["posterior_draws"]; models=fit["posterior_model_weights"]
    assert len(models)==36 and np.isclose(post.draw_weight.sum(),1)
    pred=predict_replication(fit,"paired",40,39,kappa=1.,predictive_draws=30000,seed=SEED+1)
    result={
        "source_url":SOURCE,"source_sha256":SHA256,"seed":SEED,"pymc":pymc.__version__,
        "draws_per_chain":args.draws,"chains":args.chains,"models":len(models),"particles":len(post),
        "fast":{key:float(fast[key]) for key in ["mu_hat","tau_hat","paired_median_kappa"]},
        "bayesian":{key:float(fit[key]) for key in ["mu_mean","mu_lower","mu_upper","mu_conditional_mean","P_no_adjustment","P_selection","P_PET","P_PEESE","re_mu_mean","re_mu_lower","re_mu_upper"]},
        "probability_effect":float(models.loc[models.has_mu,"model_weight"].sum()),
        "probability_heterogeneity":float(models.loc[models.has_tau,"model_weight"].sum()),
        "tau_mean":float(np.average(post.tau,weights=post.draw_weight)),
        "tau_interval":weighted_interval(post.tau, post.draw_weight),
        "prediction":{key:pred[key] for key in ["assurance","delta_interval","t_interval","p_significant_positive","p_significant_negative"]},
        "max_chain_log_ml_range":float(models.chain_log_ml_range.max())}
    chain_summaries=[]
    for chain in range(args.chains):
        lw=np.log(models.prior_weight.to_numpy())+np.array([v[chain] for v in models.chain_log_ml])
        ww=np.exp(lw-np.logaddexp.reduce(lw))
        pp=post[post.chain_index==chain]
        w=pp.model_id.map(dict(zip(models.model_id,ww))).to_numpy()/args.draws
        sort=np.argsort(pp.mu)
        chain_summaries.append({"mu_mean":float(np.average(pp.mu,weights=w)),
             "mu_interval":np.interp([.025,.975],np.cumsum(w[sort]),pp.mu.to_numpy()[sort]).tolist(),
             "probability_effect":float(ww[models.has_mu].sum()),
             "probability_heterogeneity":float(ww[models.has_tau].sum())})
    result["chain_summaries"]=chain_summaries
    (OUT/"results.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    models.to_csv(OUT/"model-weights.csv",index=False)
    post.to_csv(OUT/"posterior.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    pred["predictive_draws"].to_csv(OUT/"prediction.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    render(data,post,pred["predictive_draws"],result)
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    main()
