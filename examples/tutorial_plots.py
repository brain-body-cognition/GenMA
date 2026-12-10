"""Render figures from the saved worked example; no model refit is needed."""
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import t

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"validation"))
from pub_style import apply_style, PALETTE, mm
from posterior_plot import plot_effect_density
apply_style(9.5)

INK=PALETTE["slate"]
MODEL=PALETTE["vermilion"]
TRUTH=PALETTE["grey"]
DESIGN={"two_group":("Independent groups",PALETTE["blue"]),
        "paired":("Paired",PALETTE["teal"]),
        "mixed_2x2":("Mixed 2×2",PALETTE["purple"])}

def save(fig, folder, name):
    fig.savefig(folder/(name+".png"),dpi=300,bbox_inches="tight",pad_inches=.1)
    plt.close(fig)

def render(folder):
    folder=Path(folder)
    data=pd.read_csv(folder/"studies.csv")
    post=pd.read_csv(folder/"posterior.csv.gz")
    pred=pd.read_csv(folder/"prediction.csv.gz")
    results=json.loads((folder/"results.json").read_text())
    b=results["bayesian"]
    # Study effect is shown only when t and the scale conversion are available.
    # The studies with incomplete reporting still contribute to the pooled fit.
    fig,ax=plt.subplots(figsize=(mm(140),mm(134)))
    fig.subplots_adjust(left=.22,right=.95,bottom=.12,top=.90)
    ys=np.arange(len(data))[::-1]+2
    for y,row in zip(ys,data.itertuples(index=False)):
        label,color=DESIGN[row.design]
        k=1. if row.design=="two_group" else row.khat
        if np.isfinite(k):
            d=row.t*k/np.sqrt(row.n_eff)
            ax.scatter(d,y,color=color,s=31)
        else:
            ax.text(.075,y,"Test only",transform=ax.get_yaxis_transform(),va="center",fontsize=8,color=TRUTH)
    ax.axvline(0,color="#b0b0b0",lw=.8)
    ax.axvline(results["true_mu"],color=TRUTH,ls=":",lw=1.2)
    ax.axhline(1.1,color="#c8c8c8",lw=.6)
    ax.plot([b["mu_lower"],b["mu_upper"]],[0,0],color=MODEL,lw=1.8)
    ax.scatter(b["mu_mean"],0,color=MODEL,s=54,marker="D",zorder=3)
    ax.set_yticks(list(ys)+[0],data.study.tolist()+["GenMA pooled"])
    ax.tick_params(axis="y",length=0)
    ax.spines["left"].set_visible(False)
    ax.set_ylim(-1,18.7)
    ax.set_xlabel("Effect in reference outcome standard deviations")
    ax.set_title("Reported study effects and pooled estimate",loc="left",fontweight="bold",pad=10)
    handles=[plt.Line2D([],[],marker="o",ls="none",color=c,markersize=5,label=l) for l,c in DESIGN.values()]
    handles.append(plt.Line2D([],[],ls=":",color=TRUTH,label="Generating mean"))
    ax.legend(handles=handles,ncol=2,loc="upper center",bbox_to_anchor=(.52,1.00),fontsize=8)
    # Move legend outside the observations (above the plot), separate from title.
    ax.get_legend().set_bbox_to_anchor((.52,1.13))
    ax.set_title("Reported study effects and pooled estimate",loc="left",fontweight="bold",pad=48)
    fig.text(.15,.022,"Diamond and line: pooled posterior mean and 95% credible interval.",fontsize=8)
    save(fig,folder,"study-effects")

    fig, axes=plt.subplots(1,2,figsize=(mm(183),mm(95)))
    fig.subplots_adjust(left=.11,right=.98,bottom=.21,top=.85,wspace=.34)
    compare=axes[0]
    plot_effect_density(compare,post.mu,post.tau,post.draw_weight,pred.delta,mean_color=MODEL,
                        future_color=INK,reference=results["true_mu"],reference_color=TRUTH)
    compare.set_title("a   Posterior effect distributions",loc="left",fontweight="bold",pad=10)
    compare.set_xlabel("Effect in reference outcome SDs")
    ax=axes[1]
    critical=t.ppf(.975,59)
    lim=np.quantile(pred.t,[.0005,.9995])
    lo=min(lim[0],-critical-.5)
    hi=max(lim[1],critical+.5)
    bins=np.linspace(lo,hi,42)
    counts=np.histogram(np.clip(pred.t,bins[0],bins[-1]),bins=bins)[0]/len(pred)
    ax.stairs(counts,bins,fill=True,color=INK,alpha=.24,lw=1.2)
    ax.stairs(counts,bins,color=INK,lw=1.2)
    ax.axvline(critical,color=MODEL,ls="--",lw=1)
    ax.axvline(-critical,color=MODEL,ls="--",lw=1)
    ax.set_title("b   Predicted replication test",loc="left",fontweight="bold",pad=10)
    ax.set_xlabel("Signed t statistic")
    ax.set_ylabel("Probability per bin")
    ax.text(.965,.95,f"Assurance {results['prediction']['assurance']:.0%}",ha="right",va="top",transform=ax.transAxes,color=MODEL)
    fig.text(.10,.06,"a: Continuous density is weighted by its posterior mass; exact-zero probabilities shown separately.",fontsize=8)
    fig.text(.10,.018,"b: Future paired study, 60 participants, κ = √0.6; dashed lines mark the two-sided 5% significance threshold.",fontsize=8)
    save(fig,folder,"posterior-prediction")

    # Posterior point masses for inclusion and bias families; each family sums to one.
    fig,ax=plt.subplots(figsize=(mm(140),mm(90)))
    fig.subplots_adjust(left=.33,right=.95,bottom=.17,top=.86)
    labels=["Nonzero mean effect","Between-study variation","No bias adjustment","Selection model","PET","PEESE"]
    values=[results["P_effect"],results["P_heterogeneity"],b["P_no_adjustment"],b["P_selection"],b["P_PET"],b["P_PEESE"]]
    yy=[6,5,3,2,1,0]
    ax.barh(yy,values,color=[MODEL]*2+[INK]*4,height=.58)
    for y,v in zip(yy,values):
        ax.text(v+.015,y,f"{v:.1%}",va="center",fontsize=8.5)
    ax.set_yticks(yy,labels)
    ax.set_xlim(0,1.13)
    ax.set_xticks([0,.2,.4,.6,.8,1],[f"{v:.0%}" for v in [0,.2,.4,.6,.8,1]])
    ax.set_xlabel("Posterior probability")
    ax.set_ylim(-.7,6.7)
    ax.set_title("Model-averaged evidence",loc="left",fontweight="bold",pad=10)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y",length=0)
    fig.text(.10,.025,"Effect and heterogeneity probabilities are marginal; the four bias families sum to 100%.",fontsize=8)
    save(fig,folder,"model-probabilities")

if __name__=="__main__":
    render(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/"examples"/"tutorial")
