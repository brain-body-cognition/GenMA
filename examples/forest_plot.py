"""Common forest plot for the real-data tutorials, using conventional study variances."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"validation"))
from pub_style import apply_style, PALETTE, mm


def render_forest(name, data, posterior, summary, path, labels, xlabel):
    apply_style(9.5)
    comp=ROOT/"examples"/"frequentist_comparison"
    studies=pd.read_csv(comp/f"{name}-reml-inputs.csv")
    reml=pd.read_csv(comp/f"{name}-reml-results.csv").iloc[0]
    assert studies.study.tolist()==data.study.tolist()
    y=np.arange(len(studies))[::-1]+5
    fig,ax=plt.subplots(figsize=(mm(160),mm(128 if len(studies)>5 else 120)))
    fig.subplots_adjust(left=.35,right=.97,top=.91,bottom=.19)
    slate,red,grey=PALETTE["slate"],PALETTE["vermilion"],PALETTE["grey"]
    ax.errorbar(studies.yi,y,xerr=1.959964*np.sqrt(studies.vi),
                fmt="o",color=slate,markersize=4.4,capsize=2,lw=1)
    ax.axhline(4.2,color=grey,alpha=.4,lw=.7)
    normal=posterior[posterior.has_mu & posterior.has_tau & posterior.bias.eq("none")]
    unadjusted=(float(normal.mu.mean()),*normal.mu.quantile([.025,.975]))
    b=summary.get("bayesian",summary.get("bayes"))
    for yy,point,lo,hi,marker,filled,color in [
        (3,reml.mu,reml.lower_knha,reml.upper_knha,"o",True,slate),
        (2,summary["fast"]["mu_hat"],None,None,"s",False,red),
        (1,*unadjusted,"D",False,red),
        (0,b["mu_mean"],b["mu_lower"],b["mu_upper"],"D",True,red),
    ]:
        if lo is not None:
            ax.plot([lo,hi],[yy,yy],color=color,lw=1.3)
        ax.scatter(point,yy,s=40,marker=marker,facecolor=color if filled else "white",
                   edgecolor=color,zorder=3)
    ax.set_yticks([*y,3,2,1,0],labels+["Conventional REML","GenMA fast","GenMA Bayes, unadjusted","GenMA Bayes"])
    ax.tick_params(axis="y",length=0)
    ax.spines["left"].set_visible(False)
    ax.axvline(0,color=grey,ls=":",lw=.9)
    ax.set_ylim(-.7,max(y)+.7)
    ax.set_xlabel(xlabel)
    ax.set_title("Study effects and pooled estimates",loc="left",fontweight="bold",pad=8)
    fig.text(.06,.055,"Study effects: approximate 95% confidence intervals. REML: Knapp–Hartung 95% confidence interval.",fontsize=8)
    fig.text(.06,.018,"Diamonds: Bayesian posterior mean and 95% credible interval. Square: fast point estimate.",fontsize=8)
    fig.savefig(path,dpi=300,bbox_inches="tight",pad_inches=.10)
    plt.close(fig)
