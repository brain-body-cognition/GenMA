"""Draw the matched empirical PET case and GenMA posterior from saved results."""
from pathlib import Path
import sys
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import t

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"examples"))
sys.path.insert(0,str(ROOT/"validation"))
from pub_style import apply_style, PALETTE, mm
from posterior_plot import plot_effect_density


def render(folder):
    apply_style(9)
    folder=Path(folder)
    data=pd.read_csv(folder/"studies.csv")
    freq=pd.read_csv(folder/"pet-paper-frequentist.csv")
    robma=pd.read_csv(folder/"pet-paper-robma.csv")
    post=pd.read_csv(folder/"posterior.csv.gz")
    pred=pd.read_csv(folder/"prediction.csv.gz")
    result=json.loads((folder/"results.json").read_text())
    b=result["bayesian"]
    red=PALETTE["vermilion"]; slate=PALETTE["slate"]; teal=PALETTE["teal"]; grey=PALETTE["grey"]
    # Forest on one scale, with all 42 source effects and pooled estimates.
    fig,ax=plt.subplots(figsize=(mm(170),mm(260)))
    fig.subplots_adjust(left=.32,right=.98,top=.95,bottom=.10)
    estimates=[]
    def add(label,point,lo,hi,color,marker="o",filled=True):
        estimates.append((label,point,lo,hi,color,marker,filled))
    re=freq[freq.estimator.eq("Random effects (REML)")].iloc[0]
    add("Conventional REML",re.estimate,re.lower,re.upper,slate)
    for precision,label,col in [
        ("conventional","PET–PEESE, conventional",slate),
        ("design","PET–PEESE, modified SE",teal),
        ("transformed","PET–PEESE, VST",teal),
    ]:
        r=freq[freq.estimator.eq("PET-PEESE") & freq.precision.eq(precision)].iloc[0]
        add(label,r.estimate,r.lower,r.upper,col)
    for precision,label,col in [
        ("conventional","RoBMA, conventional",slate),
        ("design","RoBMA, modified SE",teal),
    ]:
        r=robma[robma.precision.eq(precision)].iloc[0]
        add(label,r.mu_mean,r.mu_lower,r.mu_upper,col,"D")
    add("GenMA fast",result["fast"]["mu_hat"],None,None,red,"s",False)
    add("GenMA Bayes, unadjusted",b["re_mu_mean"],b["re_mu_lower"],b["re_mu_upper"],red,"D",False)
    add("GenMA Bayes",b["mu_mean"],b["mu_lower"],b["mu_upper"],red,"D")
    ys=np.arange(len(data))[::-1]+len(estimates)+1
    ax.errorbar(data.dy,ys,xerr=1.959964*data.sei,fmt="o",ms=3.0,color=slate,capsize=1.5,lw=.7)
    ax.axhline(len(estimates)+.15,color=grey,alpha=.4,lw=.7)
    summary_y=np.arange(len(estimates))[::-1]
    for yy,(label,point,lo,hi,color,marker,filled) in zip(summary_y,estimates):
        if lo is not None:
            ax.plot([lo,hi],[yy,yy],color=color,lw=1.1)
        ax.scatter(point,yy,s=26,marker=marker,facecolor=color if filled else "white",edgecolor=color,zorder=3)
    ax.set_yticks([*ys,*summary_y],data.study.tolist()+[x[0] for x in estimates],fontsize=7.4)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y",length=0)
    ax.axvline(0,color=grey,ls=":",lw=.8)
    ax.set_ylim(-.7,max(ys)+.7)
    ax.set_xlabel("Search advantage (difference-score SDs)")
    ax.set_title("Probabilistic cueing during biased training",loc="left",fontweight="bold",pad=9)
    fig.text(.07,.042,"Circles: frequentist 95% confidence intervals. Diamonds: 95% credible intervals.",fontsize=7.8)
    fig.text(.07,.025,"Square: GenMA maximum-likelihood point estimate. VST: variance-stabilised transformation.",fontsize=7.8)
    fig.text(.07,.008,"Slate: conventional SE. Teal: modified SE or VST. Red: GenMA.",fontsize=7.8)
    fig.savefig(folder/"effects.png",dpi=300,bbox_inches="tight",pad_inches=.1);plt.close(fig)

    fig,axs=plt.subplots(1,2,figsize=(mm(183),mm(94)))
    fig.subplots_adjust(left=.12,right=.98,bottom=.22,top=.85,wspace=.34)
    ax=axs[0]
    plot_effect_density(ax,post.mu,post.tau,post.draw_weight,pred.delta,mean_color=red,future_color=slate)
    ax.set_title("a   Posterior and prediction",loc="left",fontweight="bold")
    ax.set_xlabel("Search advantage (difference-score SDs)")
    ax=axs[1]
    crit=t.ppf(.975,39)
    lo,hi=np.quantile(pred.t,[.001,.999]);lo=min(lo,-crit-.3);hi=max(hi,crit+.3)
    bins=np.linspace(lo,hi,48)
    v=np.histogram(np.clip(pred.t,bins[0],bins[-1]),bins=bins)[0]/len(pred)
    ax.stairs(v,bins,fill=True,color=slate,alpha=.25)
    ax.stairs(v,bins,color=slate,lw=1.2)
    for cut in (-crit,crit): ax.axvline(cut,color=red,ls="--",lw=1)
    ax.set_ylim(0,ax.get_ylim()[1]*1.25)
    ax.set_title("b   Predicted paired test",loc="left",fontweight="bold")
    ax.set_xlabel("Signed t statistic");ax.set_ylabel("Probability per bin")
    ax.text(.97,.94,f"Assurance {result['prediction']['assurance']:.1%}",ha="right",va="top",transform=ax.transAxes,color=red,fontsize=8)
    fig.text(.06,.07,"a: Continuous densities are weighted by posterior probability; exact-zero mass shown separately.",fontsize=7.7)
    fig.text(.06,.025,"b: Future paired experiment, 40 participants; dashed lines mark the two-sided 5% threshold.",fontsize=7.7)
    fig.savefig(folder/"prediction.png",dpi=300,bbox_inches="tight",pad_inches=.1);plt.close(fig)

if __name__=="__main__":
    render(Path(__file__).resolve().parent)
