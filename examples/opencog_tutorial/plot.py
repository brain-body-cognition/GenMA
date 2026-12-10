"""Draw the fitted OpenCogData examples from saved outputs (no refitting)."""
from pathlib import Path
import sys
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import t

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"validation"))
from pub_style import apply_style, PALETTE, mm
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from posterior_plot import plot_effect_density

def render(folder):
    apply_style(9.5)
    folder=Path(folder)
    data=pd.read_csv(folder/"studies.csv")
    post=pd.read_csv(folder/"posterior.csv.gz")
    pred=pd.read_csv(folder/"prediction.csv.gz")
    r=json.loads((folder/"results.json").read_text())
    red=PALETTE["vermilion"]; slate=PALETTE["slate"]; grey=PALETTE["grey"]
    b=r["bayes"]
    from forest_plot import render_forest
    labels=["Decker (2016)","Potter (2017)","da Silva (magic carpet)","da Silva (spaceship)","Seow (2021)"]
    render_forest("opencog",data,post,r,folder/"effects.png",labels,"Interaction (outcome SDs)")
    fig,axs=plt.subplots(1,2,figsize=(mm(183),mm(94)))
    fig.subplots_adjust(left=.12,right=.98,bottom=.22,top=.85,wspace=.34)
    ax=axs[0]
    plot_effect_density(ax,post.mu,post.tau,post.draw_weight,pred.delta,mean_color=red,future_color=slate)
    ax.set_title("a   Posterior and prediction",loc="left",fontweight="bold")
    ax.set_xlabel("Interaction (outcome SDs)")
    ax=axs[1]
    critical=t.ppf(.975,99)
    lo=min(-critical-.3,np.quantile(pred.t,.002)); hi=max(critical+.3,np.quantile(pred.t,.998))
    bins=np.linspace(lo,hi,54)
    counts=np.histogram(np.clip(pred.t,bins[0],bins[-1]),bins=bins)[0]/len(pred)
    ax.stairs(counts,bins,color=slate,fill=True,alpha=.25); ax.stairs(counts,bins,color=slate,lw=1.2)
    ax.axvline(-critical,color=red,ls="--",lw=1); ax.axvline(critical,color=red,ls="--",lw=1)
    ax.set_xlabel("Signed t statistic"); ax.set_ylabel("Probability per bin")
    ax.set_title("b   Predicted replication",loc="left",fontweight="bold")
    ax.set_ylim(0,ax.get_ylim()[1]*1.22)
    ax.text(.97,.94,"Assurance {:.0%}".format(r["prediction"]["assurance"]),ha="right",va="top",color=red,transform=ax.transAxes,fontsize=8)
    fig.text(.05,.07,"a: Continuous densities are weighted by their posterior masses; exact-zero probabilities shown separately.",fontsize=7.7)
    fig.text(.05,.025,"b: Predicted signed t for a new 100-participant within-person 2 × 2; dashed lines mark p = .05 (two-sided).",fontsize=7.7)
    fig.savefig(folder/"prediction.png",dpi=300,bbox_inches="tight",pad_inches=.12); plt.close(fig)

if __name__=="__main__":
    render(Path(__file__).resolve().parent)
