"""Render the saved numerical validation, without repeating simulations."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
from pub_style import apply_style, PALETTE, mm

ROOT = Path(__file__).resolve().parent
COLOR = {
    "genma": PALETTE["vermilion"],
    "naive_t": PALETTE["slate"],
    "r_half": PALETTE["ochre"],
    "observed_kappa_plugin": PALETTE["purple"],
    "oracle_kappa": PALETTE["grey"],
}
METHODS = {
    "genma": "GenMA",
    "naive_t": "Test-scale REML",
    "r_half": "Fixed r = .5 REML",
    "observed_kappa_plugin": "Observed/imputed κ REML",
    "oracle_kappa": "True κ benchmark",
}
apply_style(9.5)

def title(ax, letter, name):
    ax.set_title(f"{letter}   {name}", loc="left", fontweight="bold", pad=12)

def finish(fig, folder, stem):
    for ext in ("png", "pdf"):
        fig.savefig(folder / f"{stem}.{ext}", dpi=300, bbox_inches="tight", pad_inches=.12)
    plt.close(fig)

def error_plots(results, folder):
    fig, axes = plt.subplots(1, 2, figsize=(mm(183), mm(105)))
    fig.subplots_adjust(left=.28, right=.98, bottom=.18, top=.79, wspace=.18)
    positions = np.arange(len(METHODS))[::-1]
    for ax, metric, letter, label in zip(axes, ("rmse", "bias"), "ab", ("Estimation error", "Estimation bias")):
        for key, row in zip(METHODS, positions):
            estimates = [results["literatures"][n]["estimators"][key][metric] for n in ("12", "35")]
            color = COLOR[key]
            ax.plot(estimates, [row-.12,row+.12], color=color, lw=.9, alpha=.7, zorder=1)
            ax.scatter(estimates, [row-.12,row+.12], marker="o", s=32, facecolors=[color,"white"], edgecolors=color, zorder=2)
        ax.set_yticks(positions, METHODS.values() if ax is axes[0] else [])
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
        ax.axvline(0, color="#a0a0a0", lw=.8, zorder=0)
        ax.set_ylim(-.6, 4.6)
        ax.set_xlabel("RMSE of estimated mean effect" if metric=="rmse" else "Mean estimated effect minus true effect")
        ax.set_xlim((0,.29) if metric=="rmse" else (-.065,.29))
        title(ax,letter,label)
    handles = [plt.Line2D([],[],marker="o",color=PALETTE["slate"],ls="none",markerfacecolor=c,label=label,markersize=5) 
        for c,label in [(PALETTE["slate"], "n = 12"), ("white","n = 35")]]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.72, .99), ncol=2)
    fig.text(.11,.01,"30 simulated literatures per sample size, 30 studies each; half of κ values unreported.", fontsize=8.5)
    finish(fig,folder,"estimator-performance")

def coverage(results, folder):
    names = {
        "paired_equal_variance": "Paired, equal variance",
        "within_compound_symmetry": "Within 2×2, compound symmetry",
        "within_heldout_high_condition_number": "Within 2×2, stressed covariance",
    }
    fig, axes = plt.subplots(1, 3, figsize=(mm(183), mm(84)), sharey=True)
    fig.subplots_adjust(left=.10, right=.98, bottom=.22, top=.80, wspace=.23)
    n = np.arange(3)
    for ax,(key,label),letter in zip(axes,names.items(),"abc"):
        rows = results["participant_geometry"][key]
        for metric,color,marker,ls in [("t_coverage",PALETTE["blue"],"o","-"),
                                      ("eta_coverage",PALETTE["vermilion"],"s","--")]:
            p=np.array([r[metric] for r in rows])
            err=1.96*np.sqrt(p*(1-p)/12000)
            ax.errorbar(n,p,yerr=err,color=color,marker=marker,ls=ls,ms=4,capsize=2,lw=1.1)
        ax.axhline(.95,color=PALETTE["grey"],ls=":",lw=1)
        ax.set_xticks(n, [r["n"] for r in rows])
        ax.set_xlabel("Participants")
        ax.set_ylim(.91,.966)
        ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
        title(ax,letter,label.replace(", ",",\n"))
    axes[0].set_ylabel("Empirical interval coverage")
    fig.legend([plt.Line2D([],[],marker="o",color=PALETTE["blue"]),
                plt.Line2D([],[],marker="s",ls="--",color=PALETTE["vermilion"])],
                ["Signed t distribution","η (covariance ratio) approximation"],loc="upper center",ncol=2)
    fig.text(.10,.01,"95% nominal coverage; 12,000 participant datasets per cell. Bars show Monte Carlo 95% intervals.",fontsize=8.1)
    finish(fig,folder,"sampling-coverage")

def sensitivity(results, folder):
    fig, axes=plt.subplots(1,2,figsize=(mm(183),mm(98)))
    fig.subplots_adjust(left=.10,right=.97,top=.85,bottom=.21,wspace=.30)
    ax=axes[0]
    half = results["literatures"]["35"]["estimators"]
    half_mu = [.4 + half[k]["bias"] for k in ("genma_shift_minus","genma","genma_shift_plus")]
    all_mu = [results["all_test_only_prior"][str(s)]["mean_mu"] for s in (-1,0,1)]
    ax.axhline(.4,color=PALETTE["grey"],ls=":",lw=1)
    ax.plot([-1,0,1],all_mu,marker="o",color=COLOR["genma"],label="No κ reported (20 literatures)")
    ax.plot([-1,0,1],half_mu,marker="s",color=COLOR["genma"],mfc="white",ls="--",label="Half κ reported (30 literatures)")
    ax.legend(loc="upper left",fontsize=7.6)
    ax.set_ylim(.22,.70)
    ax.set_xticks([-1,0,1])
    ax.set_xlabel("Prior centre shift (logit units)")
    ax.set_ylabel("Mean fitted effect")
    title(ax,"a","Sensitivity to the covariance prior")
    ax=axes[1]
    for y,key in [(1,"paired"),(0,"within_2x2")]:
        x=results["selection"][key]
        values=[x["adjusted_grid_mu"],x["unadjusted_grid_mu"]]
        ax.plot(values,[y,y],color=PALETTE["grey"],lw=1)
        ax.scatter(values,[y,y],s=48,c=[COLOR["genma"],PALETTE["slate"]],zorder=2)
    ax.axvline(.35,color=PALETTE["grey"],ls=":",lw=1)
    ax.set_xlim(.25,.62); ax.set_ylim(-.5,1.5)
    ax.set_yticks([0,1],["Within 2×2","Paired"])
    ax.set_xlabel("Estimated mean effect")
    title(ax,"b","Publication selection")
    ax.legend([plt.Line2D([],[],marker="o",color=c,ls="none",markersize=5) for c in (COLOR["genma"],PALETTE["slate"])],
              ["Selection model","Unadjusted"],loc="lower right",fontsize=7.6)
    fig.text(.10,.057,"a: 30 studies per literature, n = 35. True mean effect = .40.",fontsize=8.2)
    fig.text(.10,.01,"b: 160 published studies per design, known selection weights and covariance ratio. True mean effect = .35.",fontsize=8.2)
    finish(fig,folder,"prior-and-selection")

def holdout_plot(results, folder):
    models = results["holdout"]["models"]
    labels = {
        "train_only": "Learned distribution",
        "shift_minus_1": "Prior centre −1",
        "shift_plus_1": "Prior centre +1",
        "narrow_half_sd": "Half prior SD",
        "fixed_r_half": "Fixed r = .5",
    }
    fig, axes = plt.subplots(1,2,figsize=(mm(183),mm(92)))
    fig.subplots_adjust(left=.28,right=.98,bottom=.23,top=.85,wspace=.22)
    rows=np.arange(len(labels))[::-1]
    for ax,metric,letter,heading,xlabel in zip(
        axes, ("mean_eta_log_score","sample_d_proxy_rmse"), "ab",
        ("Predictive log density","Point conversion error"),
        ("Mean log density of observed η","RMSE of sample d proxy")
    ):
        for y,key in zip(rows,labels):
            color = COLOR["genma"] if key == "train_only" else COLOR["r_half"] if key=="fixed_r_half" else PALETTE["grey"]
            ax.scatter(models[key][metric], y, color=color,s=45,zorder=2)
        ax.set_yticks(rows, labels.values() if ax is axes[0] else [])
        ax.set_ylim(-.6,4.6)
        ax.tick_params(axis="y",length=0)
        ax.spines["left"].set_visible(False)
        ax.set_xlabel(xlabel)
        title(ax,letter,heading)
    axes[0].set_xlim(-32,0); axes[1].set_xlim(0,.45)
    fig.text(.10,.065,"125 held-out covariance matrices from 24 publications; prior fitted on 219 matrices.",fontsize=8.2)
    fig.text(.10,.015,"Higher predictive log density and lower point conversion RMSE are better; the targets differ.",fontsize=8.2)
    finish(fig,folder,"covariance-holdout")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results",type=Path,default=ROOT/"results.json")
    p.add_argument("--output",type=Path,default=ROOT/"figures")
    args=p.parse_args(); args.output.mkdir(parents=True,exist_ok=True)
    results=json.loads(args.results.read_text())
    for draw in (error_plots,coverage,sensitivity,holdout_plot):
        draw(results,args.output)

if __name__=="__main__":
    main()
