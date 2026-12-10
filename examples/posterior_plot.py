"""Visualise a posterior distribution with continuous density and exact atoms."""
import numpy as np
from scipy.stats import gaussian_kde


def plot_effect_density(ax, posterior_mu, posterior_tau, posterior_weight, future_delta,
                        *, mean_color, future_color, reference=None, reference_color="#7A828A"):
    """Weighted continuous densities; show zero's discrete probability separately.

    The continuous curve integrates to the posterior mass away from zero,
    rather than rescaling it to one. The atom is never passed to the KDE.
    """
    vals = [np.asarray(posterior_mu,float), np.asarray(future_delta,float)]
    weights = [np.asarray(posterior_weight,float), np.ones(len(vals[1]))]
    weights = [w/w.sum() for w in weights]
    masses, parts = [], []
    for v,w in zip(vals,weights):
        atom = v==0.
        masses.append(float(w[atom].sum()))
        parts.append((v[~atom],w[~atom]))
    # A new study has an exact-zero effect only when both population mean
    # and heterogeneity are exactly zero. Use posterior model mass rather than
    # Monte Carlo frequency of the atom among prospective draws.
    masses[1]=float(weights[0][(vals[0]==0.) & (np.asarray(posterior_tau)==0.)].sum())
    all_cont=np.concatenate([v for v,w in parts if len(v)])
    lo,hi=np.quantile(all_cont,[.001,.999])
    span=hi-lo
    lo=min(lo-.08*span,0.); hi=max(hi+.08*span,0.)
    if reference is not None:
        lo=min(lo,reference); hi=max(hi,reference)
    grid=np.linspace(lo,hi,450)
    peak=0.
    for (v,w),mass,color,label,filled in [
        (parts[1],masses[1],future_color,"Future effect",True),
        (parts[0],masses[0],mean_color,"Mean effect",False)
    ]:
        if len(v)>1 and np.ptp(v)>0:
            density=gaussian_kde(v,weights=w)(grid)*(1.-mass)
            peak=max(peak,float(density.max()))
            if filled:
                ax.fill_between(grid,density,color=color,alpha=.27,label=label)
                ax.plot(grid,density,color=color,lw=1,alpha=.7)
            else:
                ax.plot(grid,density,color=color,lw=1.5,label=label)
    ax.set_xlim(lo,hi)
    ax.set_ylim(0,peak*1.65 if peak>0 else 1)
    if reference is not None:
        ax.axvline(reference,ymax=.61,color=reference_color,lw=1,ls=":",label="Generating mean",zorder=0)
    ax.set_ylabel("Continuous probability density")
    ax.legend(loc="upper right",fontsize=7.4)
    # The small inset is a separate quantity with its own probability scale.
    inset=ax.inset_axes([.20,.71,.32,.24])
    inset.set_title("Exact zero",fontsize=7.2,loc="left",pad=1)
    for y,p,c in zip([1,0],masses,[mean_color,future_color]):
        inset.barh(y,p,height=.36,color=c)
        inset.text(max(p+.045,.12),y,f"{p:.1%}",va="center",fontsize=7)
    inset.set_xlim(0,1)
    inset.set_ylim(-.45,1.45)
    inset.set_yticks([1,0],["Mean","Future"],fontsize=7)
    inset.set_xticks([])
    inset.tick_params(axis="y",length=0,pad=1.5)
    for spine in inset.spines.values():
        spine.set_visible(False)
    return masses
