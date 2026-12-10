"""Common NumPy/PyTensor likelihood assembly for exact and incomplete reports."""
import numpy as np
from .quadrature import (
    _backend, adaptive_log_t_density, known_scale_log_t_density,
    observed_eta_nodes, observed_scale, log_normal_interval, laplace_log_t_density, latent_eta_nodes,
)
from .incomplete import incomplete_loglik, publication_log_normalizer
from .reporting import publication_bins, exact_reporting_logprob


def _parameters(kappa, neff, mu, tau, kind, coefficient, direction, xp):
    scale=xp.maximum(kappa,1e-150)
    root=xp.sqrt(neff)
    nc=root*mu/scale
    sd=xp.sqrt(1.+neff*tau*tau/(scale*scale))
    if kind=="pet":
        nc=nc+direction*coefficient
    elif kind=="peese":
        nc=nc+direction*coefficient*scale/root
    return nc,sd


def _exact_selection_adjustment(block, nc, sd, log_eta_prior, spec, omega, direction, backend, eta_context=None):
    """Publication likelihood normalises over unconditional possible tests.

    The denominator deliberately does not condition on observed t or kappa.
    Work with signed intervals rather than subtract rounded cumulative tails.
    """
    xp,tensor,lse,_=_backend(backend)
    total=tensor(0.)
    for i,df in enumerate(block["df"]):
        context=None
        if eta_context is not None:
            m_eta,s_eta,Q_h,params_for_row=eta_context
            context=(m_eta,s_eta,Q_h,lambda eta: params_for_row(eta,i))
        den=publication_log_normalizer(block,i,nc[i],sd[i],log_eta_prior,
                                       spec,omega,direction,backend,eta_context=context)
        bins=publication_bins(float(df),spec,direction)
        # The threshold itself has mass zero; use the same bin ordering as
        # reporting and the descriptive/censored likelihood.
        j=next(j for a,b,j in bins if a<=block["t"][i]<=b)
        total=total+xp.log(omega[j])-den
    return total


def joint_loglik_backend(blocks,mu,tau,eta_vars,spec,bias_param,direction,
                         Q_h,gh_nodes,backend="numpy"):
    xp,tensor,lse,sigmoid=_backend(backend)
    mu,tau=tensor(mu),tensor(tau)
    kind=spec["kind"]
    selection=kind in ("one","two")
    z,lw,_=gh_nodes(Q_h)
    total=tensor(0.)
    for cls,cb in blocks.items():
        fixed=cls=="fixed"
        if fixed:
            groups={"t_only":cb,**cb["other_modes"]}
            prior_k=tensor(np.array([1.]))
            prior_lw=tensor(np.array([0.]))
            ep=None
        else:
            groups=cb["modes"]
            m_eta,s_eta=eta_vars[cls]
            if backend=="numpy" and float(s_eta)<=1e-12:
                z_use,lw_use=np.array([0.]),np.array([0.])
            else:
                z_use,lw_use=z,lw
            eta_prior=m_eta+s_eta*tensor(z_use)
            prior_k=xp.sqrt(cb["M_c"]*sigmoid(eta_prior))
            prior_lw=tensor(lw_use)
            ep=(m_eta,s_eta,z_use,lw_use)
        for mode,b in groups.items():
            if not b["n_studies"]:
                continue
            if mode not in ("tk","t_only"):
                total=total+incomplete_loglik(b,cls,mu,tau,ep,spec,bias_param,direction,
                                              backend=backend,mode=mode)
                continue
            n=tensor(b["n_eff"])[:,None]
            df=tensor(b["df"])[:,None]
            t=tensor(b["t"])[:,None]
            nc,sd=_parameters(prior_k[None,:],n,mu,tau,kind,bias_param,direction,xp)
            Q=b["s_mat"].shape[1]
            if mode=="tk":
                # Condition on the measured ratio analytically, leaving one
                # population-eta integral centred on its measurement density.
                def log_obs(eta):
                    k=xp.sqrt(cb["M_c"]*sigmoid(eta))
                    nco,sdo=_parameters(k,n,mu,tau,kind,bias_param,direction,xp)
                    dfc,s0=observed_scale(eta,b,backend)
                    return laplace_log_t_density(t*s0,dfc[:,None],nco,sdo,backend)+xp.log(s0)
                eta,log_kw=observed_eta_nodes(b,m_eta,s_eta,Q_h,backend,observation_loglik=log_obs)
                k=xp.sqrt(cb["M_c"]*sigmoid(eta))
                nco,sdo=_parameters(k,n,mu,tau,kind,bias_param,direction,xp)
                dfc,s0=observed_scale(eta,b,backend)
                density=adaptive_log_t_density(t*s0,dfc[:,None],nco,sdo,Q=Q,backend=backend)+xp.log(s0)
                log_lik=lse(log_kw+density,axis=1)
            else:
                if fixed:
                    density=(known_scale_log_t_density(t,df,nc,sd,Q=Q) if backend=="numpy"
                             else adaptive_log_t_density(t,df,nc,sd,Q=Q,backend=backend))
                    log_lik=lse(prior_lw[None,:]+density,axis=1)
                else:
                    def log_obs(eta):
                        k=xp.sqrt(cb["M_c"]*sigmoid(eta))
                        nco,sdo=_parameters(k,n,mu,tau,kind,bias_param,direction,xp)
                        return laplace_log_t_density(t,df,nco,sdo,backend)
                    eta,log_kw=latent_eta_nodes(m_eta,s_eta,b["n_studies"],Q_h,log_obs,backend)
                    k=xp.sqrt(cb["M_c"]*sigmoid(eta))
                    nco,sdo=_parameters(k,n,mu,tau,kind,bias_param,direction,xp)
                    density=adaptive_log_t_density(t,df,nco,sdo,Q=Q,backend=backend)
                    log_lik=lse(log_kw+density,axis=1)
            total=total+xp.sum(log_lik)+exact_reporting_logprob(b)
            if selection:
                context=None
                if not fixed:
                    def params_for_row(eta,i):
                        k=xp.sqrt(cb["M_c"]*sigmoid(eta))
                        return _parameters(k,n[i,0],mu,tau,kind,bias_param,direction,xp)
                    context=(m_eta,s_eta,Q_h,params_for_row)
                total=total+_exact_selection_adjustment(b,nc,sd,prior_lw,spec,bias_param,direction,backend,context)
    return total
