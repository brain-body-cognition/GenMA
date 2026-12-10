"""Likelihood for interval-censored and descriptive-only observations.

Observation and publication probabilities are evaluated in the log domain.
For an observed error ratio, the contrast-scale distribution is conditioned
on that ratio. For a descriptive effect, a radial decomposition replaces the
two independent chi-square scales by an independent total and beta proportion.
"""
from __future__ import annotations
from functools import lru_cache
import numpy as np
from scipy.special import logsumexp, expit, gammaln, betaln
from scipy.stats import beta
from .reporting import publication_bins
from .quadrature import log_normal_interval, adaptive_log_t_density, known_scale_log_t_density, laplace_log_t_density, observed_eta_nodes, observed_scale, latent_eta_nodes, legendre


def _backend(backend):
    if backend == "pytensor":
        import pytensor.tensor as pt
        return pt, pt.as_tensor_variable, pt.logsumexp, pt.sigmoid
    return np, np.asarray, logsumexp, expit


def _log_interval_at_scale(lo, hi, scale, ncp, sig, backend):
    xp, _, _, _ = _backend(backend)
    l = (lo * scale - ncp) / sig if np.isfinite(lo) else xp.zeros_like(scale+ncp)-np.inf
    h = (hi * scale - ncp) / sig if np.isfinite(hi) else xp.zeros_like(scale+ncp)+np.inf
    return log_normal_interval(l, h, backend=backend)


def _interval_scale_mode(lo,hi,df,ncp,sig,ratio,backend):
    xp,tensor,_,_=_backend(backend)
    a = lo * ratio if np.isfinite(lo) else xp.zeros_like(ratio+ncp)-np.inf
    b = hi * ratio if np.isfinite(hi) else xp.zeros_like(ratio+ncp)+np.inf
    # For narrow intervals that contain the conditional mean at unit scale,
    # approximate the mass kernel by a density at the midpoint. Otherwise,
    # choose the finite adverse edge, or use the chi-square prior mode.
    narrow = (b-a < sig) if np.isfinite(lo) and np.isfinite(hi) else tensor(np.array(False))
    midpoint = .5*(lo+hi)*ratio if np.isfinite(lo) and np.isfinite(hi) else xp.zeros_like(ncp)
    target = xp.where(ncp < a, a, xp.where(ncp > b, b, xp.where(narrow, midpoint, 0.)))
    # Adapting to the prior means target=0, which gives log-scale mode S=1.
    A = df + (target/sig)**2
    B = (target/sig)*(ncp/sig)
    root = xp.sqrt(B**2+4*A*df)
    # Rational form avoids catastrophic cancellation for large negative B;
    # protect the unselected branch from a zero denominator.
    positive = (xp.maximum(B,0.)+root)/(2*A)
    negative = 2*df/(root-xp.minimum(B,0.))
    mode = xp.where(B>=0,positive,negative)
    ymode = xp.log(mode)
    curvature = df + A*mode**2
    left = xp.maximum(14/xp.sqrt(curvature), 38/curvature)
    right = xp.maximum(14/xp.sqrt(curvature), 12/curvature)
    # When a large same-sign numerator is just below an interval's lower
    # magnitude boundary, the event accepts a broad region of smaller scales.
    # Its log mass need not concentrate as sharply as the endpoint density.
    broad_small_scales = (target*ncp>0) & (xp.abs(ncp)<xp.abs(target)) & (~narrow)
    left = xp.where(broad_small_scales,
                    xp.maximum(left,xp.maximum(14/np.sqrt(2*df),38/df)),left)
    return ymode,curvature,left,right


def _approx_log_interval(lo,hi,df,ncp,sig,ratio,backend):
    """Saddlepoint guide for measured-eta adaptation; not the final likelihood."""
    xp,_,_,_=_backend(backend)
    if np.isneginf(lo) and np.isposinf(hi):
        return xp.zeros_like(ncp+sig+ratio)
    y,curv,_,_=_interval_scale_mode(lo,hi,df,ncp,sig,ratio,backend)
    scale=xp.exp(y)
    const=np.log(2)+.5*df*np.log(.5*df)-gammaln(.5*df)
    v=const+df*y-.5*df*scale**2+_log_interval_at_scale(lo,hi,scale*ratio,ncp,sig,backend)
    return xp.minimum(v+.5*np.log(2*np.pi)-.5*xp.log(curv),0.)


def _conditional_log_interval(lo, hi, df, ncp, sig, ratio, Q=41, backend="numpy"):
    """Log P(lo < Z/(ratio*S) < hi), using conditional-scale quadrature.

    The integrand concentrates around the prior mode for broad, probable
    intervals, or around the scale conditional on the nearest finite endpoint
    for adverse/narrow reports. Split integration at this mode to resolve
    both concentrated peaks and long lower-scale tails.
    """
    xp, tensor, lse, _ = _backend(backend)
    if np.isneginf(lo) and np.isposinf(hi):
        return xp.zeros_like(ncp+sig+ratio)
    ymode,curvature,left,right=_interval_scale_mode(lo,hi,df,ncp,sig,ratio,backend)
    q,lw_nodes=legendre(max(41,Q))
    q=tensor(q)[:,None]
    logw=tensor(lw_nodes)[:,None]
    c = np.log(2)+.5*df*np.log(.5*df)-gammaln(.5*df)
    lower, upper = ymode-left, ymode+right
    def part(start,stop):
        half = .5*(stop-start)
        valid = half>0
        safehalf=xp.where(valid,half,1.)
        y = .5*(start+stop)[None,:]+safehalf[None,:]*q
        ss = xp.exp(y)
        lw = c+df*y-.5*df*ss**2+logw+xp.log(safehalf)[None,:]
        lm = _log_interval_at_scale(lo,hi,ratio[None,:]*ss,ncp[None,:],sig[None,:],backend)
        return xp.where(valid,lse(lw+lm,axis=0),-np.inf)
    # The interval acceptance function has transitions where endpoint*S = ncp.
    # Split each such region so the sharp CDF transition is resolved separately
    # from the broad scale mass (important at very low df and large |ncp|).
    points=[lower,ymode,xp.clip(xp.zeros_like(ymode),lower,upper),upper]
    for endpoint in (lo,hi):
        if np.isfinite(endpoint) and endpoint!=0:
            edge=endpoint*ratio
            cross=(edge*ncp)>0
            cross_y=xp.log(xp.where(cross,xp.abs(ncp/edge),1.))
            width=4*sig/xp.maximum(xp.abs(ncp),sig)
            for offset in (-width,width):
                point=xp.where(cross,cross_y+offset,lower)
                points.append(xp.clip(point,lower,upper))
    n_points=len(points)
    points=xp.sort(xp.stack(points),axis=0)
    return lse(xp.stack([part(points[j],points[j+1])
                        for j in range(n_points - 1)]),axis=0)


@lru_cache(maxsize=256)
def _beta_logit_grid(df,nu,Q):
    a_beta,b_beta=.5*df,.5*nu
    p_lower=beta.ppf(1e-35,a_beta,b_beta)
    p_upper_reverse=beta.ppf(1e-35,b_beta,a_beta)
    p_mid=beta.ppf(.5,a_beta,b_beta)
    ylo=float(np.log(p_lower)-np.log1p(-p_lower))
    yhi=float(np.log1p(-p_upper_reverse)-np.log(p_upper_reverse))
    ymid=float(np.log(p_mid)-np.log1p(-p_mid))
    z,lw=legendre(Q)
    return ylo,yhi,ymid,z,lw


def _radial_descriptive(block, i, kappa, eta_r, log_eta_weight, ncp, sig,
                        num_bins, M, backend, approximate=False, per_eta=False):
    """Integrate a descriptive-only effect, preserving the selection bins.

    A=df*S² and B=nu*U² are independent chi². W=A+B and P=A/W are
    independent chi²(df+nu) and beta(df/2,nu/2). At fixed d, κ, P the signed
    test is deterministic; the remaining radial scale has a scaled nct law.
    """
    xp, tensor, lse, _ = _backend(backend)
    dv = float(block["d_obs"][i])
    neff = float(block["n_eff"][i])
    df = float(block["df"][i])
    nu = float(block["orth_df"][i])
    total_df = df+nu
    a_beta,b_beta = .5*df,.5*nu
    # Work on the logit proportion. Wider tails than the original scale
    # quadrature, with split around prior median to resolve its concentration.
    Q=21 if approximate else max(101 if min(df,nu)<5 else 61,block["u_mat"].shape[1])
    ylo,yhi,ymid,z,lw_nodes=_beta_logit_grid(df,nu,Q)
    z=tensor(z)[:,None];logw=tensor(lw_nodes)[:,None]
    # log sigmoid(eta) and log(1-sigmoid(eta)), without cancellation.
    def log_sigmoid(x):
        return -xp.log1p(xp.exp(-xp.abs(x)))+xp.minimum(x,0.)
    log_a = log_sigmoid(eta_r)
    log_1ma = log_sigmoid(-eta_r)
    def boundary(t_abs):
        # t_abs decreases with P; exact bound in logit P.
        if not np.isfinite(t_abs):
            return xp.zeros_like(kappa)+ylo
        frac = t_abs**2/(dv**2*neff)-1/M
        if frac<=0:
            return xp.zeros_like(kappa)+yhi
        val = log_1ma + np.log(df/nu) - 2*xp.log(kappa)-np.log(frac)
        return xp.clip(val,ylo,yhi)
    def radial_piece(lower,upper):
        half=.5*(upper-lower)
        valid=half>0
        safehalf=xp.where(valid,half,1.)
        y=.5*(upper+lower)[None,:]+safehalf[None,:]*z
        lp=log_sigmoid(y)
        lq=log_sigmoid(-y)
        # R = S0 * rcoef, S0=sqrt(W/total_df).
        log_rcoef=.5*(np.log(total_df)+xp.logaddexp(
            log_a[None,:]+lp-np.log(df),
            log_1ma[None,:]+lq-np.log(nu)))
        log_jac=.5*np.log(neff)+log_rcoef-xp.log(kappa)[None,:]
        tv=dv*xp.exp(log_jac)
        q_t=max(41,block["s_mat"].shape[1])
        if approximate:
            ld=laplace_log_t_density(tv,np.float64(total_df),ncp[None,:],sig[None,:],backend=backend)
        elif backend=="numpy":
            ld=known_scale_log_t_density(tv,np.float64(total_df),ncp[None,:],sig[None,:],Q=q_t)
        else:
            ld=adaptive_log_t_density(tv,np.float64(total_df),ncp[None,:],sig[None,:],Q=q_t,backend=backend)
        log_d=ld+log_jac
        log_beta=a_beta*lp+b_beta*lq-betaln(a_beta,b_beta)
        log_q=xp.log(safehalf)[None,:]+logw
        return lse(xp.where(valid[None,:],log_beta+log_q+log_d,-np.inf),axis=0)
    pieces=[]
    if dv==0.:
        w_num=next(w for lo,hi,w in num_bins if lo<=0<=hi)
        pieces=[radial_piece(xp.zeros_like(kappa)+ylo,xp.zeros_like(kappa)+ymid)+xp.log(tensor(w_num).astype("float64")),
                radial_piece(xp.zeros_like(kappa)+ymid,xp.zeros_like(kappa)+yhi)+xp.log(tensor(w_num).astype("float64"))]
    else:
        for lo,hi,w_num in num_bins:
            if dv<0:
                lo,hi=-hi,-lo
            lo=max(lo,0.)
            if hi<=lo: continue
            lower,upper=boundary(hi),boundary(lo)
            mid=xp.clip(xp.zeros_like(lower)+ymid,lower,upper)
            # Splitting the nonlinear beta density at its median improves
            # high-df resolution without rounding any discontinuous bin.
            pieces.append(radial_piece(lower,mid)+xp.log(tensor(w_num).astype("float64")))
            pieces.append(radial_piece(mid,upper)+xp.log(tensor(w_num).astype("float64")))
    conditional=lse(xp.stack(pieces),axis=0) if pieces else xp.zeros_like(kappa)-np.inf
    return conditional if per_eta else lse(conditional+log_eta_weight)


def publication_log_normalizer(block,i,nc,sd,log_eta_prior,spec,omega,direction,
                               backend="numpy",eta_context=None):
    """Log probability of publication before observing any reported statistics."""
    xp,tensor,lse,_=_backend(backend)
    df=float(block["df"][i])
    # Scalars and row-vectors accepted; the quadrature axis is separate.
    nc=xp.atleast_1d(nc); sd=xp.atleast_1d(sd)+xp.zeros_like(nc)
    prior=xp.atleast_1d(log_eta_prior)
    ratio=xp.ones_like(nc)
    bins=publication_bins(df,spec,direction)
    si=tensor(block["s_mat"][i])[:,None]
    lwi=tensor(block["lw_mat"][i])[:,None]
    ordinary=lse(xp.stack([
        lse(lwi+prior[None,:]+_log_interval_at_scale(a,b,si,nc[None,:],sd[None,:],backend))
        +xp.log(tensor(omega[j]).astype("float64")) for a,b,j in bins]))
    # The prior χ² grid is accurate in the ordinary central region, where
    # omitted prior tail mass is negligible relative to the denominator.
    # Rare publication (including tiny weights and adverse effects) or a
    # steep CDF transition merits the conditional-scale evaluation.
    static_central=(df>=10. and block["s_mat"].shape[1]>=35)
    ordinary_ok=(ordinary>-8.) & (xp.max(xp.abs(nc/sd))<12.)
    def exact_mass(nc0,sd0,prior0):
        nc0=xp.atleast_1d(nc0);sd0=xp.atleast_1d(sd0)+xp.zeros_like(nc0)
        ratio0=xp.ones_like(nc0)
        pieces=[]
        for a,b,j in bins:
            lm=_conditional_log_interval(a,b,df,nc0,sd0,ratio0,
                        Q=block["s_mat"].shape[1],backend=backend)
            pieces.append(lse(prior0+lm)+xp.log(tensor(omega[j]).astype("float64")))
        return lse(xp.stack(pieces))

    if eta_context is None or eta_context[2]==1:
        if backend=="numpy" and static_central and ordinary_ok:
            return ordinary
        adaptive=exact_mass(nc,sd,prior)
        if backend=="pytensor" and static_central:
            from pytensor.ifelse import ifelse
            return ifelse(ordinary_ok,ordinary,adaptive)
        return adaptive

    m_eta,s_eta,Q_h,params_callback=eta_context
    eta_ok=(s_eta<=1.2) & (ordinary>-8.)
    # A broad or strongly adverse population can make publication occur
    # mostly in the tail of eta. Locate the publication-weighted eta mass,
    # rather than conditioning its quadrature on the original prior alone.
    if backend=="numpy" and eta_ok:
        if static_central and ordinary_ok:
            return ordinary
        return exact_mass(nc,sd,prior)

    def approximate_publication(e):
        nc0,sd0=params_callback(e)
        ratio=xp.ones_like(nc0)
        terms=[_approx_log_interval(a,b,df,nc0,sd0,ratio,backend)+xp.log(tensor(omega[j]).astype("float64"))
               for a,b,j in bins]
        return lse(xp.stack(terms),axis=0)
    eta_nodes,eta_lw=latent_eta_nodes(m_eta,s_eta,1,max(81,Q_h),
                    approximate_publication,backend=backend)
    nc0,sd0=params_callback(eta_nodes)
    eta_adaptive=exact_mass(nc0[0],sd0[0],eta_lw[0])
    if backend=="pytensor":
        from pytensor.ifelse import ifelse
        prior_adaptive=exact_mass(nc,sd,prior)
        prior_result=ifelse(ordinary_ok,ordinary,prior_adaptive) if static_central else prior_adaptive
        return ifelse(eta_ok,prior_result,eta_adaptive)
    return eta_adaptive

def incomplete_loglik(block, kappa_cls, mu, tau, eta, bias_spec=None,
                      bias_param=0., direction=1., backend="numpy", mode=None):
    """Shared log-domain numerical/symbolic observation likelihood."""
    xp, tensor, lse, sigmoid = _backend(backend)
    is_fixed=kappa_cls=="fixed"
    M=None if is_fixed else (4. if kappa_cls=="paired" else 16.)
    kind="none" if bias_spec is None else bias_spec["kind"]
    selection=kind in ("one","two")
    spec=bias_spec if selection else None
    def params(k,neff):
        nc=np.sqrt(neff)*mu/k
        sd=xp.sqrt(1+neff*tau**2/k**2)
        if kind=="pet": nc=nc+direction*bias_param
        elif kind=="peese": nc=nc+direction*bias_param*k/np.sqrt(neff)
        return nc,sd
    if is_fixed:
        prior_k=tensor(np.array([1.]))
        log_eta_prior=tensor(np.array([0.]))
        eta_prior=None
    else:
        m_eta,s_eta,z_gh,lw_gh=eta
        eta_prior=m_eta+s_eta*tensor(z_gh)
        prior_k=xp.sqrt(M*sigmoid(eta_prior))
        prior_k=xp.maximum(prior_k,1e-12)
        log_eta_prior=tensor(lw_gh)
    def bins_for(i,df):
        weight=lambda j: bias_param[j] if selection else 1.
        return [(max(a,c),min(b,d),weight(j)*q)
                for a,b,j in publication_bins(df,spec,direction)
                for c,d,q in block["report_bins"][i] if max(a,c)<min(b,d)]
    if mode=="ck":
        # Adapt the observed-eta quadrature to the *joint* observation, not
        # only the measured-κ marginal. A saddlepoint guides integration;
        # the actual numerator below evaluates the conditional interval mass.
        def approximate_observation(etas):
            kval=xp.maximum(xp.sqrt(M*sigmoid(etas)),1e-12)
            _,ratios=observed_scale(etas,block,backend=backend)
            out=[]
            for i,df in enumerate(block["df"]):
                neff=float(block["n_eff"][i])
                nci,sdi=params(kval[i],neff)
                dfi=float(df)+float(block["nu_orth"][i])
                pieces=[]
                for a,b,w_num in bins_for(i,float(df)):
                    for c,d in block["t_intervals"][i]:
                        lo,hi=max(a,c),min(b,d)
                        if lo<hi:
                            pieces.append(_approx_log_interval(lo,hi,dfi,nci,sdi,ratios[i],backend)+xp.log(tensor(w_num).astype("float64")))
                out.append(lse(xp.stack(pieces),axis=0))
            return xp.stack(out)
        observed_eta,observed_eta_lw=observed_eta_nodes(
            block,m_eta,s_eta,1 if len(z_gh)==1 else max(81,len(z_gh)),backend=backend,
            observation_loglik=approximate_observation)
        conditional_df,conditional_ratio=observed_scale(observed_eta,block,backend=backend)
        obs_k=xp.maximum(xp.sqrt(M*sigmoid(observed_eta)),1e-12)
    total=tensor(0.)
    for i,df in enumerate(block["df"]):
        df=float(df); neff=float(block["n_eff"][i])
        nc,sd=params(prior_k,neff)
        # Publication denominator always integrates the *unconditional*
        # population of possible tests, before observing khat or report form.
        eta_context=None if is_fixed else (
            m_eta,s_eta,len(z_gh),lambda e:params(xp.maximum(xp.sqrt(M*sigmoid(e)),1e-12),neff))
        log_norm=publication_log_normalizer(block,i,nc,sd,log_eta_prior,spec,
                    bias_param,direction,backend,eta_context=eta_context) if selection else tensor(0.)
        num_bins=bins_for(i,df)
        if mode in ("c_only","ck"):
            if mode=="ck":
                kv=obs_k[i]; logkw=observed_eta_lw[i]
                nci,sdi=params(kv,neff)
                ratio=conditional_ratio[i]
                dfi=df+float(block["nu_orth"][i])
            else:
                nci,sdi=nc,sd; logkw=log_eta_prior
                ratio=xp.ones_like(prior_k); dfi=df
            censored=[(max(a,c),min(b,d),w_num)
                      for a,b,w_num in num_bins for c,d in block["t_intervals"][i]
                      if max(a,c)<min(b,d)]
            def exact_censored(nc0,sd0,ratio0,df0,logw0):
                pieces=[]
                for lo,hi,w_num in censored:
                    lm=_conditional_log_interval(lo,hi,df0,nc0,sd0,ratio0,
                                  Q=block["s_mat"].shape[1],backend=backend)
                    pieces.append(lse(logw0+lm)+xp.log(tensor(w_num).astype("float64")))
                return lse(xp.stack(pieces)) if pieces else tensor(-np.inf)
            numerator=exact_censored(nci,sdi,ratio,dfi,logkw)
            if mode=="c_only" and not is_fixed and len(z_gh)!=1:
                eta_ok=(s_eta<=1.2) & (numerator>-8.)
                if backend=="pytensor" or not eta_ok:
                    def approx_censored(etas):
                        kv=xp.maximum(xp.sqrt(M*sigmoid(etas)),1e-12)
                        nc0,sd0=params(kv,neff);ratio0=xp.ones_like(kv)
                        pieces=[_approx_log_interval(lo,hi,df,nc0,sd0,ratio0,backend)+xp.log(tensor(w).astype("float64"))
                                for lo,hi,w in censored]
                        return lse(xp.stack(pieces),axis=0)
                    en,elw=latent_eta_nodes(m_eta,s_eta,1,max(81,len(z_gh)),approx_censored,backend=backend)
                    kval=xp.maximum(xp.sqrt(M*sigmoid(en[0])),1e-12)
                    nc0,sd0=params(kval,neff)
                    adapted=exact_censored(nc0,sd0,xp.ones_like(kval),df,elw[0])
                    if backend=="pytensor":
                        from pytensor.ifelse import ifelse
                        numerator=ifelse(eta_ok,numerator,adapted)
                    else:numerator=adapted
        elif mode=="d_only":
            dv=float(block["d_obs"][i])
            if is_fixed:
                tv=dv*np.sqrt(neff)
                bw=next(w for a,b,w in num_bins if a<=tv<=b)
                numerator=lse(adaptive_log_t_density(np.float64(tv),np.float64(df),nc,sd,
                    Q=max(41,block["s_mat"].shape[1]),backend=backend))+np.log(np.sqrt(neff))+xp.log(tensor(bw).astype("float64"))
            else:
                numerator=_radial_descriptive(block,i,prior_k,eta_prior,log_eta_prior,nc,sd,num_bins,M,backend)
                if len(z_gh)!=1:
                    eta_ok=(s_eta<=1.2) & (numerator>-8.)
                    if backend=="pytensor" or not eta_ok:
                        def approx_descriptive(etas):
                            kval=xp.maximum(xp.sqrt(M*sigmoid(etas[0])),1e-12)
                            nc0,sd0=params(kval,neff)
                            return _radial_descriptive(block,i,kval,etas[0],xp.zeros_like(kval),
                                nc0,sd0,num_bins,M,backend,approximate=True,per_eta=True)[None,:]
                        en,elw=latent_eta_nodes(m_eta,s_eta,1,max(81,len(z_gh)),
                                             approx_descriptive,backend=backend)
                        kval=xp.maximum(xp.sqrt(M*sigmoid(en[0])),1e-12)
                        nc0,sd0=params(kval,neff)
                        adapted=_radial_descriptive(block,i,kval,en[0],elw[0],nc0,sd0,num_bins,M,backend)
                        if backend=="pytensor":
                            from pytensor.ifelse import ifelse
                            numerator=ifelse(eta_ok,numerator,adapted)
                        else:numerator=adapted
        else:
            raise ValueError(f"Unknown observation mode: {mode}")
        total=total+numerator-log_norm
    return total
