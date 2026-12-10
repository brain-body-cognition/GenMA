"""Numerically stable conditional scale and measured-sensitivity integration.

The Gaussian contrast divided by a chi-square scale is a scaled
noncentral t. For paired reports the observed sensitivity ratio additionally
conditions that scale, leaving a log-F measurement density for eta.
"""
from functools import lru_cache
import numpy as np
from scipy.special import expit, gammaln, betaln, log_ndtr, logsumexp
from scipy.stats import nct, t as student_t

LOG_2PI = np.log(2*np.pi)


@lru_cache(maxsize=32)
def legendre(Q):
    x,w=np.polynomial.legendre.leggauss(Q)
    return x,np.log(w)


def _backend(backend):
    if backend=="numpy":
        return np,np.asarray,logsumexp,expit
    if backend=="pytensor":
        import pytensor.tensor as pt
        return pt,lambda x: pt.cast(pt.as_tensor_variable(x),"float64"),pt.logsumexp,pt.sigmoid
    raise ValueError("Unknown quadrature backend")


def log_normal_cdf(x, backend="numpy"):
    """Log Φ(x), including far negative tails in the symbolic backend."""
    if backend=="numpy":
        return log_ndtr(x)
    import pytensor.tensor as pt
    x=pt.cast(pt.as_tensor_variable(x),"float64")
    # erfcx avoids underflow of erfc in the negative tail. Both branches
    # are kept finite on their unused domains for symbolic evaluation.
    xn=pt.minimum(x,0.)
    xp=pt.maximum(x,0.)
    return pt.switch(x<0., np.log(.5)+pt.log(pt.erfcx(-xn/np.sqrt(2.)))-.5*xn*xn,
                     pt.log1p(-.5*pt.erfc(xp/np.sqrt(2.))))


def log_normal_interval(lo, hi, backend="numpy"):
    """Log Pr(lo < Z < hi), with stable subtraction on either tail."""
    xp,tensor,_,_=_backend(backend)
    lo,hi=tensor(lo),tensor(hi)
    # Reflect a positive interval onto the negative tail.
    l=xp.where(lo>0.,-hi,lo)
    u=xp.where(lo>0.,-lo,hi)
    a=log_normal_cdf(u,backend)
    b=log_normal_cdf(l,backend)
    # Both -inf only if the interval is empty at -inf.
    delta=xp.where(xp.isinf(a),-np.inf,b-a)
    # expm1 is accurate when the difference of log CDFs is small.
    with np.errstate(divide="ignore",invalid="ignore"):
        out=a+xp.log(-xp.expm1(xp.minimum(delta,0.)))
    return xp.where(hi>lo,out,-np.inf)


def adaptive_scale_nodes(t, df, ncp, sig, Q=41, backend="numpy"):
    """Quadrature for S|t at the analytic mode of the joint log-scale integrand.

    Broadcast input arrays first; the last returned dimension is quadrature.
    log_weights integrate the original scale law, not the conditional law.
    Bounds follow a 45-log-unit drop from the conditional mode.
    """
    xp,tensor,lse,_=_backend(backend)
    t,df,ncp,sig=map(tensor,(t,df,ncp,sig))
    D=df+1.
    a=df+(t/sig)**2
    b=(t/sig)*(ncp/sig)
    root=2*xp.sqrt(a*D)
    size=xp.maximum(xp.abs(b),root)
    disc=size*xp.sqrt((b/size)**2+(root/size)**2)
    # The alternative formula prevents cancellation for a negative b.
    sm=xp.where(b>=0.,(xp.maximum(b,0.)+disc)/(2*a),
                  2*D/(disc-xp.minimum(b,0.)))
    P=a*sm*sm
    C=D+P
    L=45.
    # Right curvature increases with offset; on the left the bound from
    # D*(delta-exp(delta)+1) controls the long gamma tail.
    near=xp.sqrt(2*np.e*L/C)
    left=xp.where(near<1.,near,L/D+1.)
    right=xp.sqrt(2*L/C)
    def drop(delta):
        e=xp.expm1(delta)
        return D*(e-delta)+.5*P*e*e
    # Tighten the conservative left bound, retaining a guaranteed bracket.
    lo=xp.zeros_like(left);hi=left
    for _ in range(18):
        mid=(lo+hi)*.5
        mask=drop(-mid)<L
        lo=xp.where(mask,mid,lo);hi=xp.where(mask,hi,mid)
    left=hi
    x,lw=legendre(max(31,int(Q)))
    lh=left*.5;rh=right*.5
    delta=xp.concatenate([-lh[...,None]+lh[...,None]*tensor(x),
                           rh[...,None]+rh[...,None]*tensor(x)],axis=-1)
    node_lw=xp.concatenate([xp.log(lh)[...,None]+tensor(lw),
                            xp.log(rh)[...,None]+tensor(lw)],axis=-1)
    y=xp.log(sm)[...,None]+delta
    # Gamma/chi-square scale density on log S.
    const=np.log(2.)+.5*df*xp.log(.5*df)-(gammaln(.5*df) if backend=="numpy" else xp.gammaln(.5*df))
    s=xp.exp(y)
    log_w=const[...,None]+df[...,None]*y-.5*df[...,None]*s*s+node_lw
    return s,log_w


def adaptive_log_t_density(t, df, ncp, sig, Q=41, backend="numpy"):
    """Log density of T=X/S, X~Normal(ncp,sig²), df*S²~chi²(df)."""
    xp,tensor,lse,_=_backend(backend)
    t,df,ncp,sig=map(tensor,(t,df,ncp,sig))
    s,lw=adaptive_scale_nodes(t,df,ncp,sig,Q,backend)
    z=(s*t[...,None]-ncp[...,None])/sig[...,None]
    return lse(lw+xp.log(s)-.5*LOG_2PI-xp.log(sig)[...,None]-.5*z*z,axis=-1)


def known_scale_log_t_density(t, df, ncp, sig, Q=61):
    """Analytic scaled noncentral t, with stable conditional quadrature.

    The central law is exact analytically. SciPy's noncentral evaluation can
    suffer cancellation or overflow for extreme/opposite-sign arguments;
    those cases use the mode-adapted integral instead.
    """
    t,df,ncp,sig=np.broadcast_arrays(t,df,ncp,sig)
    out=np.empty_like(t,dtype=float)
    central=ncp==0.
    out[central]=student_t.logpdf(t[central]/sig[central],df[central])-np.log(sig[central])
    # Use the standard library analytic density for ordinary, same-tail
    # arguments; avoid its numerical cancellation for adverse tails.
    regular=~central & (np.abs(ncp/sig)<5.) & (np.abs(t/sig)<8.) & (t*ncp>=0.)
    if regular.any():
        try:
            with np.errstate(all="ignore"):
                out[regular]=nct.logpdf(t[regular]/sig[regular],df[regular],ncp[regular]/sig[regular])-np.log(sig[regular])
            regular &= np.isfinite(out)
        except (OverflowError, FloatingPointError, RuntimeError):
            regular=np.zeros_like(regular,dtype=bool)
    fallback=~(central|regular)
    if fallback.any():
        out[fallback]=adaptive_log_t_density(t[fallback],df[fallback],ncp[fallback],sig[fallback],Q)
    return out


def laplace_log_t_density(t,df,ncp,sig,backend="numpy"):
    """Cheap conditional log-density approximation for *locating* eta mass.

    The actual likelihood is always evaluated by adaptive_log_t_density.
    """
    xp,tensor,_,_=_backend(backend)
    t,df,ncp,sig=map(tensor,(t,df,ncp,sig))
    D=df+1.;a=df+(t/sig)**2;b=(t/sig)*(ncp/sig)
    root=2*xp.sqrt(a*D)
    size=xp.maximum(xp.abs(b),root)
    disc=size*xp.sqrt((b/size)**2+(root/size)**2)
    sm=xp.where(b>=0.,(xp.maximum(b,0.)+disc)/(2*a),2*D/(disc-xp.minimum(b,0.)))
    curvature=D+a*sm*sm
    const=np.log(2.)+.5*df*xp.log(.5*df)-(gammaln(.5*df) if backend=="numpy" else xp.gammaln(.5*df))
    f0=const+D*xp.log(sm)-.5*df*sm*sm-.5*((t*sm-ncp)/sig)**2-.5*LOG_2PI-xp.log(sig)
    return f0+.5*(LOG_2PI-xp.log(curvature))


def adaptive_normal_nodes(target,mode,curvature,Q_h,backend="numpy"):
    """Place quadrature on the full log integrand on standard-normal z."""
    xp,tensor,_,_=_backend(backend)
    row=xp.arange(mode.shape[0])
    span=xp.maximum(20.,xp.abs(mode)+20.)
    local=mode[:,None]+tensor(np.linspace(-4.,4.,17))[None,:]/xp.sqrt(curvature)[:,None]
    # Expand the global search if the strongest candidate is near its edge.
    for _ in range(3):
        global_grid=span[:,None]*tensor(np.linspace(-1.,1.,65))
        grid=xp.concatenate([global_grid,local],axis=1)
        vals=target(grid)
        peak_z=grid[row,xp.argmax(vals,axis=1)]
        expand=xp.abs(peak_z)>.85*span
        if backend=="numpy" and not np.any(expand):
            break
        span=xp.where(expand,2*span,span)
    global_grid=span[:,None]*tensor(np.linspace(-1.,1.,65))
    grid=xp.concatenate([global_grid,local],axis=1)
    vals=target(grid)
    peak_z=grid[row,xp.argmax(vals,axis=1)]
    step=span/32.
    for _ in range(5):
        zs=peak_z[:,None]+step[:,None]*tensor(np.linspace(-2.,2.,9))
        peak_z=zs[row,xp.argmax(target(zs),axis=1)]
        step=step*.25
    mode=peak_z
    peak=target(mode[:,None])[:,0]
    h=xp.maximum(step,1e-4)
    ws=mode[:,None]+h[:,None]*tensor(np.array([-1.,1.]))
    v=target(ws)
    cur=xp.maximum((2*peak-v[:,0]-v[:,1])/(h*h),.02)
    width=1/xp.sqrt(cur)
    dist=width[:,None]*tensor(np.array([.5,1,2,3,4,6,8,10,12,16,20,30,40,60,80.]))
    gl=target(mode[:,None]-dist);gr=target(mode[:,None]+dist)
    def extent(v):
        return xp.min(xp.where(peak[:,None]-v>=65.,dist,dist[:,-1:]),axis=1)
    left,right=extent(gl),extent(gr)
    close=vals>=peak[:,None]-65.
    left=xp.maximum(left,mode-xp.min(xp.where(close,grid,mode[:,None]),axis=1))
    right=xp.maximum(right,xp.max(xp.where(close,grid,mode[:,None]),axis=1)-mode)
    x,lw=legendre(max(41,int(Q_h)))
    lh=left*.5;rh=right*.5
    z=xp.concatenate([mode[:,None]-lh[:,None]+lh[:,None]*tensor(x),
                      mode[:,None]+rh[:,None]+rh[:,None]*tensor(x)],axis=1)
    qlw=xp.concatenate([xp.log(lh)[:,None]+tensor(lw),
                        xp.log(rh)[:,None]+tensor(lw)],axis=1)
    return z,qlw-.5*(LOG_2PI+z*z)


def latent_eta_nodes(m_eta,s_eta,n_rows,Q_h,observation_loglik,backend="numpy"):
    """Population eta integration centred on the exact-test likelihood."""
    xp,tensor,_,_=_backend(backend)
    if Q_h==1 or (backend=="numpy" and float(s_eta)<=1e-12):
        eta=xp.zeros((n_rows,1))+m_eta
        return eta,xp.zeros_like(eta)
    def target(z):
        return -.5*z*z+observation_loglik(m_eta+s_eta*z)
    z,lw=adaptive_normal_nodes(target,xp.zeros(n_rows),xp.ones(n_rows),Q_h,backend)
    return m_eta+s_eta*z,lw


def observed_eta_nodes(block, m_eta, s_eta, Q_h=11, backend="numpy", observation_loglik=None):
    """Integrate population eta conditional on measured kappa.

    Returns (eta, log weights), shape (study, node). Weights include the
    population-normal prior, measured-ratio log-F likelihood and change
    of variables from eta_hat to kappa_hat. They are NOT normalised.
    """
    xp,tensor,lse,sigmoid=_backend(backend)
    m_eta,s_eta=tensor(m_eta),tensor(s_eta)
    a=tensor(block["df"]*.5)
    b=tensor(block["nu_orth"]*.5)
    eta_hat=tensor(block["eta_hat"])
    logr=tensor(np.log(block["df"]/block["nu_orth"]))
    # Jacobian stored with gamma normalising constant in the original block.
    jac=tensor(block["const_k"] + .5*block["nu_orth"]*np.log(2.)+gammaln(.5*block["nu_orth"]))
    log_beta=tensor(betaln(.5*block["df"],.5*block["nu_orth"]))
    def log_ratio(eta):
        v=logr[:,None]+eta_hat[:,None]-eta
        # Equivalent to a*v-(a+b)*softplus(v), but stable for large v.
        return -a[:,None]*xp.logaddexp(0.,-v)-b[:,None]*xp.logaddexp(0.,v)-log_beta[:,None]+jac[:,None]
    if Q_h==1 or (backend=="numpy" and float(s_eta)<=1e-12):
        eta=xp.zeros_like(eta_hat)[:,None]+m_eta
        return eta,log_ratio(eta)
    # The log posterior for z=(eta-m)/s is strictly concave. Its derivative
    # is bounded between -z-s*a and -z+s*b, giving a guaranteed bracket.
    lo=-s_eta*a;hi=s_eta*b
    for _ in range(38):
        mid=(lo+hi)*.5
        deriv=-mid+s_eta*(-a+(a+b)*sigmoid(logr+eta_hat-m_eta-s_eta*mid))
        lo=xp.where(deriv>0.,mid,lo);hi=xp.where(deriv>0.,hi,mid)
    mode=(lo+hi)*.5
    # If a joint observation is informative, its conditional likelihood can
    # move eta far into the tail of the ratio-only posterior. Locate the
    # *joint* mass using a cheap conditional observation approximation.
    if observation_loglik is not None:
        def target(z):
            return log_ratio(m_eta+s_eta*z)-.5*z*z+observation_loglik(m_eta+s_eta*z)
        curvature=1+s_eta*s_eta*(a+b)*sigmoid(logr+eta_hat-m_eta-s_eta*mode)*sigmoid(m_eta+s_eta*mode-logr-eta_hat)
        z,qlw=adaptive_normal_nodes(target,mode,curvature,Q_h,backend)
        eta=m_eta+s_eta*z
        return eta,log_ratio(eta)+qlw
    peak=log_ratio(m_eta+s_eta*mode[:,None])[:,0]-.5*mode*mode
    # Prior contributes at least unit curvature. Find data-adaptive bounds
    # on either side of the measurement posterior mode, allowing deep tails.
    def bound(side):
        lo=xp.zeros_like(mode);hi=xp.zeros_like(mode)+np.sqrt(2*60.)
        for _ in range(18):
            mid=(lo+hi)*.5
            z=mode+side*mid
            drop=peak-(log_ratio(m_eta+s_eta*z[:,None])[:,0]-.5*z*z)
            mask=drop<60.
            lo=xp.where(mask,mid,lo);hi=xp.where(mask,hi,mid)
        return hi
    left,right=bound(-1.),bound(1.)
    x,lw=legendre(max(41,int(Q_h)))
    half=(left+right)*.5
    z=mode[:,None]+(right-left)[:,None]*.5+half[:,None]*tensor(x)
    eta=m_eta+s_eta*z
    return eta,log_ratio(eta)-.5*(LOG_2PI+z*z)+tensor(lw)+xp.log(half)[:,None]


def observed_scale(eta, block, backend="numpy"):
    """Conditional S=s0*S', df_cond*S'²~chi²(df_cond), given eta and khat."""
    xp,tensor,_,_=_backend(backend)
    df=tensor(block["df"]);nu=tensor(block["nu_orth"])
    cond=df+nu
    lden=xp.logaddexp(xp.log(df)[:,None],xp.log(nu)[:,None]+eta-tensor(block["eta_hat"])[:,None])
    return cond,xp.exp(.5*(xp.log(cond)[:,None]-lden))
