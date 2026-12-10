"""Independent quadrature references for extreme tests and sensitivity ratios."""
import numpy as np
import pandas as pd
import pytest
from scipy.integrate import quad
from scipy.optimize import minimize_scalar
from scipy.special import betaln, expit, gammaln
from scipy.stats import norm, t
from genma import prepare_studies, joint_loglik_np
from genma.likelihood import BIAS_SPECS
from genma.quadrature import adaptive_log_t_density


def _log_integral(f,lo,hi):
    # Locate the scale independently, then integrate relative to its peak.
    x=np.linspace(lo,hi,161)
    v=np.array([f(z) for z in x])
    i=int(v.argmax())
    opt=minimize_scalar(lambda z:-f(z),bounds=(x[max(i-1,0)],x[min(i+1,len(x)-1)]),method="bounded")
    peak=-opt.fun
    left=max(lo,opt.x-1.);right=min(hi,opt.x+1.)
    p=quad(lambda y:np.exp(f(y)-peak),lo,hi,
           points=sorted(set([left,opt.x,right])),epsabs=2e-9,limit=250)[0]
    return peak+np.log(p)


def _reference_t(tv,df,nc,sd):
    # Independent adaptive quadrature of the untruncated log-scale density.
    c=np.log(2)+.5*df*np.log(df*.5)-gammaln(.5*df)
    def f(y):
        s=np.exp(y)
        return c+(df+1)*y-.5*df*s*s+norm.logpdf((tv*s-nc)/sd)-np.log(sd)
    return _log_integral(f,-60,10)


def _reference_pair(n,tv,mu,tau,kh,m,s):
    a=(n-1.)/2
    def f(z):
        eta=m+s*z;k=np.sqrt(4*expit(eta))
        nc=np.sqrt(n)*mu/k;sd=np.sqrt(1+n*tau*tau/k**2)
        if kh is None:
            return norm.logpdf(z)+float(adaptive_log_t_density(tv,n-1.,nc,sd,Q=101))
        eh=np.log(kh**2/(4-kh**2))
        log_ratio=-a*np.logaddexp(0.,eta-eh)-a*np.logaddexp(0.,eh-eta)-betaln(a,a)+np.log(8/(kh*(4-kh**2)))
        scale=np.sqrt(2/(1+np.exp(eta-eh)))
        return norm.logpdf(z)+log_ratio+float(adaptive_log_t_density(tv*scale,2*(n-1.),nc,sd,Q=101))+np.log(scale)
    return _log_integral(f,-30.,30.)


@pytest.mark.parametrize("n,tv",[(42,31.7),(46,17.681703),(21,16.41)])
@pytest.mark.parametrize("tau",[0.,.5])
def test_real_extreme_central_t(n,tv,tau):
    b=prepare_studies(pd.DataFrame([dict(design="one_sample",n_eff=n,df=n-1,t=tv)]))
    sd=np.sqrt(1+n*tau*tau)
    truth=t.logpdf(tv/sd,n-1)-np.log(sd)
    assert joint_loglik_np(b,0.,tau)==pytest.approx(truth,abs=1e-10)


@pytest.mark.parametrize("tv,df,nc,sd",[(31.7,41,3.24,1.),(-17.68,45,6.,1.),(5.,1,-30.,1.),(1.,1,2.,1.4)])
def test_adaptive_scale_against_independent_quad(tv,df,nc,sd):
    ref=_reference_t(tv,df,nc,sd)
    assert float(adaptive_log_t_density(tv,df,nc,sd,Q=35))==pytest.approx(ref,abs=2e-8)


@pytest.mark.parametrize("n,tv,mu,tau,kh,m,s",[
    (100,10*.5/.75,.5,.12,.75,-1.2,1.1),
    (500,np.sqrt(500)*.5/.6,.5,.12,.6,-1.2,.8),
    (500,100.,.5,.01,.6,-1.2,.8),
    (1000,-100.,1.,0.,.6,-1.2,.8),
    (1000,100.,.5,0.,None,-1.2,.8),
    (1000,31.7,.5,.01,None,-1.2,1.1),
])
def test_informative_or_extreme_paired_likelihood(n,tv,mu,tau,kh,m,s):
    b=prepare_studies(pd.DataFrame([dict(design="paired",n_eff=n,df=n-1,t=tv,khat=kh)]))
    ref=_reference_pair(n,tv,mu,tau,kh,m,s)
    for q in (11,31,61):
        assert joint_loglik_np(b,mu,tau,{"paired":(m,s)},Q_h=q)==pytest.approx(ref,abs=5e-7)


def test_extreme_marginal_evidence_against_independent_quad():
    # Two actual mutual-exclusivity tests, the same effect prior and no
    # heterogeneity: previously density error did not cancel between models.
    xs=[(42,31.7),(46,17.681703)]
    b=prepare_studies(pd.DataFrame([dict(design="one_sample",n_eff=n,df=n-1,t=t) for n,t in xs]))
    ref0=sum(_reference_t(v,n-1,0.,1.) for n,v in xs)
    def ref_alt(mu):
        return norm.logpdf(mu,scale=1/np.sqrt(2))+sum(_reference_t(v,n-1,np.sqrt(n)*mu,1.) for n,v in xs)
    def actual_alt(mu):
        return norm.logpdf(mu,scale=1/np.sqrt(2))+joint_loglik_np(b,mu,0.)
    expected=_log_integral(ref_alt,-8,8)-ref0
    found=_log_integral(actual_alt,-8,8)-joint_loglik_np(b,0.,0.)
    assert found==pytest.approx(expected,abs=2e-6)


@pytest.mark.parametrize("design,n,tv,mu,tau,kh,m,s",[
    ("one_sample",42,31.7,0.,0.,None,0.,0.),
    ("paired",500,100.,.5,.01,.6,-1.2,.8),
    ("paired",1000,31.7,.5,.01,None,-1.2,1.1),
])
def test_extreme_symbolic_parity(design,n,tv,mu,tau,kh,m,s):
    pt=pytest.importorskip("pytensor.tensor")
    pytest.importorskip("pymc")
    from genma.smc import build_exact_loglik_pt
    b=prepare_studies(pd.DataFrame([dict(design=design,n_eff=n,df=n-1,t=tv,khat=kh)]))
    ep={} if design=="one_sample" else {"paired":(m,s)}
    ept={k:tuple(pt.as_tensor_variable(np.float64(v)) for v in e) for k,e in ep.items()}
    kw=dict(bias_kind="selection",bias_param=np.array([1.,.3]),sel_name="one_05")
    target=joint_loglik_np(b,mu,tau,ep,**kw)
    spec=next(b for b in BIAS_SPECS if b["name"]=="one_05")
    result=build_exact_loglik_pt(b,pt.as_tensor_variable(np.float64(mu)),pt.as_tensor_variable(np.float64(tau)),
                                  ept,spec,pt.as_tensor_variable(kw["bias_param"])).eval()
    assert float(result)==pytest.approx(target,abs=1e-7)


def test_numerical_op_matches_exact_likelihood():
    pt=pytest.importorskip("pytensor.tensor")
    pytest.importorskip("pymc")
    import pytensor
    from genma.smc import build_exact_loglik_op
    b=prepare_studies(pd.DataFrame([
        dict(design="paired",n_eff=500,df=499,t=31.7),
        dict(design="paired",n_eff=100,df=99,t=6.7,khat=.75),
        dict(design="one_sample",n_eff=42,df=41,t=31.7),
    ]))
    spec=next(x for x in BIAS_SPECS if x["name"]=="one_05")
    mu,tau,m,s=pt.dscalars("mu","tau","m","s")
    omega=pt.dvector("omega")
    op=build_exact_loglik_op(b,mu,tau,{"paired":(m,s)},spec,omega)
    fn=pytensor.function([mu,tau,m,s,omega],op,mode="FAST_COMPILE")
    for values in [(-1.,0.,-3.,3.,np.array([1.,1e-200])),(.5,.12,-1.2,1.1,np.array([1.,.3]))]:
        m0,t0,e0,s0,w=values
        expected=joint_loglik_np(b,m0,t0,{"paired":(e0,s0)},bias_kind="selection",bias_param=w,sel_name="one_05")
        assert float(fn(*values))==pytest.approx(expected,abs=1e-10)


def test_small_valid_measured_ratio_is_preserved():
    b=prepare_studies(pd.DataFrame([dict(design="paired",n_eff=30,df=29,t=1.,khat=.0001)]))
    assert b["paired"]["modes"]["tk"]["khat"][0]==pytest.approx(.0001)
