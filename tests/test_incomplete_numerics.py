"""Independent reference tests for censored and descriptive likelihood tails."""
import numpy as np
import pandas as pd
import pytest
from scipy.integrate import quad
from scipy.optimize import minimize_scalar
from scipy.special import log_ndtr, logsumexp, expit, logit, gammaln
from scipy.stats import t as student_t, norm, f, beta, nct

from genma import prepare_studies, joint_loglik_np
from genma.incomplete import _conditional_log_interval, incomplete_loglik, publication_log_normalizer
from genma.likelihood import BIAS_SPECS, gh_quad_nodes


def _log_integral(fun,bounds,margin=12.):
    mode=minimize_scalar(lambda x:-fun(x),bounds=bounds,method="bounded",
                         options={"xatol":1e-10}).x
    peak=fun(mode)
    scaled=lambda x:np.exp(fun(x)-peak)
    ans=quad(scaled,mode-margin,mode,epsabs=1e-10,limit=180)[0]
    ans+=quad(scaled,mode,mode+margin,epsabs=1e-10,limit=180)[0]
    return peak+np.log(ans)


def _log_normal_mass(a,b):
    # Independent scalar reference (not the package helper).
    if a>0:
        a,b=-b,-a
    la,lb=log_ndtr(a),log_ndtr(b)
    return lb+np.log(-np.expm1(la-lb))


def _reference_interval(lo,hi,df,ncp,sig,ratio=1.):
    c=np.log(2)+.5*df*np.log(.5*df)-gammaln(.5*df)
    def ll(y):
        s=np.exp(y)
        return c+df*y-.5*df*s*s+_log_normal_mass(
            (lo*ratio*s-ncp)/sig,(hi*ratio*s-ncp)/sig)
    return _log_integral(ll,(-25.,10.),margin=45. if df<3 else 12.)


@pytest.mark.parametrize("df,nc,sd,lo,hi",[
    (99.,-30.,1.,31.,np.inf),
    (41.,0.,1.,31.7,np.inf),
    (19.,5.,1.2,1.,1.00001),
    (1.,30.,1.,31.,np.inf),
])
def test_censored_adaptive_tail_mass(df,nc,sd,lo,hi):
    got=_conditional_log_interval(lo,hi,df,np.array([nc]),np.array([sd]),np.ones(1))[0]
    expected=_reference_interval(lo,hi,df,nc,sd)
    # This includes an event with log probability below -690 (no flooring).
    assert got==pytest.approx(expected,abs=2e-6)


def test_publication_probability_stable_for_extreme_weights():
    df,n=99.,100.
    mu,tau=-3.,0.
    spec=next(b for b in BIAS_SPECS if b["name"]=="one_05")
    omega=np.array([1.,1e-300])
    row=dict(design="one_sample",n_eff=n,df=df,t_intervals=((31.,np.inf),))
    blocks=prepare_studies(pd.DataFrame([row]))
    block=blocks["fixed"]["other_modes"]["c_only"]
    cutoff=student_t.isf(.05,df)
    logprob=_reference_interval(cutoff,np.inf,df,-30.,1.)
    logother=_reference_interval(-np.inf,cutoff,df,-30.,1.)
    lognorm=logsumexp([logprob,logother+np.log(omega[1])])
    assert publication_log_normalizer(block,0,np.array([-30.]),np.ones(1),
        np.zeros(1),spec,omega,1.)==pytest.approx(lognorm,abs=2e-6)
    expected=_reference_interval(31.,np.inf,df,-30.,1.)-lognorm
    got=joint_loglik_np(blocks,mu,tau,bias_kind="selection",bias_param=omega,
                        sel_name="one_05")
    assert got==pytest.approx(expected,abs=2e-6)


def test_observed_error_ratio_extreme_censored_joint():
    # Conditional scale and ratio density from independent log-F law, with
    # nested adaptive scalar integration (rather than GenMA's adaptive nodes).
    n,df=500.,499.
    nu=df; kh=.6; M=4.; lo=100.
    eh=logit(kh**2/M); m,spread=-1.2,1.1
    mu,tau=.5,0.
    D=df+nu; jac=np.log(2*M/(kh*(M-kh**2)))
    def eta_ll(eta):
        k=np.sqrt(M*expit(eta))
        ratio=np.sqrt(D/(df+nu*np.exp(eta-eh)))
        nc=np.sqrt(n)*mu/k; sd=np.sqrt(1+n*tau*tau/(k*k))
        logprob=_reference_interval(lo,np.inf,D,nc,sd,ratio)
        return norm.logpdf(eta,m,spread)+f.logpdf(np.exp(eh-eta),df,nu)+eh-eta+jac+logprob
    expected=_log_integral(eta_ll,(m-20*spread,m+20*spread))
    data=pd.DataFrame([dict(design="paired",n_eff=n,df=df,khat=kh,
                            t_intervals=((lo,np.inf),))])
    got=joint_loglik_np(prepare_studies(data),mu,tau,{"paired":(m,spread)})
    assert got==pytest.approx(expected,abs=2e-7)


def test_descriptive_selected_radial_integral():
    # Scalar quadrature in beta proportion with analytic scaled nct kernel;
    # independent from the package's logit and conditional-scale quadrature.
    n,df=20.,19.;k=.8;mu,tau=.3,.2;dv=.35
    eta=logit(k*k/4);A=k*k/4;ab=df/2;D=2*df
    omega=np.array([1.,.2]);cut=student_t.isf(.05,df)
    spec="one_05"
    nc=np.sqrt(n)*mu/k;sig=np.sqrt(1+n*tau*tau/(k*k))
    def density(p):
        rcoef=np.sqrt(2*(A*p+(1-A)*(1-p)))
        jac=np.sqrt(n)*rcoef/k
        test=dv*np.sqrt(n)/k*np.sqrt(A+(1-A)*(1-p)/p)
        return beta.pdf(p,ab,ab)*nct.pdf(dv*jac/sig,D,nc/sig)/sig*jac*(omega[0] if test>=cut else omega[1])
    frac=cut**2*k*k/(dv*dv*n)-A
    p0=1. if frac<=0 else (1-A)/(1-A+frac)
    num=quad(density,0,1,points=[p0],epsabs=1e-10)[0]
    normprob=nct.sf(cut/sig,df,nc/sig)+omega[1]*nct.cdf(cut/sig,df,nc/sig)
    data=pd.DataFrame([dict(design="paired",n_eff=n,df=df,d_obs=dv)])
    got=joint_loglik_np(prepare_studies(data),mu,tau,{"paired":(eta,0.)},
             Q_h=1,bias_kind="selection",bias_param=omega,sel_name=spec)
    assert got==pytest.approx(np.log(num/normprob),abs=2e-8)


@pytest.mark.parametrize("mode",["c_only","ck","d_only"])
def test_incomplete_pytensor_numerical_parity(mode):
    pt=pytest.importorskip("pytensor.tensor")
    # Both use identical 64-bit parameters; PyTensor may auto-cast literal
    # Python constants to float32 if dtype is omitted.
    row=dict(design="paired",n_eff=100.,df=99.)
    if mode=="d_only":row["d_obs"]=.3
    elif mode=="ck":row.update(khat=.6,t_intervals=((-2.,1.),))
    else:row["t_intervals"]=((30.,np.inf),)
    block=prepare_studies(pd.DataFrame([row]))["paired"]["modes"][mode]
    z,lw,_=gh_quad_nodes(7)
    ep=(-1.2,1.1,z,lw)
    t_ep=(pt.as_tensor_variable(np.float64(ep[0])),pt.as_tensor_variable(np.float64(ep[1])),z,lw)
    spec=next(s for s in BIAS_SPECS if s["name"]=="two_05")
    omega=np.array([1.,.2])
    val=incomplete_loglik(block,"paired",.5,.12,ep,spec,omega,mode=mode)
    symbolic=incomplete_loglik(block,"paired",pt.as_tensor_variable(np.float64(.5)),
        pt.as_tensor_variable(np.float64(.12)),t_ep,spec,pt.as_tensor_variable(omega),
        backend="pytensor",mode=mode).eval()
    assert symbolic==pytest.approx(val,abs=5e-8)


def test_population_eta_tail_publication_normalizer():
    # Independent high-resolution reference from nested conditional-scale
    # quadrature: adverse one-sided selection in a broad sensitivity population.
    n=500.;df=499.;m,s=-3.,3.
    block=prepare_studies(pd.DataFrame([dict(design="paired",n_eff=n,df=df,
                       t_intervals=((1.,np.inf),))]))["paired"]["modes"]["c_only"]
    spec=next(x for x in BIAS_SPECS if x["name"]=="one_05")
    omega=np.array([1.,1e-200]);q=11
    def params(eta):
        k=np.sqrt(4*expit(eta))
        return -np.sqrt(n)/k,np.ones_like(k)
    z,lw,_=gh_quad_nodes(q);nc,sd=params(m+s*z)
    got=publication_log_normalizer(block,0,nc,sd,lw,spec,omega,1.,
                   eta_context=(m,s,q,params))
    assert got==pytest.approx(-90.4695794263,abs=1e-6)


def test_population_eta_tail_censored_observation():
    # The same independent reference as the one-sided publication event,
    # here treating the event itself as the observed censored report.
    n=500.;df=499.
    cut=student_t.isf(.05,df)
    data=pd.DataFrame([dict(design="paired",n_eff=n,df=df,
                            t_intervals=((cut,np.inf),))])
    got=joint_loglik_np(prepare_studies(data),-1.,0.,{"paired":(-3.,3.)})
    assert got==pytest.approx(-90.4695794263,abs=1e-6)


def test_population_eta_tail_descriptive_refinement():
    # Broad sensitivity, severe adverse effect, tiny selection weight;
    # refine both beta and adaptive eta grids independently.
    data=pd.DataFrame([dict(design="paired",n_eff=500.,df=499.,d_obs=2.)])
    kw=dict(bias_kind="selection",sel_name="one_05",bias_param=np.array([1.,1e-200]))
    p={"paired":(-3.,3.)}
    got=joint_loglik_np(prepare_studies(data),-1.,0.,p,**kw)
    ref=joint_loglik_np(prepare_studies(data,Q_latent=121),-1.,0.,p,Q_h=181,**kw)
    assert got==pytest.approx(ref,abs=1e-7)
    assert got==pytest.approx(-313.3047477726764,abs=2e-6)


@pytest.mark.parametrize("mode",["c_only","d_only"])
def test_broad_adverse_eta_pytensor_adaptive_path(mode):
    pt=pytest.importorskip("pytensor.tensor")
    row=dict(design="paired",n_eff=100.,df=99.)
    if mode=="d_only":row["d_obs"]=1.2
    else:row["t_intervals"]=((10.,np.inf),)
    block=prepare_studies(pd.DataFrame([row]))["paired"]["modes"][mode]
    z,lw,_=gh_quad_nodes(7)
    ep=(-3.,3.,z,lw)
    t_ep=(pt.as_tensor_variable(np.float64(ep[0])),
          pt.as_tensor_variable(np.float64(ep[1])),z,lw)
    spec=next(s for s in BIAS_SPECS if s["name"]=="one_05")
    omega=np.array([1.,1e-200])
    val=incomplete_loglik(block,"paired",-1.,0.,ep,spec,omega,mode=mode)
    symbolic=incomplete_loglik(block,"paired",pt.as_tensor_variable(np.float64(-1.)),
        pt.as_tensor_variable(np.float64(0.)),t_ep,spec,pt.as_tensor_variable(omega),
        backend="pytensor",mode=mode).eval()
    assert symbolic==pytest.approx(val,abs=2e-6)
