import numpy as np
import pandas as pd
import pytest
from scipy.integrate import quad
from scipy.stats import nct, t
from genma import censored_intervals, prepare_studies, joint_loglik_np
from genma.likelihood import BIAS_SPECS

def test_parse_reporting():
    c = t.isf(.025, 19)
    assert censored_intervals("p < .05", 19, sidedness="two-sided") == ((-np.inf,-c),(c,np.inf))
    assert censored_intervals("p < .05", 19, sidedness="two-sided",direction=-1) == ((-np.inf,-c),)
    assert censored_intervals("F < 1", 19) == ((-1.,1.),)
    assert censored_intervals("ns",19,alpha=.05,sidedness="greater") == ((-np.inf,t.isf(.05,19)),)
    assert censored_intervals("t < -1",19) == ((-np.inf,-1.),)
    with pytest.raises(ValueError): censored_intervals("ns",19)
    with pytest.raises(ValueError): censored_intervals("p < .05",19)
    with pytest.raises(ValueError): censored_intervals("p < .05",19,sidedness="greater",direction=-1)

def row(design, **kw):
    return {"design":design,"n_eff":20.,"df":19.,**kw}

@pytest.mark.parametrize("design", ["one_sample","paired","within_2x2"])
@pytest.mark.parametrize("kind", ["none","two_05_10","one_025_05"])
def test_censored_partitions(design,kind):
    kw = {} if kind=="none" else dict(bias_kind="selection",bias_param=np.array([1.,.35,.1]),sel_name=kind,direction=-1)
    e={"paired":(-1.5,.25),"within_2x2":(-2.6,.4)}
    parts=[((-np.inf,-2),), ((-2,1),), ((1,np.inf),)]
    probs=[np.exp(joint_loglik_np(prepare_studies(pd.DataFrame([row(design,t_intervals=p)])),
                                 .4,.2,e,**kw)) for p in parts]
    assert sum(probs)==pytest.approx(1.,abs=1e-8)
    if design=="one_sample" and kind=="none":
        sig=np.sqrt(1+20*.2**2); nc=np.sqrt(20)*.4
        expected=nct.cdf(1/sig,19,nc/sig)-nct.cdf(-2/sig,19,nc/sig)
        assert probs[1]==pytest.approx(expected,abs=1e-7)

def test_censored_khat_matches_integral_of_selected_joint_density():
    e={"paired":(-1.5,.25)}
    kw=dict(bias_kind="selection",bias_param=np.array([1.,.35,.1]),sel_name="two_05_10")
    cb=prepare_studies(pd.DataFrame([row("paired",khat=.8,t_intervals=((-1.,1.),))]))
    jb=prepare_studies(pd.DataFrame([row("paired",khat=.8,t=0.)]))
    mb=jb["paired"]["modes"]["tk"]
    def density(tval):
        mb["t"][0]=tval
        return np.exp(joint_loglik_np(jb,.4,.2,e,**kw))
    assert np.exp(joint_loglik_np(cb,.4,.2,e,**kw))==pytest.approx(
        quad(density,-1.,1.)[0],rel=1e-7)

@pytest.mark.parametrize("design", ["one_sample","paired","within_2x2"])
def test_selected_d_only_integrates_to_one(design):
    e={"paired":(-1.5,.2),"within_2x2":(-2.6,.3)}
    kw=dict(bias_kind="selection",bias_param=np.array([1.,.35,.1]),sel_name="two_05_10")
    b=prepare_studies(pd.DataFrame([row(design,d_obs=.2)]))
    mb=b["fixed"]["other_modes"]["d_only"] if design=="one_sample" else b[design]["modes"]["d_only"]
    def density(dv):
        mb["d_obs"][0]=dv
        return np.exp(joint_loglik_np(b,.3,.2,e,**kw))
    points=None
    if design=="one_sample":
        points=sorted(np.r_[-t.isf(.025,19),-t.isf(.05,19),t.isf(.05,19),t.isf(.025,19)]/np.sqrt(20))
    assert quad(density,-8.,8.,epsabs=2e-5,limit=200,points=points)[0]==pytest.approx(1,abs=1e-4)

def test_fixed_d_only_equals_exact_t_with_jacobian():
    e={}
    kw=dict(bias_kind="selection",bias_param=np.array([1.,.35,.1]),sel_name="two_05_10")
    d=.3
    b=prepare_studies(pd.DataFrame([row("one_sample",d_obs=d)]))
    t_b=prepare_studies(pd.DataFrame([row("one_sample",t=d*np.sqrt(20))]))
    assert joint_loglik_np(b,.4,.2,e,**kw)==pytest.approx(
        joint_loglik_np(t_b,.4,.2,e,**kw)+np.log(np.sqrt(20)),abs=1e-10)

def test_mixed_modes_no_silent_row_dropping_and_pytensor_agrees():
    pt=pytest.importorskip("pytensor.tensor")
    pytest.importorskip("pymc")
    from genma.smc import build_exact_loglik_pt
    rows=[row("one_sample", d_obs=.15),row("one_sample",t=1.5),
          row("paired",report="ns",alpha=.05,sidedness="two-sided",khat=.65),
          row("paired",d_obs=-.2),row("paired",t=1.2),
          row("within_2x2",report="F < 1")]
    b=prepare_studies(pd.DataFrame(rows),Q_fixed=35,Q_latent=25)
    ep={"paired":(-1.5,.25),"within_2x2":(-2.6,.4)}
    ep_t={k:tuple(pt.as_tensor_variable(np.float64(x)) for x in v) for k,v in ep.items()}
    for name in ["none","two_05_10","one_025_05","pet","peese"]:
        spec=next(x for x in BIAS_SPECS if x["name"]==name)
        kind="selection" if spec["kind"] in ("one","two") else spec["kind"]
        bv=np.array([1.,.35,.1]) if kind=="selection" else .3
        npv=joint_loglik_np(b,.4,.2,ep,bias_kind=kind,bias_param=bv,sel_name=name,direction=-1,Q_h=7)
        actual=build_exact_loglik_pt(b,pt.as_tensor_variable(.4),pt.as_tensor_variable(.2),ep_t,spec,
                                        pt.as_tensor_variable(bv),direction=-1,Q_h=7).eval()
        assert actual==pytest.approx(npv,abs=1e-9)
        singles=sum(joint_loglik_np(prepare_studies(pd.DataFrame([r]),Q_fixed=35,Q_latent=25),
                     .4,.2,ep,bias_kind=kind,bias_param=bv,sel_name=name,direction=-1,Q_h=7) for r in rows)
        assert npv==pytest.approx(singles,abs=1e-10)

def test_validation_rejects_bad_rows():
    for bad in [row("not_a_design",t=1),row("paired"),row("paired",t=1,khat=3),row("paired",report="ns"),
                row("paired",t=1,t_intervals=((0.,2.),)),row("paired",t_intervals=((0,2),(1,3)))]:
        with pytest.raises(ValueError):
            prepare_studies(pd.DataFrame([bad]))

@pytest.mark.parametrize("design",["one_sample","paired"])
def test_publication_and_reporting_are_separate_processes(design):
    # Two complementary reporting mechanisms given the latent significance.
    # Summing observation masses over both report forms yields exactly one,
    # conditional on publication, rather than normalizing each report form.
    e={"paired":(-1.5,.2)}
    kw=dict(bias_kind="selection",bias_param=np.array([1.,.2]),sel_name="two_05")
    for interval in [((-np.inf,np.inf),)]:
        probabilities=[]
        for sig,ns in [(.8,.25),(.2,.75)]:
            r=row(design,t_intervals=interval,report_prob_sig=sig,report_prob_ns=ns,
                  report_alpha=.05,report_sidedness="two-sided")
            probabilities.append(np.exp(joint_loglik_np(prepare_studies(pd.DataFrame([r])),
                                                        .4,.1,e,**kw)))
        assert sum(probabilities)==pytest.approx(1,abs=1e-9)
        assert probabilities[0] != pytest.approx(.5)

def test_exact_and_censored_reporting_factor_matches_integration():
    e={"paired":(-1.5,.2)}
    kw=dict(bias_kind="selection",bias_param=np.array([1.,.2]),sel_name="two_05")
    shared=dict(report_prob_sig=.8,report_prob_ns=.25,report_alpha=.05,report_sidedness="two-sided")
    rb=prepare_studies(pd.DataFrame([row("paired",t_intervals=((-1.,1.),),**shared)]))
    j=prepare_studies(pd.DataFrame([row("paired",t=0.,**shared)]));mb=j["paired"]["modes"]["t_only"]
    def dens(x):
        mb["t"][0]=x
        return np.exp(joint_loglik_np(j,.4,.1,e,**kw))
    assert np.exp(joint_loglik_np(rb,.4,.1,e,**kw))==pytest.approx(quad(dens,-1,1)[0],rel=1e-9)

def test_descriptive_reporting_probability_partitions_density():
    e={"paired":(-1.5,.2)}
    kw=dict(bias_kind="selection",bias_param=np.array([1.,.2]),sel_name="two_05")
    common=dict(report_alpha=.05,report_sidedness="two-sided",d_obs=.35)
    bs=[prepare_studies(pd.DataFrame([row("paired",report_prob_sig=s,report_prob_ns=n,**common)]))
        for s,n in [(.8,.25),(.2,.75)]]
    b0=prepare_studies(pd.DataFrame([row("paired",d_obs=.35)]))
    target=np.exp(joint_loglik_np(b0,.4,.1,e,**kw))
    assert sum(np.exp(joint_loglik_np(x,.4,.1,e,**kw)) for x in bs)==pytest.approx(target,rel=1e-7)
    pm=pytest.importorskip("pymc"); import pytensor.tensor as pt
    from genma.smc import build_exact_loglik_pt
    spec=next(x for x in BIAS_SPECS if x["name"]=="two_05")
    r=build_exact_loglik_pt(bs[0],pt.as_tensor_variable(.4),pt.as_tensor_variable(.1),
         {"paired":tuple(pt.as_tensor_variable(x) for x in e["paired"])},spec,
         pt.as_tensor_variable(kw["bias_param"])).eval()
    assert r==pytest.approx(joint_loglik_np(bs[0],.4,.1,e,**kw),abs=1e-8)

@pytest.mark.parametrize("df",[5,19,1000])
def test_adaptive_chi_quadrature_matches_scaled_nct_over_df(df):
    n=df+1.; mu=.08; tau=.05
    sig=np.sqrt(1+n*tau**2); nc=np.sqrt(n)*mu
    for v in [-.4,1.5,4]:
        b=prepare_studies(pd.DataFrame([{"design":"one_sample","n_eff":n,"df":df,"t":v}]))
        expected=nct.logpdf(v/sig,df,nc/sig)-np.log(sig)
        assert joint_loglik_np(b,mu,tau)==pytest.approx(expected,abs=3e-7)

def test_nullable_metadata_is_treated_as_missing():
    r=row("paired",t=1.2,report=pd.NA,t_intervals=pd.NA,
          report_prob_sig=pd.NA,report_prob_ns=pd.NA,report_alpha=pd.NA,report_sidedness=pd.NA)
    b=prepare_studies(pd.DataFrame([r]))
    assert np.isfinite(joint_loglik_np(b,.3,.1))
