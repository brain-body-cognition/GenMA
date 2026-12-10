import numpy as np
import pandas as pd
import pytest
from scipy.stats import t, nct

from genma.likelihood import prepare_studies, joint_loglik_np
from genma.power import (contrast_power, design_information, design_power,
                         required_sample_size, paired_measurement_parameters)
from genma.simulation import simulate_study, simulate_studies


@pytest.mark.parametrize("design,n,dim,neff,df", [
    ("one_sample", 20, 1, 20, 19),
    ("paired", 20, 2, 20, 19),
    ("two_group", [15, 30], 2, 10, 43),
    ("within_2x2", 30, 4, 30, 29),
    ("between_2x2", [10,20,30,40], 4, 1/(.1+.05+1/30+.025), 96),
    ("mixed_2x2", [20,30], 4, 12, 48),
])
def test_simulator_designs_and_likelihood(design,n,dim,neff,df):
    sigma=np.eye(dim)+.4*(np.ones((dim,dim))-np.eye(dim))
    row=simulate_study(np.random.default_rng(91),design,n,sigma,.3,.1,
                       return_participants=True)
    assert row["n_eff"] == pytest.approx(neff)
    assert row["df"] == df
    assert row["delta_true"] != .3
    assert row["kappa_true"] > 0
    assert np.isfinite(row["t"])
    if row["kappa_class"] != "fixed":
        assert row["d_obs"] == pytest.approx(row["t"]*row["khat"]/np.sqrt(neff))
    assert sum(len(x) for x in row["participants"]) == row["n_total"]
    blocks=prepare_studies(pd.DataFrame([row]))
    assert np.isfinite(joint_loglik_np(blocks,.3,.1))


def test_simulation_contrast_scale_and_invalid_inputs():
    sigma=np.array([[9.,3.],[3.,4.]])
    row=simulate_study(np.random.default_rng(2),"paired",30,sigma,.25)
    assert row["delta_true"] == .25
    expected=np.sqrt(np.array([-1,1])@sigma@np.array([-1,1])/6.5)
    assert row["kappa_true"] == pytest.approx(expected)
    assert np.diff(row["population_means"])[0] == pytest.approx(.25*np.sqrt(6.5))
    match=simulate_study(np.random.default_rng(2),"paired",30,sigma*100,.25)
    assert match["t"] == pytest.approx(row["t"])
    assert len(simulate_studies(np.random.default_rng(3),
        [dict(design="paired",n=10,covariance=sigma,mu_true=.25)]*3))==3
    with pytest.raises(ValueError):
        simulate_study(np.random.default_rng(2),"wrong",30,sigma,.25)
    with pytest.raises(ValueError):
        simulate_study(np.random.default_rng(2),"paired",1,sigma,.25)
    with pytest.raises(ValueError):
        simulate_study(np.random.default_rng(2),"paired",30,[[1,2],[2,1]],.25)


def test_noncentral_t_and_required_sample_size():
    neff,df=design_information("paired",25)
    nc=np.sqrt(neff)*.4/.75
    crit=t.isf(.025,df)
    assert contrast_power(.4,.75,neff,df)==pytest.approx(nct.sf(crit,df,nc)+nct.cdf(-crit,df,nc))
    assert contrast_power(0,.75,neff,df)==pytest.approx(.05)
    assert contrast_power(.4,.75,neff,df,alternative="greater") > .05
    assert contrast_power(.4,.75,neff,df,alternative="less") < .05
    assert contrast_power(-.4,.75,neff,df,alternative="less")==pytest.approx(
        contrast_power(.4,.75,neff,df,alternative="greater"))
    n=required_sample_size("paired",.4,.75,target_power=.8)
    assert design_power("paired",n,.4,.75)>=.8
    assert design_power("paired",n-1,.4,.75)<.8
    with pytest.raises(ValueError):
        required_sample_size("paired",0,.75)
    with pytest.raises(ValueError):
        required_sample_size("paired",-.4,.75,alternative="greater")
    assert np.allclose(contrast_power(np.zeros(2),.75,[10,20],[9,19]),.05)


def test_trials_and_participants_measurement_model():
    d1,k1=paired_measurement_parameters(30,100,.8,200,5)
    d2,k2=paired_measurement_parameters(30,100,.8,200,100)
    assert d2>d1 and k2<k1
    assert design_power("paired",30,d2,k2)>design_power("paired",30,d1,k1)
    assert design_power("paired",60,d2,k2)>design_power("paired",30,d2,k2)
    assert required_sample_size("paired",d2,k2)<required_sample_size("paired",d1,k1)


def test_participant_simulation_agrees_with_analytic_power():
    rng=np.random.default_rng(502)
    power=design_power("paired",20,.35,1)
    count=0
    for _ in range(1500):
        row=simulate_study(rng,"paired",20,[[1,.5],[.5,1]],.35)
        count+=row["p"] < .05
    assert count/1500 == pytest.approx(power,abs=.04)

def test_unbalanced_fixed_descriptives_match_signed_t_and_mixed_kappa_support():
    r=simulate_study(np.random.default_rng(15),"two_group",[7,36],np.diag([1.,9.]),.3)
    assert r["d_obs"]==pytest.approx(r["t"]/np.sqrt(r["n_eff"]))
    S=np.diag([1.,1.,9.,9.])
    r=simulate_study(np.random.default_rng(15),"mixed_2x2",[5,90],S,.3)
    assert 0<r["khat"]<=2.
    b=prepare_studies(pd.DataFrame([r]))
    assert np.isfinite(joint_loglik_np(b,.3,.1))

def test_extreme_nct_power():
    assert contrast_power(.5,1e-120,30,29)==pytest.approx(1)
    assert contrast_power(-.5,1e-120,30,29,alternative="greater")==pytest.approx(0)
