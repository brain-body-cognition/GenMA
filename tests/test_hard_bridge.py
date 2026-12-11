import math
import os
import numpy as np
import pandas as pd
import pytest
if os.environ.get("GENMA_REQUIRE_HARD")=="1":
    import hard_data
else:
    hard_data=pytest.importorskip("hard_data", reason="HaRD bridge tests require the coordinated HaRD package")
from genma.hard_bridge import prepare_hard, fit_hard
from genma import fit_re_mle
from scipy.stats import ttest_rel

def _paired(tmp_path, omit_covariance=False):
    # HaRD's actual synthetic paired fixture values; no metadata imputation.
    a=np.array([12,10,13,9,11,14]); b=np.array([14,14,15,10,13,17])
    n=len(a); stat=ttest_rel(b,a); cov=float(np.cov(a,b,ddof=1)[0,1])
    w=hard_data.ResultWriter()
    w.add("sources",source_id="synthetic",source_type="data",access="private",title="Synthetic paired experiment")
    w.add("sources",source_id="manifest",source_type="manifest",access="private")
    w.add("studies",study_id="study",title="Synthetic paired experiment")
    w.add("experiments",experiment_id="exp",study_id="study",experiment_label="1",design="within-participant")
    w.add("samples",sample_id="sample",study_id="study",experiment_id="exp",n_analysed=n,unit_of_analysis="participant")
    w.add("measurements",measurement_id="measure",study_id="study",experiment_id="exp",measurement_kind="analysis_definition",name="Score",unit="point")
    w.add("contrasts",contrast_id="contrast",study_id="study",experiment_id="exp",measurement_id="measure",contrast_name="B minus A",contrast_type="contrast",orientation="B minus A")
    rid=w.result(alias="paired",measurement_id="measure",sample_id="sample",contrast_id="contrast",source_id="synthetic",source_locator="paired observations",test_method="paired_t",
        observed_direction=1,estimation_parameter="mean_difference",estimate_scale="point",
        statistics=[hard_data.statistic("t",stat.statistic,df_den=stat.df)])
    summary=w.result(alias="paired-cell-moments",measurement_id="measure",sample_id="sample",source_id="synthetic",source_locator="paired observations",result_type="condition_summary",statistics=[])
    w.add("result_links",from_result_id=rid,to_result_id=summary,relation="uses_moments")
    for i,(label,values) in enumerate([("A",a),("B",b)]):
        w.add("conditions",condition_id=label,study_id="study",experiment_id="exp",condition_label=label)
        w.add("contrast_terms",contrast_id="contrast",term_order=i,term_label=label,condition_id=label,coefficient=(-1,1)[i])
        w.add("condition_moments",moment_id="moment"+label,result_id=summary,sample_id="sample",condition_id=label,cell_order=i,
            n=n,count_unit="participant",mean=float(np.mean(values)),sd=float(np.std(values,ddof=1)),unit="point")
    if not omit_covariance:
        w.add("condition_covariances",covariance_id="cov",moment_id_a="momentA",moment_id_b="momentB",covariance_type="participant_cell",statistic_type="covariance",value=cov,n_pair=n,count_unit="participant",unit="point_squared")
    release=tmp_path/"original"
    w.release(release,release_id="synthetic-paired",archive_name="Synthetic paired experiment",revision="test",manifest_source_id="manifest")
    expected=dict(design="paired",n_eff=n,df=n-1,t=stat.statistic,
        khat=np.std(b-a,ddof=1)/math.sqrt((np.var(a,ddof=1)+np.var(b,ddof=1))/2))
    return release,rid,expected

def test_actual_likelihood_and_canonical_writeback(tmp_path):
    release,rid,expected=_paired(tmp_path)
    tables=hard_data.read_release(release)
    args=dict(same_estimand_confirmed=True,independent_studies_confirmed=True)
    got=prepare_hard(tables,[rid],**args)
    np.testing.assert_allclose(got[["n_eff","df","t","khat"]].iloc[0],list(expected.values())[1:])
    direct=fit_re_mle(pd.DataFrame([expected]))
    out=tmp_path/"synthesis"
    ids,fast,bayes=fit_hard(release,[rid],out,alias="paired-synthesis",target_description="B minus A",model_revision="test",**args)
    assert fast["mu_hat"]==pytest.approx(direct["mu_hat"],abs=2e-6)
    assert fast["tau_hat"]==pytest.approx(direct["tau_hat"],abs=2e-6)
    assert bayes is None
    read=hard_data.read_release(out)
    assert any(r["result_id"]==rid for r in read["results"].to_pylist())
    assert any(r["from_result_id"]==ids["mean"] and r["to_result_id"]==rid for r in read["result_links"].to_pylist())
    assert hard_data.selected_values(read,{"mean":{"result_id":ids["mean"],"statistic_type":"estimate"}})["mean"]==fast["mu_hat"]
    assert hard_data.file_sha256(release/"manifest.json") in [r["sha256"] for r in read["sources"].to_pylist()]
    assert any("supporting_condition_summary" in (r["selection"] or "") for r in read["derivation_inputs"].to_pylist())
    assert any(hard_data.SCHEMA_FINGERPRINT in (r["parameters"] or "") for r in read["derivations"].to_pylist())

def test_no_duplicate_or_implicit_assumptions(tmp_path):
    release,rid,_=_paired(tmp_path); t=hard_data.read_release(release)
    with pytest.raises(ValueError,match="common target"):
        prepare_hard(t,[rid],same_estimand_confirmed=False,independent_studies_confirmed=True)
    with pytest.raises(ValueError,match="distinct"):
        prepare_hard(t,[rid,rid],same_estimand_confirmed=True,independent_studies_confirmed=True)

def test_no_imputed_correlation(tmp_path):
    release,rid,_=_paired(tmp_path,omit_covariance=True); t=hard_data.read_release(release)
    with pytest.raises(ValueError,match="Need observed covariance"):
        prepare_hard(t,[rid],same_estimand_confirmed=True,independent_studies_confirmed=True)

def test_censored_and_latent_matches_production_likelihood(tmp_path):
    from genma.likelihood import prepare_studies, joint_loglik_np
    from genma.reporting import censored_intervals
    release,rid,expected=_paired(tmp_path,omit_covariance=True)
    tables=hard_data.read_release(release)
    # Actual synthetic t is deliberately coarsened to the report p<.05, positive.
    rows=[r for r in tables["result_statistics"].to_pylist() if r["result_id"]!=rid]
    rows.append(dict(statistic_id="censored",result_id=rid,**hard_data.statistic(
        "p",.05,operator="lt",df_den=expected["df"],sidedness="two-sided")))
    tables["result_statistics"]=hard_data.table("result_statistics",rows)
    args=dict(same_estimand_confirmed=True,independent_studies_confirmed=True,allow_latent_sensitivity=True)
    compiled=prepare_hard(tables,[{"alias":"paired","sample_id":"sample"}],**args)
    assert np.isnan(compiled["t"].iloc[0])
    assert np.isnan(compiled["khat"].iloc[0])
    assert compiled["t_intervals"].iloc[0]==censored_intervals("p < .05",expected["df"],sidedness="two-sided",direction=1)
    direct=pd.DataFrame([dict(design="paired",n_eff=expected["n_eff"],df=expected["df"],t=np.nan,
        khat=np.nan,report="p < .05",sidedness="two-sided",observed_direction=1)])
    params=dict(mu=.4,tau=.2,eta_params={"paired":(-1.4,.3)})
    assert joint_loglik_np(prepare_studies(compiled),**params)==pytest.approx(
        joint_loglik_np(prepare_studies(direct),**params),abs=1e-10)

def test_exact_latent_remains_a_test_not_imputed_effect(tmp_path):
    release,rid,expected=_paired(tmp_path,omit_covariance=True)
    tables=hard_data.read_release(release)
    compiled=prepare_hard(tables,[rid],same_estimand_confirmed=True,independent_studies_confirmed=True,
                         allow_latent_sensitivity=True)
    assert compiled["t"].iloc[0]==expected["t"]
    assert np.isnan(compiled["khat"].iloc[0])


def test_candidate_contract_is_explicit(tmp_path,monkeypatch):
    monkeypatch.setattr(hard_data,"SCHEMA_VERSION","0.2.0")
    with pytest.raises(ValueError,match="HaRD 0.3.0"):
        fit_hard(tmp_path/"original",[],tmp_path/"output",alias="test",target_description="test",
                model_revision="test",same_estimand_confirmed=True,independent_studies_confirmed=True)


def test_cross_study_subset_cannot_be_independent_evidence():
    from genma.hard_bridge import _check_sample_links
    samples={"parent":{"study_id":"a","parent_sample_id":None},
             "arm":{"study_id":"a","parent_sample_id":"parent"},
             "other":{"study_id":"b","parent_sample_id":None}}
    def link(a,b,relation,n=None):
        return dict(from_sample_id=a,to_sample_id=b,relation=relation,overlap_n=n)
    _check_sample_links([link("arm","parent","subset_of")],samples,set(samples))
    with pytest.raises(ValueError,match="dependence model"):
        _check_sample_links([link("other","parent","subset_of")],samples,set(samples))
    with pytest.raises(ValueError,match="dependence model"):
        _check_sample_links([link("arm","other","disjoint",2)],samples,set(samples))


def test_nonzero_null_and_wrong_covariance_scope_rejected(tmp_path):
    release,rid,_=_paired(tmp_path)
    tables=hard_data.read_release(release)
    args=dict(same_estimand_confirmed=True,independent_studies_confirmed=True)
    stats=tables["result_statistics"].to_pylist()
    stats[0]["null_value"]=1.
    bad=dict(tables,result_statistics=hard_data.table("result_statistics",stats))
    with pytest.raises(ValueError,match="Nonzero null"):
        prepare_hard(bad,[rid],**args)
    for field,value in [("count_unit","trial"),("n_pair",4),("unit","second_squared")]:
        cov=tables["condition_covariances"].to_pylist()
        cov[0][field]=value
        bad=dict(tables,condition_covariances=hard_data.table("condition_covariances",cov))
        with pytest.raises(ValueError,match="Paired covariance"):
            prepare_hard(bad,[rid],**args)

def test_known_duplicate_arm_membership_rejected():
    from genma.hard_bridge import _check_independent_arm_membership
    rows=[dict(sample_id=s,dataset_id="source",participant_id="person") for s in ("a","b")]
    with pytest.raises(ValueError,match="Independent arms share"):
        _check_independent_arm_membership([("a","b")],rows)

def test_parent_sample_overlap_considered_conservatively():
    from genma.hard_bridge import _sample_scope,_check_sample_links
    samples={"a":{"study_id":"study1","parent_sample_id":"pa"},
             "b":{"study_id":"study2","parent_sample_id":"pb"},
             "pa":{"study_id":"study1","parent_sample_id":None},
             "pb":{"study_id":"study2","parent_sample_id":None}}
    scope=_sample_scope(samples,{"a","b"})
    with pytest.raises(ValueError,match="dependence model"):
        _check_sample_links([dict(from_sample_id="pa",to_sample_id="pb",relation="overlap",overlap_n=2)],samples,scope)

def test_within_factor_supports_paired_contrast_in_mixed_experiment(tmp_path):
    release,rid,expected=_paired(tmp_path)
    tables=hard_data.read_release(release)
    exp=tables["experiments"].to_pylist()
    exp[0]["design"]="mixed"
    tables["experiments"]=hard_data.table("experiments",exp)
    factors=[dict(factor_id="spacing",study_id="study",experiment_id="exp",factor_name="Spacing",design_role="within",variable_type="categorical")]
    tables["factors"]=hard_data.table("factors",factors)
    tables["factor_levels"]=hard_data.table("factor_levels",[
        dict(level_id="la",factor_id="spacing",level_label="A"),
        dict(level_id="lb",factor_id="spacing",level_label="B")])
    tables["condition_levels"]=hard_data.table("condition_levels",[
        dict(condition_id="A",level_id="la"),dict(condition_id="B",level_id="lb")])
    args=dict(same_estimand_confirmed=True,independent_studies_confirmed=True)
    compiled=prepare_hard(tables,[rid],**args)
    assert compiled["t"].iloc[0]==expected["t"]
    factors[0]["design_role"]="between"
    tables["factors"]=hard_data.table("factors",factors)
    with pytest.raises(ValueError,match="contrasted factor design"):
        prepare_hard(tables,[rid],**args)


@pytest.mark.parametrize("manifest",["native-manifest.json","domain-manifest.json"])
def test_native_writeback_does_not_silently_drop_partitions(tmp_path,manifest):
    root=tmp_path/"native";root.mkdir();(root/manifest).write_text("{}")
    with pytest.raises(ValueError,match="summary-only release"):
        fit_hard(root,[],tmp_path/"output",alias="test",target_description="test",model_revision="test",
                same_estimand_confirmed=True,independent_studies_confirmed=True)
