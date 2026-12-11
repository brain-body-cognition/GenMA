"""Direct canonical HaRD input/output for the current one-df experimental likelihood."""
from __future__ import annotations

import math
from pathlib import Path
import pandas as pd
import numpy as np
from .likelihood import fit_re_mle, EMPIRICAL_KAPPA_PRIORS
from .reporting import censored_intervals

TARGET = "population marginal outcome RMS SD"
HARD_SCHEMA_VERSION = "0.3.0"
HARD_SCHEMA_FINGERPRINT = "a823ed8b01695088cd3f03be161bb2f81ff4bdb909647b49516d116f06610679"
KINDS = {"paired_t": "paired", "pooled_t": "two_group"}

def _one(rows, label):
    if len(rows) != 1:
        raise ValueError(f"{label}: expected one record, found {len(rows)}")
    return rows[0]

def _index(tables, name, key):
    return {r[key]: r for r in tables[name].to_pylist()}

def select_hard_results(tables, selectors):
    """Resolve explicit result IDs or uniquely qualified HaRD result aliases."""
    rows=tables["results"].to_pylist()
    ids=[]
    for selector in selectors:
        if isinstance(selector,str):
            selector={"result_id":selector}
        if "result_id" in selector:
            if len(selector)!=1:
                raise ValueError("Select a result ID or qualified alias, not both")
            matches=[r for r in rows if r["result_id"]==selector["result_id"]]
        elif "alias" in selector:
            scope=("sample_id","measurement_id","contrast_id","run_id")
            if set(selector)-{"alias",*scope}:
                raise ValueError("Unsupported result selector fields")
            matches=[r for r in rows if r["result_alias"]==selector["alias"]
                     and all(r.get(k)==selector[k] for k in scope if k in selector)]
        else:
            raise ValueError("Explicit result ID or qualified alias required")
        ids.append(_one(matches,"HaRD result selection")["result_id"])
    if not ids or len(ids)!=len(set(ids)): raise ValueError("Select distinct result IDs")
    return ids


def _test_observation(q, r):
    """Use the original signed test, or a typed report bound, never both as independent data."""
    if any(z.get("null_value") not in (None,0.) for z in q):
        raise ValueError("Nonzero null hypotheses require a different observation model")
    signed=[z for z in q if z["statistic_type"]=="t" and z["operator"]=="eq"]
    if signed:
        t=_one(signed,"signed t")
        if t["value"] is None or t["df_den"] is None:
            raise ValueError("Exact signed t and denominator df required")
        if r["observed_direction"] not in (None,int(np.sign(t["value"]))):
            raise ValueError("Reported signed t disagrees with direction")
        return float(t["df_den"]),dict(t=float(t["value"]))
    inequalities={"lt":"<","le":"<=","gt":">","ge":">=", "<":"<","<=":"<=",">":">",">=":">="}
    bounded=[z for z in q if z["statistic_type"] in ("t","p") and z["operator"] in inequalities]
    z=_one(bounded,"signed t or one typed t/p bound")
    if z["df_den"] is None or z["value"] is None:
        raise ValueError("Censored report requires known denominator df and threshold")
    df=float(z["df_den"])
    sign=r["observed_direction"] if r["observed_direction"] in (-1,1) else None
    iv=censored_intervals(f'{z["statistic_type"]} {inequalities[z["operator"]]} {z["value"]}',df,
                           sidedness=z["sidedness"],direction=sign)
    return df,dict(t=np.nan,t_intervals=iv)


def _check_contrast_design(tables,terms,experiment,design):
    """Use the contrasted factors, not an unrelated between/within label for a whole experiment."""
    expected="within" if design=="paired" else "between"
    whole=experiment["design"]
    if whole in ("within-participant","between-participant") and whole!=expected+"-participant":
        raise ValueError("Original test and experiment design disagree")
    levels=_index(tables,"factor_levels","level_id")
    factors=_index(tables,"factors","factor_id")
    cells=[]
    for term in terms:
        cell={}
        for relation in tables["condition_levels"].to_pylist():
            if relation["condition_id"]==term["condition_id"]:
                level=levels[relation["level_id"]]
                cell[level["factor_id"]]=level["level_id"]
        cells.append(cell)
    if cells[0] or cells[1]:
        if set(cells[0])!=set(cells[1]):
            raise ValueError("Contrast conditions have inconsistent factor definitions")
        differing=[f for f in cells[0] if cells[0][f]!=cells[1][f]]
        if differing and any(factors[f]["design_role"]!=expected for f in differing):
            raise ValueError("Original test and contrasted factor design disagree")
        if differing:
            return
    if whole!=expected+"-participant":
        raise ValueError("Need experimental or contrast-factor design evidence")

def prepare_hard(tables, result_ids, *, same_estimand_confirmed, independent_studies_confirmed, allow_latent_sensitivity=False):
    """Compile transient model arrays from explicit selected HaRD results.

    Supports signed or censored t/p evidence from paired and pooled two-group tests.
    Missing paired sensitivity can be integrated by the GenMA model when explicitly
    requested; observed covariance or difference SE is used wherever supported.
    """
    if not same_estimand_confirmed or not independent_studies_confirmed:
        raise ValueError("Recipe must explicitly establish common target and independent studies")
    result_ids=select_hard_results(tables,result_ids)
    selected = set(result_ids)
    results = _index(tables, "results", "result_id")
    samples = _index(tables, "samples", "sample_id")
    experiments = _index(tables, "experiments", "experiment_id")
    contrasts = _index(tables, "contrasts", "contrast_id")
    stats = tables["result_statistics"].to_pylist()
    terms = tables["contrast_terms"].to_pylist()
    moments = tables["condition_moments"].to_pylist()
    covs = tables["condition_covariances"].to_pylist()
    for link in tables["result_links"].to_pylist():
        if {link["from_result_id"],link["to_result_id"]} <= selected:
            raise ValueError("Selected results are linked; cannot assume independent")
    used_studies, used_samples, rows = set(), set(), []
    independent_arms=[]
    for rid in result_ids:
        r = results[rid]; sample = samples[r["sample_id"]]
        study_id = sample["study_id"]
        if study_id in used_studies:
            raise ValueError("More than one result from same study; joint model needed")
        used_studies.add(study_id); used_samples.add(sample["sample_id"])
        design = KINDS.get(r["test_method"])
        if design is None:
            raise ValueError("Unsupported original test (requires explicit paired or pooled two-sample t-test)")
        experiment = experiments[sample["experiment_id"]]
        if sample["unit_of_analysis"] != "participant":
            raise ValueError("Only participant-level tests supported")
        c=contrasts[r["contrast_id"]]
        if not c["orientation"]: raise ValueError("Missing signed contrast orientation")
        ct=sorted([t for t in terms if t["contrast_id"] == c["contrast_id"]],key=lambda t:t["term_order"])
        if len(ct)!=2 or sorted(t["coefficient"] for t in ct)!=[-1.,1.]:
            raise ValueError("Only two-cell signed mean differences supported")
        if c["study_id"]!=study_id or c["experiment_id"]!=sample["experiment_id"] or c["measurement_id"]!=r["measurement_id"]:
            raise ValueError("Contrast, experimental sample and measurement disagree")
        _check_contrast_design(tables,ct,experiment,design)
        q = [x for x in stats if x["result_id"] == rid]
        df,observation=_test_observation(q,r)
        moment_ids={rid} | {l["to_result_id"] for l in tables["result_links"].to_pylist() if l["from_result_id"] == rid and l["relation"] == "uses_moments"}
        matches=[[m for m in moments if m["result_id"] in moment_ids and m["condition_id"]==term["condition_id"]] for term in ct]
        if any(len(m)>1 for m in matches):
            raise ValueError("Ambiguous cell moments")
        ms=[m[0] for m in matches if m]
        if design=="paired" and not ms and allow_latent_sensitivity:
            n=sample["n_analysed"]
            if n is None or df!=n-1: raise ValueError("Complete paired sample and matching df required")
            rows.append(dict(design=design,n_eff=n,df=df,khat=np.nan,**observation))
            continue
        if len(ms)!=2:
            raise ValueError("Actual cell counts required")
        n_a,n_b=[m["n"] for m in ms]
        if not n_a or not n_b or any(m["count_unit"]!="participant" for m in ms):
            raise ValueError("Actual participant counts required")
        used_samples.update(m["sample_id"] for m in ms)
        if design == "two_group":
            if ms[0]["sample_id"] == ms[1]["sample_id"] or df != n_a+n_b-2 or sample["n_analysed"] != n_a+n_b:
                raise ValueError("Pooled test requires actual disjoint arms and matching df/count")
            if any(samples[m["sample_id"]]["parent_sample_id"] != sample["sample_id"] for m in ms):
                raise ValueError("Arm scope must be documented in sample hierarchy")
            independent_arms.append((ms[0]["sample_id"],ms[1]["sample_id"]))
            neff=n_a*n_b/(n_a+n_b); khat=np.nan
        else:
            if n_a!=n_b or df!=n_a-1 or sample["n_analysed"] != n_a or any(m["sample_id"] != sample["sample_id"] for m in ms):
                raise ValueError("Complete pairs and matching df required")
            neff=n_a
            sa,sb=[m["sd"] for m in ms]
            if sa is None or sb is None:
                if not allow_latent_sensitivity: raise ValueError("Measured marginal SDs required")
                rows.append(dict(design=design,n_eff=neff,df=df,khat=np.nan,**observation)); continue
            if min(sa,sb)<=0: raise ValueError("Invalid observed marginal SD")
            ref=math.sqrt((sa*sa+sb*sb)/2)
            cm=[z for z in covs if {z["moment_id_a"],z["moment_id_b"]}=={m["moment_id"] for m in ms}
                  and z["covariance_type"]=="participant_cell"]
            if any(m["unit"] is None for m in ms) or ms[0]["unit"]!=ms[1]["unit"]:
                raise ValueError("Common observed measurement units required")
            if cm:
                z=_one(cm,"paired covariance")
                if z["count_unit"]!="participant" or z["n_pair"]!=n_a:
                    raise ValueError("Paired covariance count must match the participant pairs")
                if z["statistic_type"]=="correlation" and z["unit"] not in (None,"1","dimensionless"):
                    raise ValueError("Paired correlation must be dimensionless")
                if z["statistic_type"]=="covariance" and z["unit"]!=ms[0]["unit"]+"_squared":
                    raise ValueError("Paired covariance must use the marginal outcome unit squared")
                cv=z["value"]*sa*sb if z["statistic_type"]=="correlation" else z["value"] if z["statistic_type"]=="covariance" else None
                if cv is None or not math.isfinite(cv) or abs(cv)>sa*sb+1e-10: raise ValueError("Invalid paired covariance")
                sd=math.sqrt(max(0,sa*sa+sb*sb-2*cv))
            else:
                se=[x for x in q if x["statistic_type"]=="se" and x["operator"]=="eq"]
                # Only the source SE of the same raw-unit difference, not a model SE.
                if len(se)!=1 or r["estimation_parameter"]!="mean_difference" or se[0]["unit"]!=ms[0]["unit"] or ms[0]["unit"]!=ms[1]["unit"]:
                    if not allow_latent_sensitivity:
                        raise ValueError("Need observed covariance or actual paired-difference SE, not imputed r")
                    rows.append(dict(design=design,n_eff=neff,df=df,khat=np.nan,**observation)); continue
                if se[0]["value"] is None or not math.isfinite(se[0]["value"]) or se[0]["value"]<=0:
                    raise ValueError("Invalid observed paired-difference SE")
                sd=se[0]["value"]*math.sqrt(neff)
            khat=sd/ref
            if not 0<khat<2: raise ValueError("Invalid observed paired error/reference SD")
        rows.append(dict(design=design,n_eff=neff,df=df,khat=khat,**observation))
    # Ancestor-sample overlap is relevant even when the chosen rows identify subgroups.
    used_samples=_sample_scope(samples,used_samples)
    member_rows=tables["sample_members"].to_pylist()
    _check_independent_arm_membership(independent_arms,member_rows)
    # A shared participant record is direct evidence against independence.
    memberships={}
    for member in member_rows:
        if member["sample_id"] in used_samples:
            key=(member["dataset_id"],member["participant_id"])
            member_study=samples[member["sample_id"]]["study_id"]
            if key in memberships and memberships[key]!=member_study:
                raise ValueError("Selected studies share participant membership")
            memberships[key]=member_study
    selected_statistics={q["statistic_id"] for q in stats if q["result_id"] in selected}
    for r in tables["result_covariances"].to_pylist():
        if {r["statistic_id_a"],r["statistic_id_b"]} <= selected_statistics:
            raise ValueError("Known sampling covariance between selected estimates requires joint model")
    _check_sample_links(tables["sample_links"].to_pylist(),samples,used_samples)
    return pd.DataFrame(rows)

def _sample_scope(samples,selected):
    """Include parent sample identities for conservative overlap detection."""
    scope=set(selected)
    for sid in selected:
        seen={sid}
        parent=samples[sid]["parent_sample_id"]
        while parent is not None:
            if parent in seen:
                raise ValueError("Cyclic sample hierarchy")
            seen.add(parent); scope.add(parent)
            parent=samples[parent]["parent_sample_id"]
    return scope

def _check_independent_arm_membership(arms,members):
    by_sample={}
    for row in members:
        by_sample.setdefault(row["sample_id"],set()).add((row["dataset_id"],row["participant_id"]))
    for a,b in arms:
        if by_sample.get(a,set()) & by_sample.get(b,set()):
            raise ValueError("Independent arms share participant membership")

def _check_sample_links(links,samples,used_samples):
    for link in links:
        a,b=link["from_sample_id"],link["to_sample_id"]
        if not {a,b} <= used_samples:
            continue
        relation=link["relation"]
        if relation=="disjoint" and link["overlap_n"] in (None,0):
            continue
        # A selected pooled test includes its parent sample and its two disjoint
        # arms. Their documented parent-child membership is not a second study.
        if (relation=="subset_of" and samples[a]["study_id"]==samples[b]["study_id"]
            and (samples[a]["parent_sample_id"]==b or samples[b]["parent_sample_id"]==a)):
            continue
        raise ValueError("Selected sample relation requires dependence model")

def _fit_unadjusted(frame, *, draws, chains, seed, sensitivity_prior):
    """The production ensemble's unadjusted random-effects member, fitted alone."""
    from .smc import (pm, MU_SD, TAU_SD, EMPIRICAL_KAPPA_PRIORS, BIAS_SPECS,
                      prepare_studies, build_exact_loglik_op, _sample_exact_smc)
    blocks=prepare_studies(frame)
    with pm.Model():
        mu=pm.Normal("mu",mu=0.,sigma=MU_SD)
        tau=pm.HalfNormal("tau",sigma=TAU_SD)
        eta={}
        if "paired" in blocks:
            prior=EMPIRICAL_KAPPA_PRIORS[sensitivity_prior]
            eta["paired"]=(pm.Normal("m_eta_paired",mu=prior["m_mean"],sigma=prior["m_sd"]),
                            pm.HalfNormal("s_eta_paired",sigma=prior["s_scale"]))
        spec=next(b for b in BIAS_SPECS if b["kind"]=="none")
        pm.Potential("lik",build_exact_loglik_op(blocks,mu,tau,eta,spec))
        idata=_sample_exact_smc("numpy",draws=draws,chains=chains,cores=1,random_seed=seed,progressbar=False)
    out={}
    for name in ("mu","tau"):
        arr=idata.posterior[name].values
        out[name+"_mean"]=float(np.mean(arr))
        out[name+"_lower"],out[name+"_upper"]=map(float,np.quantile(arr,[.025,.975]))
        out[name+"_chain_means"]=list(map(float,arr.mean(axis=1)))
    return out


def fit_hard(input_release, result_ids, output_release, *, alias, target_description,
            same_estimand_confirmed, independent_studies_confirmed, model_revision,
            bayesian=False, draws=500, chains=2, seed=20261211,
            allow_latent_sensitivity=False, sensitivity_prior="broad_paired"):
    """Fit the production GenMA likelihood and write a new summary-only HaRD release."""
    import hard_data
    if (getattr(hard_data,"SCHEMA_VERSION",None),getattr(hard_data,"SCHEMA_FINGERPRINT",None)) != (HARD_SCHEMA_VERSION,HARD_SCHEMA_FINGERPRINT):
        raise ValueError("GenMA requires the HaRD 0.3.0 evidence contract")
    input_release=Path(input_release)
    if any((input_release/name).exists() for name in ("native-manifest.json","domain-manifest.json")):
        raise ValueError("fit_hard requires a summary-only release; prepare_hard can inspect canonical results in a native archive, but writeback needs an explicit summary export or native derivative-bundle workflow")
    tables=hard_data.read_release(input_release)
    result_ids=select_hard_results(tables,result_ids)
    frame=prepare_hard(tables,result_ids,same_estimand_confirmed=same_estimand_confirmed,
                      independent_studies_confirmed=independent_studies_confirmed,allow_latent_sensitivity=allow_latent_sensitivity)
    if sensitivity_prior not in ("broad_paired","rt_paired","accuracy_paired"):
        raise ValueError("Choose a supported paired sensitivity prior")
    priors={"paired":sensitivity_prior,"within_2x2":"broad_2x2"}
    fast=fit_re_mle(frame,prior_map=priors)
    if not fast["converged"]: raise RuntimeError("GenMA fast fit failed: "+fast["message"])
    bayes=None
    if bayesian == "ensemble":
        from .smc import fit_contrast_robma
        bayes=fit_contrast_robma(frame,draws=draws,chains=chains,seed=seed,retain_draws=False,prior_map=priors)
    elif bayesian in (True,"unadjusted"):
        bayes=_fit_unadjusted(frame,draws=draws,chains=chains,seed=seed,sensitivity_prior=sensitivity_prior)
    elif bayesian is not False:
        raise ValueError("Bayesian model must be unadjusted or ensemble")
    rows={name: tab.to_pylist() for name,tab in tables.items() if name not in ("releases","release_coverage")}
    w=hard_data.ResultWriter(rows)
    parent=tables["releases"].to_pylist()[0]
    digest=hard_data.file_sha256(input_release/"manifest.json")
    recipe={"input_release_id":parent["release_id"],"input_manifest_sha256":digest,
            "result_ids":list(result_ids),"target":TARGET,"scientific_target":target_description,
            "hard_data_schema_version":hard_data.SCHEMA_VERSION,"hard_data_schema_fingerprint":hard_data.SCHEMA_FINGERPRINT,
            "hard_data_package_version":hard_data.__version__,
            "independent_studies_confirmed":True,"same_estimand_confirmed":True,
            "allow_latent_sensitivity":allow_latent_sensitivity,"sensitivity_prior":sensitivity_prior,
            "paired_measured":fast["n_paired_kappa_measured"],"paired_latent":fast["n_paired_kappa_latent"],
            "censored_reports":int(frame["t"].isna().sum()),
            "fast_fit":"penalised ML; no publication adjustment","bayesian":bayesian,
            "seed":seed if bayesian else None,"draws":draws if bayesian else None,
            "chains":chains if bayesian else None,"model_revision":model_revision}
    scope=hard_data.stable_id("genma",hard_data.canonical_json(recipe),alias)
    if any(s["study_id"]==scope for s in rows["studies"]): raise ValueError("Result already present")
    source=scope+":input"; code=scope+":code"; manifest=scope+":manifest"; did=scope+":fit"
    w.add("sources",source_id=source,source_type="manifest",access="private",revision=parent["revision"],sha256=digest,local_ref="manifest.json",title=parent["archive_name"])
    w.add("sources",source_id=code,source_type="code",access="private",revision=model_revision,local_ref="src/genma/hard_bridge.py")
    w.add("sources",source_id=manifest,source_type="manifest",access="private",revision=model_revision)
    w.add("studies",study_id=scope,title=target_description)
    w.add("experiments",experiment_id=scope+":synthesis",study_id=scope,experiment_label="Synthesis",design="meta-analysis")
    w.add("samples",sample_id=scope+":sample",study_id=scope,experiment_id=scope+":synthesis",n_analysed=len(frame),unit_of_analysis="study")
    w.add("measurements",measurement_id=scope+":measurement",study_id=scope,experiment_id=scope+":synthesis",measurement_kind="analysis_definition",name=target_description,unit="outcome_sd")
    w.add("contrasts",contrast_id=scope+":contrast",study_id=scope,experiment_id=scope+":synthesis",measurement_id=scope+":measurement",contrast_name=target_description,contrast_type="contrast",reference_scale=TARGET)
    w.add("derivations",derivation_id=did,activity_type="derived",code_source_id=code,software="GenMA",software_version=model_revision,parameters=hard_data.canonical_json(recipe))
    for rid in result_ids:
        w.add("derivation_inputs",input_id=hard_data.stable_id("input",did,rid),derivation_id=did,source_id=source,
              entity_table="results",entity_key=hard_data.canonical_json({"result_id":rid}),locator="tables/results.parquet",
              selection=hard_data.canonical_json({"result_id":rid}))
    # These support the selected test; they are not additional study observations.
    support=sorted({l["to_result_id"] for l in rows["result_links"]
                    if l["from_result_id"] in result_ids and l["relation"]=="uses_moments"})
    for rid in support:
        w.add("derivation_inputs",input_id=hard_data.stable_id("support",did,rid),derivation_id=did,source_id=source,
              entity_table="results",entity_key=hard_data.canonical_json({"result_id":rid}),locator="tables/results.parquet",
              selection=hard_data.canonical_json({"result_id":rid,"role":"supporting_condition_summary"}))
    def add(name,parameter,method,estimate,interval=None):
        qs=[hard_data.statistic("estimate",estimate,unit="outcome_sd"),hard_data.statistic("n",len(frame),count_unit="study")]
        if interval is not None:
            qs.append(hard_data.statistic("credible_interval",lower=interval[0],upper=interval[1],interval_level=.95,interval_type="credible",unit="outcome_sd"))
        rid=w.result(alias=alias+":"+name,measurement_id=scope+":measurement",sample_id=scope+":sample",contrast_id=scope+":contrast",derivation_id=did,
            estimation_parameter=parameter,estimate_scale="outcome_sd",standardization=TARGET,model_description=method,statistics=qs)
        for input_id in result_ids:
            w.add("result_links",from_result_id=rid,to_result_id=input_id,relation="synthesizes")
        return rid
    ids={"mean":add("fast_mean","population_mean","GenMA penalised ML, unadjusted",fast["mu_hat"]),
         "heterogeneity":add("fast_tau","between_study_sd","GenMA penalised ML, unadjusted",fast["tau_hat"])}
    if bayes is not None:
        if bayesian == "ensemble":
            ids["bayesian_mean"]=add("bayesian_mean","population_mean","GenMA 36-model Bayesian ensemble",bayes["mu_mean"],[bayes["mu_lower"],bayes["mu_upper"]])
            ids["bayesian_unadjusted"]=add("bayesian_unadjusted","population_mean","GenMA Bayesian random effects, unadjusted",bayes["re_mu_mean"],[bayes["re_mu_lower"],bayes["re_mu_upper"]])
        else:
            ids["bayesian_mean"]=add("bayesian_mean","population_mean","GenMA Bayesian random effects, unadjusted",bayes["mu_mean"],[bayes["mu_lower"],bayes["mu_upper"]])
            ids["bayesian_tau"]=add("bayesian_tau","between_study_sd","GenMA Bayesian random effects, unadjusted",bayes["tau_mean"],[bayes["tau_lower"],bayes["tau_upper"]])
    output=w.release(output_release,release_id=scope,archive_name=parent["archive_name"]+"; "+alias,revision=model_revision,manifest_source_id=manifest)
    hard_data.read_release(output)
    return ids,fast,bayes
