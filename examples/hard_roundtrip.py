"""Build canonical HaRD evidence from the actual MetaLab source and run GenMA."""
from pathlib import Path
import argparse
import json
import math
import pandas as pd
import numpy as np
import hard_data
from genma.hard_bridge import fit_hard

def _context(w, key, title, design, unit, n):
    study=key+":study"; exp=key+":experiment"; sample=key+":sample"; measure=key+":measurement"
    w.add("studies",study_id=study,title=title)
    w.add("experiments",experiment_id=exp,study_id=study,experiment_label="Selected experiment",design=design)
    w.add("samples",sample_id=sample,study_id=study,experiment_id=exp,n_analysed=n,unit_of_analysis="participant")
    w.add("measurements",measurement_id=measure,measurement_kind="analysis_definition",study_id=study,experiment_id=exp,name="Preference response",unit=unit)
    cid=key+":contrast"
    w.add("contrasts",contrast_id=cid,study_id=study,experiment_id=exp,measurement_id=measure,
          contrast_name="Infant-directed versus adult-directed speech",orientation="positive = infant-directed preference",contrast_type="contrast")
    return study,exp,sample,measure,cid

def build_metalab(source, out):
    source=Path(source); frame=pd.read_csv(source)
    digest=hard_data.file_sha256(source)
    if digest!="72e9147879dc32a13201e0d2a191a3ff4db0b57d29ee37280321176e948780c5":
        raise ValueError("This worked example expects the exact frozen MetaLab source blob")
    w=hard_data.ResultWriter(); sid="metalab:source"; manifest="metalab:manifest"; code="metalab:adapter"
    w.add("sources",source_id=sid,source_type="data",access="private",sha256=digest,revision="f4c34504f805220355445a379db3a3926abaacad",
          url="https://api.github.com/repos/langcog/metalab/git/blobs/f4c34504f805220355445a379db3a3926abaacad",
          title="MetaPubBias copy of MetaLab infant directed speech data",local_ref=source.name)
    w.add("sources",source_id=manifest,source_type="manifest",access="private",revision="example-1")
    w.add("sources",source_id=code,source_type="code",access="private",local_ref="examples/hard_roundtrip.py")
    ids=[]
    # Same source row IDs as the prior tutorial except row 42 (ambiguous pairing
    # metadata) until a direct source check establishes the sample's structure.
    for row_id in (4,10,22,50,85):
        q=frame[frame.unique_row==row_id].iloc[0]
        key="metalab:"+str(row_id)
        paired=q.participant_design=="within_two"
        if paired and str(q.same_infant)!="1": raise ValueError("Pairing is ambiguous")
        n1=int(q.n_1); n2=n1 if paired else int(q.n_2)
        n=n1 if paired else n1+n2
        study,exp,sample,measure,cid=_context(w,key,q.long_cite,"within-participant" if paired else "between-participant",
                                            "reported looking-time unit",n)
        loc=f"unique_row={row_id}"
        w.add("study_sources",study_id=study,source_id=sid,relation="IsDerivedFrom")
        did=key+":derive"
        w.add("derivations",derivation_id=did,activity_type="derived",code_source_id=code,
              software="Python",parameters=hard_data.canonical_json({"source":loc,"df":"n-1 paired, n1+n2-2 pooled",
                "paired_difference_se":"abs((x_1-x_2)/t) only when source correlation absent; rounded source values"}))
        w.add("derivation_inputs",input_id=did+":source",derivation_id=did,source_id=sid,locator=loc)
        t=float(q.t); df=n1-1 if paired else n-2
        stat=[hard_data.statistic("t",t,df_den=df,sidedness="two-sided",original_report="MetaLab t; df derived from design/count",derivation_id=did)]
        if paired and pd.isna(q["corr"]):
            se=abs((q.x_1-q.x_2)/t)
            stat.append(hard_data.statistic("se",se,unit="reported looking-time unit",original_report="Reconstructed from reported mean difference and signed t; rounded input",derivation_id=did))
        rid=w.result(alias="original-t",measurement_id=measure,sample_id=sample,contrast_id=cid,
          result_type="effect",source_id=sid,source_locator=loc,derivation_id=did,
          test_method="paired_t" if paired else "pooled_t",
          model_description="Test law inferred from archived design and counts; pooled equal-variance assumption for between groups",
          observed_direction=int(np.sign(t)),estimation_parameter="mean_difference",estimate_scale="reported looking-time unit",statistics=stat)
        summary=w.result(alias="source-cell-moments",measurement_id=measure,sample_id=sample,
          result_type="condition_summary",source_id=sid,source_locator=loc,statistics=[])
        w.add("result_links",from_result_id=rid,to_result_id=summary,relation="uses_moments")
        mids=[]
        for i,label in enumerate(("infant-directed","adult-directed")):
            cond=key+":"+label
            cell_sample=sample
            if not paired:
                cell_sample=key+":arm"+str(i)
                w.add("samples",sample_id=cell_sample,study_id=study,experiment_id=exp,parent_sample_id=sample,
                      n_analysed=(n1,n2)[i],unit_of_analysis="participant",sample_role="arm")
            w.add("conditions",condition_id=cond,study_id=study,experiment_id=exp,condition_label=label)
            w.add("contrast_terms",contrast_id=cid,term_order=i,term_label=label,coefficient=(1.,-1.)[i],condition_id=cond)
            mid=key+":moment"+str(i); mids.append(mid)
            mean=q[f"x_{i+1}"]; sd=q[f"SD_{i+1}"]
            w.add("condition_moments",moment_id=mid,result_id=summary,sample_id=cell_sample,condition_id=cond,
                  cell_order=i,cell_label=label,n=(n1,n2)[i],count_unit="participant",mean=None if pd.isna(mean) else float(mean),
                  sd=None if pd.isna(sd) else float(sd),unit="reported looking-time unit")
        if paired and not pd.isna(q["corr"]):
            w.add("condition_covariances",covariance_id=key+":correlation",moment_id_a=mids[0],moment_id_b=mids[1],
                  covariance_type="participant_cell",statistic_type="correlation",value=float(q["corr"]),
                  n_pair=n1,count_unit="participant")
        ids.append(rid)
    w.release(out,release_id="metalab-example-1",archive_name="MetaLab infant-directed speech preference",revision="example-1",manifest_source_id=manifest)
    return ids

def main():
    p=argparse.ArgumentParser()
    p.add_argument("source"); p.add_argument("output")
    p.add_argument("--bayesian",choices=["unadjusted","ensemble"],default=False); p.add_argument("--draws",type=int,default=500)
    p.add_argument("--revision",required=True); p.add_argument("--chains",type=int,default=4)
    a=p.parse_args(); root=Path(a.output);root.mkdir()
    ids=build_metalab(a.source,root/"evidence")
    ids,fast,bayes=fit_hard(root/"evidence",ids,root/"synthesis",alias="infant-directed-preference",
        target_description="Average infant-directed speech preference",same_estimand_confirmed=True,
        independent_studies_confirmed=True,model_revision=a.revision,bayesian=a.bayesian,draws=a.draws,chains=a.chains)
    tables=hard_data.read_release(root/"synthesis")
    selection={"pooled.mean":{"result_id":ids["mean"],"statistic_type":"estimate","decimals":2},
               "pooled.tau":{"result_id":ids["heterogeneity"],"statistic_type":"estimate","decimals":2}}
    if bayes is not None:
        for field in ("lower","upper"):
            selection["pooled.bayes."+field]={"result_id":ids["bayesian_mean"],"statistic_type":"credible_interval","field":field,"decimals":2}
        selection["pooled.bayes.mean"]={"result_id":ids["bayesian_mean"],"statistic_type":"estimate","decimals":2}
    hard_data.export_variables(tables,selection,root/"_variables.yml")
    print(json.dumps({"ids":ids,"fast":fast,"bayes":bayes},default=str))
if __name__=="__main__": main()
