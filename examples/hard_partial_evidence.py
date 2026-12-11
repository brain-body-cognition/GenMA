"""Evidence-reduction demonstration: same studies, less observed information."""
from pathlib import Path
import argparse
import json
import hard_data
from genma.hard_bridge import fit_hard
from hard_roundtrip import build_metalab

def reduce_evidence(source_release,out,selected):
    """Create counterfactual report forms; retain and explicitly link source results."""
    tables=hard_data.read_release(source_release)
    rows={k:v.to_pylist() for k,v in tables.items() if k not in ("releases","release_coverage")}
    by_id={r["result_id"]:r for r in rows["results"]}
    w=hard_data.ResultWriter(rows)
    w.add("sources",source_id="reduction:code",source_type="code",access="private",local_ref="examples/hard_partial_evidence.py")
    w.add("sources",source_id="reduction:manifest",source_type="manifest",access="private",revision="example-1")
    w.add("sources",source_id="reduction:parent",source_type="manifest",access="private",
          sha256=hard_data.file_sha256(Path(source_release)/"manifest.json"))
    new=[]
    # Existing row 10 retains exact t only; row 22 retains only positive p < .05.
    modes={"metalab:10:sample":"test_only","metalab:22:sample":"positive_p_bound"}
    for rid in selected:
        original=by_id[rid]
        mode=modes.get(original["sample_id"])
        if mode is None: new.append(rid); continue
        t=next(r for r in rows["result_statistics"] if r["result_id"]==rid and r["statistic_type"]=="t")
        did="reduction:"+mode
        w.add("derivations",derivation_id=did,activity_type="derived",code_source_id="reduction:code",
              software="Python",parameters=hard_data.canonical_json({"mode":mode,"counterfactual_report":True}))
        w.add("derivation_inputs",input_id=did+":input",derivation_id=did,source_id="reduction:parent",
              entity_table="results",entity_key=hard_data.canonical_json({"result_id":rid}),locator="tables/results.parquet")
        if mode=="test_only":
            q=hard_data.statistic("t",t["value"],df_den=t["df_den"],sidedness="two-sided",
                            original_report="Counterfactual retention of signed t only")
        else:
            from scipy.stats import t as student_t
            assert 2*student_t.sf(abs(t["value"]),t["df_den"])<.05 and t["value"]>0
            q=hard_data.statistic("p",.05,operator="lt",df_den=t["df_den"],sidedness="two-sided",
                            original_report="Counterfactual p < .05; positive direction retained")
        newid=w.result(alias="counterfactual:"+mode,measurement_id=original["measurement_id"],sample_id=original["sample_id"],
                       contrast_id=original["contrast_id"],result_type="test_only",derivation_id=did,
                       test_method=original["test_method"],observed_direction=original["observed_direction"],
                       estimation_parameter=original["estimation_parameter"],estimate_scale=original["estimate_scale"],statistics=[q])
        w.add("result_links",from_result_id=newid,to_result_id=rid,relation="alternative_representation")
        new.append(newid)
    w.release(out,release_id="metalab-counterfactual-report-1",archive_name="MetaLab evidence reduction",revision="example-1",manifest_source_id="reduction:manifest")
    return new

def main():
    p=argparse.ArgumentParser();p.add_argument("source");p.add_argument("output");p.add_argument("--revision",required=True)
    args=p.parse_args();root=Path(args.output);root.mkdir()
    ids=build_metalab(args.source,root/"full")
    reduced=reduce_evidence(root/"full",root/"reduced",ids)
    kw=dict(same_estimand_confirmed=True,independent_studies_confirmed=True,model_revision=args.revision,
            target_description="Average infant-directed speech preference")
    _,complete,_=fit_hard(root/"full",ids,root/"full-fit",alias="complete",**kw)
    _,partial,_=fit_hard(root/"reduced",reduced,root/"partial-fit",alias="partial",
                        allow_latent_sensitivity=True,**kw)
    print(json.dumps(dict(full=complete,partial=partial),indent=2))
if __name__=="__main__":main()
