"""Compare ordinary normal-likelihood REML with GenMA using matched reports."""
from pathlib import Path
import argparse
import hashlib
import subprocess
from io import BytesIO
from urllib.request import urlopen

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
META = ROOT / "examples" / "metalab_tutorial"
COG = ROOT / "examples" / "opencog_tutorial"

# Pinned input data from the original tutorials.
META_URL = "https://raw.githubusercontent.com/langcog/metalab/52626ac65c93436afe6a774615a24735e4c860d1/resources/csv/infant_directed_speech_preference.csv"
META_SHA = "f1ed1215fed93b3a17474ef1b61340ad43ee3df6b3d2d36fd90a2834e8924d59"
COG_URL = "https://raw.githubusercontent.com/shanelindsay/single-correlation-variance/7d3ad8e83033980650e38d91d7e41d3714de16e9/data/matrices.csv"
COG_SHA = "dafdb90a4f9170d2ee5dbaffd180d63a1fd2b9a4741767a0a32ccb4dd50f4fb5"

def load_csv(path, url, sha):
    payload = Path(path).read_bytes() if path else urlopen(url, timeout=30).read()
    if hashlib.sha256(payload).hexdigest() != sha:
        raise ValueError("Source checksum mismatch")
    return pd.read_csv(BytesIO(payload))


def delta_variance(d, kappa, n_eff, df, cov=None):
    """First-order variance of outcome-standardised contrast under Normal data.

    Numerator and sample covariance are independent. For repeated measures,
    reference SD squared is trace(S)/p and its relative sample variance is
    2 trace(S²)/(df trace(S)²). Applying the delta method gives the second term.
    For common-variance independent groups, pooled reference variance has
    relative variance 2/df (the matrix factor below is therefore 1).
    """
    ratio = 1. if cov is None else np.trace(cov @ cov) / np.trace(cov)**2
    return kappa**2/n_eff + d**2 * ratio/(2*df)


def get_inputs(meta_raw, cog_raw):
    meta_studies = pd.read_csv(META/"studies.csv")
    meta_rows = []
    for row in meta_studies.itertuples(index=False):
        if row.design=="two_group":
            k,cov = 1.,None
        elif not np.isfinite(row.khat):
            continue
        else:
            x=meta_raw.loc[meta_raw.unique_row==row.source_row].iloc[0]
            s1,s2 = float(x.SD_1),float(x.SD_2)
            r = x["corr"]
            if not np.isfinite(r):
                contrast_sd = row.khat * np.sqrt((s1*s1+s2*s2)/2)
                r=(s1*s1+s2*s2-contrast_sd**2)/(2*s1*s2)
            cov=np.array([[s1*s1,r*s1*s2],[r*s1*s2,s2*s2]])
            k=row.khat
        d=row.t*k/np.sqrt(row.n_eff)
        assert np.isclose(d,row.d_observed)
        meta_rows.append({"study":row.study,"design":row.design,"n_eff":row.n_eff,"df":row.df,
                          "khat":k,"yi":d,"vi":delta_variance(d,k,row.n_eff,row.df,cov)})
    cog_studies=pd.read_csv(COG/"studies.csv")
    cog_rows=[]
    for row in cog_studies.itertuples(index=False):
        x=cog_raw.loc[cog_raw.matrix_id==row.matrix_id].iloc[0]
        cells=["a1b1","a1b2","a2b1","a2b2"]
        sd=x[[f"sd_{c}" for c in cells]].to_numpy(float)
        R=np.eye(4); R[np.triu_indices(4,1)]=x[["r_12","r_13","r_14","r_23","r_24","r_34"]].to_numpy(float)
        R=R+R.T-np.eye(4); cov=R*np.outer(sd,sd)
        d=row.t*row.khat/np.sqrt(row.n_eff)
        assert np.isclose(d,row.d_obs)
        cog_rows.append({"study":row.study,"design":row.design,"n_eff":row.n_eff,"df":row.df,
                         "khat":row.khat,"yi":d,"vi":delta_variance(d,row.khat,row.n_eff,row.df,cov)})
    return meta_studies,cog_studies,pd.DataFrame(meta_rows),pd.DataFrame(cog_rows)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--metalab-source",type=Path);p.add_argument("--opencog-source",type=Path)
    args=p.parse_args()
    m,c,m_inputs,c_inputs=get_inputs(load_csv(args.metalab_source,META_URL,META_SHA),
                                      load_csv(args.opencog_source,COG_URL,COG_SHA))
    for name,d in [("metalab",m_inputs),("opencog",c_inputs)]:
        d.to_csv(OUT/(name+"-reml-inputs.csv"),index=False)
        subprocess.run(["Rscript",str(OUT/"reml.R"),str(OUT/(name+"-reml-inputs.csv")),str(OUT/(name+"-reml-results.csv"))],check=True)
    # The tutorial itself fits both GenMA models on these identical study sets.
    assert len(m)==len(m_inputs)==6 and len(c)==len(c_inputs)==5
    assert m.study.tolist()==m_inputs.study.tolist()
    assert c.study.tolist()==c_inputs.study.tolist()

if __name__=="__main__":
    main()
