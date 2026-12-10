"""Check the covariance variance formula and independently verify the R REML estimates."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from genma.likelihood import reml_normal_meta
from run import delta_variance

OUT=Path(__file__).resolve().parent
for r in (-.2,0.,.7,.9):
    cov=np.array([[1.,r],[r,1.]])
    d=.5; k=np.sqrt(2*(1-r)); n=40; df=n-1
    expected=2*(1-r)/n+d*d*(1+r*r)/(4*df)
    assert np.isclose(delta_variance(d,k,n,df,cov),expected)
assert np.isclose(delta_variance(.5,1,20,78),1/20+.5*.5/(2*78))
for name in ("metalab","opencog"):
    d=pd.read_csv(OUT/f"{name}-reml-inputs.csv")
    r=pd.read_csv(OUT/f"{name}-reml-results.csv").iloc[0]
    assert np.isfinite(d[["yi","vi"]]).all().all() and (d.vi>0).all()
    p=reml_normal_meta(d.yi,d.vi)
    assert abs(p["mu"]-r.mu)<1e-4 and abs(p["tau"]-r.tau)<1e-4
    assert abs(p["lower"]-r.lower_z)<1e-4 and abs(p["upper"]-r.upper_z)<1e-4
    print(name,"R and Python REML agree",p)
meta=OUT.parent/"metalab_tutorial"
s=json.loads((meta/"results.json").read_text())
p=pd.read_csv(meta/"posterior.csv.gz")
w=pd.read_csv(meta/"model-weights.csv")
d=pd.read_csv(meta/"studies.csv")
r=pd.read_csv(OUT/"metalab-reml-inputs.csv")
assert len(w)==36 and len(p)==s["particles"]==36*s["draws_per_chain"]*s["chains"]
assert len(d)==6 and d.study.tolist()==r.study.tolist()
assert np.isclose(w.model_weight.sum(),1) and np.isclose(p.draw_weight.sum(),1)
assert abs(np.average(p.mu,weights=p.draw_weight)-s["bayesian"]["mu_mean"])<.01
print("All checks passed")
