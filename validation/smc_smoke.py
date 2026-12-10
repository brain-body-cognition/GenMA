"""End-to-end integration smoke for every Bayesian ensemble component.

The very small particle count checks software execution, not inference quality.
"""
import argparse
import numpy as np
import pandas as pd

from genma import predict_replication
from genma.smc import fit_contrast_robma

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--draws",type=int,default=16)
    args=p.parse_args()
    rows=pd.DataFrame([
        {"design":"one_sample","n_eff":25,"df":24,"t":2.2},
        {"design":"one_sample","n_eff":30,"df":29,"report":"p < .05","sidedness":"two-sided"},
        {"design":"paired","n_eff":40,"df":39,"report":"ns","sidedness":"two-sided","alpha":.05,"khat":.75},
        {"design":"paired","n_eff":32,"df":31,"report":"F < 1"},
        {"design":"paired","n_eff":25,"df":24,"d_obs":.2},
        {"design":"paired","n_eff":35,"df":34,"t":2.9,"khat":.8},
    ])
    fit=fit_contrast_robma(rows,draws=args.draws,chains=1,Q_fixed=25,Q_latent=21,Q_h=5,seed=20261210)
    weights=fit["posterior_model_weights"]
    particles=fit["posterior_draws"]
    assert len(weights)==36 and np.isfinite(weights["log_ml"]).all()
    assert np.isclose(particles["draw_weight"].sum(),1)
    print("MODELS",len(weights),"PARTICLES",len(particles))
    print("SUM_WEIGHTS",particles["draw_weight"].sum(),"FINITE",np.isfinite(weights["log_ml"]).sum())
    pred=predict_replication(fit,"paired",40,39,predictive_draws=1000)
    assert 0<=pred["assurance"]<=1
    print("ASSURANCE",pred["assurance"])
    print("SMC_SMOKE_OK")

if __name__=="__main__":main()
