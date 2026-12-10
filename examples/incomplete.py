"""A small synthesis with tests, censored reports, and descriptive effects."""
import pandas as pd
from genma import fit_re_mle, prepare_studies, joint_loglik_np

studies=pd.DataFrame([
    {"design":"paired","n_eff":25,"df":24,"t":2.2,"khat":.8},
    {"design":"paired","n_eff":30,"df":29,"report":"p < .05","sidedness":"two-sided","observed_direction":1},
    {"design":"paired","n_eff":40,"df":39,"report":"ns","sidedness":"two-sided","alpha":.05},
    {"design":"paired","n_eff":32,"df":31,"report":"F < 1"},
    {"design":"paired","n_eff":25,"df":24,"d_obs":.2},
])
fit=fit_re_mle(studies)
print(f"mu={fit['mu_hat']:.3f}, tau={fit['tau_hat']:.3f}, converged={fit['converged']}")
blocks=prepare_studies(studies)
eta={"paired":(fit["paired_m_eta"],fit["paired_s_eta"])}
print("log-likelihood under fixed illustrative publication weights:",
      joint_loglik_np(blocks,fit["mu_hat"],fit["tau_hat"],eta,
                      bias_kind="selection",bias_param=[1.,.3],sel_name="two_05"))
