"""GenMA: generative meta-analysis of one-degree-of-freedom experimental contrasts."""

from .likelihood import (
    EMPIRICAL_KAPPA_PRIORS,
    BIAS_SPECS,
    chi_quad_matrix,
    gh_quad_nodes,
    prepare_studies,
    joint_loglik_np,
    fit_re_mle,
)

from .simulation import simulate_study, simulate_studies
from .power import (contrast_power, design_information, design_power,
                    required_sample_size, paired_measurement_parameters)
from .prediction import predict_replication
from .reporting import censored_intervals
from .diagnostics import fit_kappa_prior_sensitivity
from .hard_bridge import select_hard_results, prepare_hard, fit_hard

__all__ = [
    "simulate_study", "simulate_studies",
    "contrast_power", "design_information", "design_power", "required_sample_size",
    "paired_measurement_parameters", "predict_replication", "censored_intervals",
    "fit_kappa_prior_sensitivity",
    "EMPIRICAL_KAPPA_PRIORS",
    "BIAS_SPECS",
    "chi_quad_matrix",
    "gh_quad_nodes",
    "prepare_studies",
    "joint_loglik_np",
    "fit_re_mle", "select_hard_results", "prepare_hard", "fit_hard",
]
