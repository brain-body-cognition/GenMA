# Development roadmap

## Implementation checkpoint

GenMA now supports the six planned steps:

1. **Implemented:** participant-level simulation for all six estimator designs,
   explicit sample counts and covariance matrices, generating parameters and
   estimator-ready rows.
2. **Implemented:** noncentral-t power and sample-size planning, with a runnable
   participant-count × trial-count example.
3. **Implemented:** weighted joint posterior particles, prospective replicate
   draws and predictive assurance, distinct from fixed-parameter power.
4. **Implemented:** censored signed-test intervals and p/F/ns parsing with
   explicit test conventions, direction and sidedness.
5. **Implemented:** publication-selection likelihood for exact, censored and
   descriptive reports, integrating the latent t rather than equating the
   choice of reporting form with publication. Current model conditions on
   ignorable report form by default, or accepts a separate stipulated
   significance-dependent reporting mechanism for sensitivity analysis.
6. **Specified separately:** [hierarchical trial-noise model](docs/trial-noise.md)
   and source data required to identify stable person differences and trial
   measurement error.

## Validation checkpoint

The [validation report](docs/validation.md) records numerical normalization,
participant-level covariance and small-sample checks, a grouped publication
holdout with training-only calibration and prior sensitivity, comparative
estimators and publication-selection checks. It includes a runnable script
and machine-readable results. Factorial covariance approximation was accurate
in the common geometries tested but too narrow in a stressed held-out
geometry. 

Remaining research: broader external literatures and dependency models,
more extensive Bayesian marginal-likelihood/coverage calibration, trial-level
validation and identification of unknown report-form probabilities. 
