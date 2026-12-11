# Model and inputs

GenMA synthesises one-degree-of-freedom contrasts on a common outcome scale. Its central distinction is between the effect itself and the experimental design's ability to detect it. For example, pairing measurements can make a difference more precise without changing the average difference or the variability of the individual measurements.

The population effect δ is the signed contrast of means divided by a reference outcome SD, such as the root-mean-square of two condition SDs. The sensitivity ratio κ is the contrast-error SD divided by that reference SD. At the same effective sample size and effect, a smaller κ makes the contrast easier to detect. κ is a ratio of SDs, not a correlation. For independent groups under the pooled common-variance model κ=1 and design precision is represented by the effective sample size, n_eff. The noncentrality parameter of the signed t test is √n_eff δ/κ. Study effects are drawn from Normal(μ, τ²).

Tests reveal the effect relative to design sensitivity. If repeated-measures studies report only tests, the absolute outcome-scale effect depends on assumptions about sensitivity. Studies with measured covariance help calibrate those assumptions, as the [validation results](validation.md#all-test-only-prior-sensitivity) illustrate.

The [five-study HaRD example](hard-roundtrip.md) shows how reported statistics and their scientific context can be recorded and synthesised together. The numerical row examples below illustrate the likelihood itself.

## Generative maximum likelihood and conventional REML

Conventional inverse-variance meta-analysis fits a normal random-effects model to extracted effect sizes and estimated sampling variances. GenMA's fast estimator fits the original study statistics under the design-specific generative model, integrating missing covariance information or censored tests where necessary. By default, it maximises the log likelihood with penalties on the population mean and spread of the logit-transformed κ for repeated contrasts. Pass `use_prior_penalties=False` for unpenalised maximum likelihood. Both methods can target the same outcome-standardised mean effect and between-study SD. They use different sampling likelihoods; maximum likelihood and restricted maximum likelihood also differ in their estimation of heterogeneity. See the [worked conventional comparisons](frequentist-comparison.md).

## Rows

Use one independent contrast per row. All rows require `design`, `n_eff`
and error `df`. A result can be reported in one of four forms:

| Form | Additional columns |
|---|---|
| Complete test and scale | Signed `t`, observed `khat` |
| Test only | Signed `t` |
| Censored test | `t_intervals` or `report` and metadata; optional `khat` |
| Descriptives only | `d_obs` on the outcome scale |

For a paired or repeated contrast, khat is the sample contrast-error SD divided
by the root-mean-square condition SD. For fixed designs κ=1. If t and khat are
both known, d_obs is derived and does not provide independent information.
If d_obs and khat are known, recover t = d_obs √n_eff/khat. Joint observation
of a descriptive effect and an independently censored test is currently
outside the input model.

### Censored reporting

A report is mapped to a union of intervals on the signed t scale. The precise
mapping needs the actual error df and known test convention.

```python
import pandas as pd
from genma import censored_intervals, fit_re_mle

studies = pd.DataFrame([
    {"design":"paired", "n_eff":25, "df":24, "t":2.2, "khat":.8},
    {"design":"paired", "n_eff":30, "df":29, "report":"p < .05",
     "sidedness":"two-sided", "observed_direction":1},
    {"design":"paired", "n_eff":40, "df":39, "report":"ns",
     "sidedness":"two-sided", "alpha":.05},
    {"design":"paired", "n_eff":32, "df":31, "report":"F < 1"},
    {"design":"paired", "n_eff":25, "df":24, "d_obs":.2},
])
fit = fit_re_mle(studies)
```

`censored_intervals("F < 1", df=24)` gives ((−1, 1),). F must have one
numerator degree of freedom. For a p inequality specify sidedness as
`two-sided`, `greater` or `less`; `test="f"` implies a one-df F test
with two-sided signed-t evidence. A known observed effect direction is ±1,
separate from the alternative used to calculate p. An unsigned two-sided
report retains both possible signs. `ns` requires the original threshold,
not an assumed .05. Exact p-values, rounding intervals and other comparisons
can be represented explicitly through ordered disjoint
`t_intervals=[(lower,upper), ...]`, allowing infinities. Invalid or missing required inputs raise an error.

## Joint sampling law

For paired and factorial designs, use a contrast-scale random multiplier
S, with df S² ~ χ²(df). Conditional on the study's population κ, and
integrating over random effects,

```
Z = sqrt(n_eff) δ_hat / κ ~ Normal(sqrt(n_eff) μ/κ, sqrt(1+n_eff τ²/κ²))
t = Z / S
R² = (κ²/M) S² + (1-κ²/M) U²
khat = κ S/R
d_obs = κ Z/(sqrt(n_eff) R)
```

where ν_orth U² ~ χ²(ν_orth) independently of S. M=4 for paired and mixed
designs and M=16 for a within 2×2 interaction. The orthogonal degrees of
freedom are approximated by ν_orth=df for paired/mixed and 1.6df for within
2×2. This representation is exact for bivariate normal equal-variance paired
data; for a general factorial covariance it approximates the reference
variation outside the contrast direction. Fixed designs have κ=1 and R=S
under a common pooled variance.

Latent κ is modelled through η = logit(κ²/M) with a normal population
distribution. Conditional on κ, the test is a scaled noncentral t: let
b² = 1 + n_eff τ²/κ² and λ = √n_eff μ/(κ b). Then t/b follows the
noncentral-t distribution with error df and noncentrality λ.

For a measured sensitivity ratio, define η̂ = logit(khat²/M). The model
implies η̂ − η = log(S²/U²), a log-F measurement law with degrees of
freedom df and ν_orth. Conditioning on η̂ gives

```
df_c = df + ν_orth
S = sqrt(df_c / (df + ν_orth exp(η−η̂))) × S_c
df_c S_c² ~ χ²(df_c).
```

The joint likelihood integrates the log-F measurement density (including
the khat Jacobian) and conditional t density over η. Conditional scale
integration follows the mass of the observation, and η integration follows
the joint test-and-ratio likelihood rather than a fixed prior-centred
grid. Test-only paired reports use the same adaptive population integral.

A censored report integrates the signed intervals of this conditional
test law. A descriptive effect uses the independent radial decomposition
of df S² and ν_orth U² into their total (chi-square) and proportion
(beta), with the Jacobian for d_obs. All observation modes share the same
contrast/orthogonal sampling model.

## Publication and reporting

Publication probability is a function of the actual latent test: the step
weight ω(t) may use one- or two-sided test thresholds. Conditional on
publication, the likelihood is

```
p(report | published) = ∫ p(report, t, other latent quantities) ω(t) / E[ω(T)].
```

For an observed t, use its selection weight. For a censored t, integrate
over the intersection of the reporting intervals and selection bins. For a
descriptive effect with latent κ, integrate over the compatible scales and
selection bins; the t cutoffs give the integration boundaries for the beta
proportion. For fixed κ, t = d_obs √n_eff and the Jacobian is √n_eff. In
all cases the denominator is the probability of publication over all
potential tests, before the report is observed.

The reported form (test, interval or descriptives) is a separate observation
process. By default inference conditions on that form, assuming its choice is
ignorable given the supplied study information. Alternatively specify
`report_prob_sig`, `report_prob_ns`, `report_alpha` and
`report_sidedness` per row for known or hypothesised probabilities that
the author chooses **that observed report form** given a significant or
nonsignificant latent test. The numerator then integrates the product of
publication and report-form probabilities over compatible test regions;
the denominator still normalises publication alone. For example, if
a test is reported with probabilities .8 and .25 respectively, the
complementary descriptives-only form has probabilities .2 and .75.
These are sensitivity-analysis inputs; do not estimate them from the
observed reporting forms without an identified model. A publication-selection
correction alone cannot identify selective reporting. PET and PEESE are
separate mean-shift sensitivity models, not probabilities of publication.

For independent groups with canonical ±1 contrasts, n_eff=1 / Σ(1/n_g);
error df = Σ(n_g−1) under common pooled error variance. For one-sample,
paired and fully within-participant contrasts, n_eff is the participant count.
The simulator supports unequal group sizes and covariance blocks. Its pooled
RMS reference weights independent groups by residual df and repeated
conditions within each group equally, so fixed-design sample d equals
t/√n_eff and mixed-design sample κ remains on the paired scale. Under
homogeneous outcome variances this target equals the ordinary unweighted
RMS scale. With unequal variances it depends on allocation; the model's
common variance assumption can be tested by deliberately simulating unequal
group error variances.

## Simulation, planning and replication

`simulate_study(rng, design, n, covariance, mu_true, tau_true=0)` generates
participant observations under a specified covariance matrix, supports all six
designs, and retains generating parameters and the sample sizes. Use
`simulate_studies(rng, specs)` for a DataFrame. A scalar n is per independent
group and a sequence supplies group counts. The selected-study option retains
significant tests and nonsignificant tests with a supplied probability; it
redraws rejected studies, including the true effect.

`contrast_power(delta, kappa, n_eff, df)` evaluates exact noncentral-t
rejection probability at fixed parameters. `design_power` and
`required_sample_size` express this in per-group participant numbers.
The independent-error paired example varies participant count and trial
averaging using `paired_measurement_parameters`. The
[hierarchical trial-noise specification](trial-noise.md) details the data
and model needed to separate trial noise and stable participant covariance.

The optional Bayesian ensemble is inspired by RoBMA ([Maier, Bartoš, & Wagenmakers, 2023](https://doi.org/10.1037/met0000405); [Bartoš et al., 2023](https://doi.org/10.1002/jrsm.1594)). `fit_contrast_robma` uses sequential Monte Carlo and returns original, jointly sampled posterior particles with model probabilities by default. The numerical likelihood Op is the default SMC execution path; `likelihood_backend="symbolic"` uses the equivalent PyTensor expression. The `posterior_draws`
DataFrame includes weights, μ, τ, κ hyperparameters and model-specific
selection/PET/PEESE parameters. Set `retain_draws=False` if unnecessary. Model weights include per-chain terminal marginal likelihoods and ranges; inspect these across repeated chains alongside posterior particle summaries.
`predict_replication(fit, design, n_eff, df, kappa=None)` averages the
significance probability over model uncertainty, random effects and new-study
κ, and supplies prospective draws. That is predictive assurance, distinct from
power at fixed parameters. Predictions concern a new unselected study.

To fit the model under a two-sided publication-selection rule with a relative nonsignificant publication probability of .3, pass `bias_kind='selection', sel_name='two_05', bias_param=[1., .3]` to the fast estimator. The Bayesian ensemble can estimate selection weights.

Choose an empirical prior via `prior_map` or override an active class's
`m_mean`, `m_sd`, and `s_scale` using `prior_overrides`. Inspect optimizer
convergence and compare sensitivity to the κ prior, especially for test-only
data. Fits report the counts of measured and latent sensitivity ratios. The [sensitivity guide](sensitivity.md) gives a one-command prior-shift comparison and an explicit scientific-moderator Bayes factor. The prior calibration corpus is not independent evidence of method quality.

### Worked simulation

```python
import numpy as np
from genma import simulate_studies, fit_re_mle, design_power, required_sample_size

rng = np.random.default_rng(2026)
studies = simulate_studies(rng, [
    dict(design="paired", n=40, covariance=np.array([[1., .7], [.7, 1.]]),
         mu_true=.4, tau_true=.1)
    for _ in range(25)
])
print(fit_re_mle(studies))
print(design_power("paired", 40, delta=.4, kappa=np.sqrt(.6)))
print(required_sample_size("paired", delta=.4, kappa=np.sqrt(.6)))
```

Run `python examples/power.py` to vary the number of participants and trials.

With the Bayesian dependencies installed (`python -m pip install -e '.[bayesian]'`), fit the same studies and predict a future unselected experiment:

```python
# Requires the [bayesian] install and fits the full ensemble.
from genma import predict_replication
from genma.smc import fit_contrast_robma

bayes = fit_contrast_robma(studies)
prediction = predict_replication(bayes, "paired", n_eff=40, df=39)
print(prediction["assurance"])
```

## Validation and limitations

See [validation results](validation.md) for numerical normalization, participant
level calibration, simulations, publication-block holdout and prior sensitivity.
The factorial covariance law remains an approximation. Scientific conclusions
about dependence, nonnormal outcomes or heterogeneous error variances require
targeted validation. Multiple contrasts from the same sample require a
dependency model. See the validation report for results from held-out covariance geometries.

Install the development dependencies with `python -m pip install -e '.[dev]'` and run `python -m pytest -q` for numerical normalisation, exact noncentral-t comparisons, numerical/symbolic parity, simulation and posterior-prediction checks. Run `python validation/run.py` to reproduce the covariance-archive validation. The `examples/ace.py` script reconstructs the 18-laboratory action–sentence compatibility example from a pinned public CSV and verifies its checksum; pass `python examples/ace.py path/to/matrices.csv` to use a local copy offline.
