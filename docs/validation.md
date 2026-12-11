# Validation of the generative model

The simulations test how well GenMA recovers effects when experiments vary in design sensitivity and reporting, not just whether the computations run. Three findings stand out:

- With half the measured sensitivity ratios hidden, the model recovers a generating mean of 0.40 outcome SDs closely across the simulated studies. The fixed-correlation conversion performs substantially worse in these held-out covariance geometries.
- When every sensitivity ratio is hidden, changing the prior centre changes estimated means appreciably (from 0.26 to 0.64). Tests alone do not identify the outcome-scale effect.
- The signed-test sampling law is well calibrated in the tested paired and fully repeated factorial designs. The approximation for the estimated factorial sensitivity ratio produces intervals that are too narrow for a stressed covariance geometry.

These checks use participant-level normal simulations and a split of the
public covariance archive by publication. See [stable likelihood integration](numerical-likelihood.md) for further numerical tests of extreme t statistics, measured κ and marginal likelihoods. The seed is 20261210. Run:

```sh
python -m pytest -q
python validation/run.py --replications 30 --output validation/results.json
```

Pass `--archive /path/to/matrices.csv` to use a local copy. The script verifies
the SHA-256 of the original archive before any calculations. The complete
numerical output is [validation/results.json](../validation/results.json).
The simulation code and validation data inputs are separate from the estimator.

Render the saved results (no new simulations):

```sh
python -m pip install -e '.[plots]'
python validation/plot.py
```

The [plotting script](../validation/plot.py) renders the figures below in PNG and vector PDF formats.

## Numerical verification

The tests compare the fixed-design t density and censored interval masses with
the noncentral-t distribution; integrate complete, censored and descriptive
likelihoods, including step selection, to check normalization; verify a
censored-and-khat observation against numerical integration of the corresponding
joint density; and compare the NumPy and PyTensor implementations across
mixed reporting and bias specifications. They also check analytical power
against participant simulations and predictive assurance against independently
computed noncentral-t tail probabilities.

The quadrature range adapts to the chi-square distribution's concentration
rather than using an unnecessarily wide log-scale range at high df. For latent
descriptive effects with selection, deterministic quadrature is split at the
actual boundaries implied by the observed effect and the latent test bins. This
keeps selection normalization coherent across observation modes.

## Participant-level covariance calibration

Each cell below used 12,000 simulated independent Normal participant datasets.
The nominal central intervals are 95%; the t interval uses known population
κ, while the eta interval uses the current log-F approximation.

| Covariance geometry | n | t coverage | eta coverage |
|---|---:|---:|---:|
| Paired, equal variances | 8 | .951 | .954 |
| | 20 | .949 | .952 |
| | 100 | .954 | .950 |
| Within 2×2, compound symmetry | 8 | .948 | .951 |
| | 20 | .952 | .947 |
| | 100 | .951 | .946 |
| Within 2×2, high condition number from held-out matrix | 8 | .948 | .922 |
| | 20 | .950 | .923 |
| | 100 | .950 | .925 |

The paired model's eta law is exact under the equal-variance bivariate Normal
sampling assumptions. The factorial approximation captures these common
geometries reasonably overall but has intervals too narrow for the selected
stressed held-out geometry. The difference persists at large n; it is an
approximation issue, not merely a low-sample issue. The actual signed t
sampling law remains well calibrated in these designs.

![Empirical coverage by covariance geometry and sample size](../validation/figures/sampling-coverage.png)

*Coverage of the nominal 95% sampling intervals for signed t and η across three covariance geometries.*

## Grouped publication holdout

The 344 usable 2×2 matrices span 97 publication keys. We withheld 24
publication keys (125 matrices), fitting the eta center and spread using
the remaining 73 publications (219 matrices) only. This is a grouped
internal holdout of the archive, not an independent external population:
the original package's default priors used this corpus.

| Held-out predictor | Mean log density of observed eta | RMSE of sample d proxy |
|---|---:|---:|
| Training-only distribution | −1.510 | .266 |
| Center shifted −1 logit unit | −2.039 | .413 |
| Center shifted +1 logit unit | −2.005 | .235 |
| Half training SD | −1.811 | .266 |
| Fixed r=.5 conversion | −29.331 | .213 |

The learned distribution predicts observed covariance ratios much better
than the fixed-r conversion (mean log density −1.510 vs −29.331). However,
fixed r=.5 has the lowest RMSE for reconstructing the sample d (.213 vs
.266). That calculation uses t and a point conversion for κ. To examine
recovery of the population effect δ, we next simulate literatures using
these held-out covariance geometries.

![Predictive log density and point conversion error for the held-out covariance archive](../validation/figures/covariance-holdout.png)

*Predictive log density and sample effect reconstruction error on the publication holdout.*

## Simulated literatures using held-out geometries

We simulated 30 independent literatures at each sample size, with 30 studies
per literature, using covariance shapes sampled from the publication holdout.
Population μ=.40 and τ=.12; half of test-scale conversion ratios were randomly
unreported. The GenMA fit used a prior centered/spread on the training-only
eta distribution; we also shifted the prior center ±1 logit unit. No test
publication was used in the prior calibration for this comparison.

| Estimator | n=12 bias | n=12 RMSE | n=35 bias | n=35 RMSE |
|---|---:|---:|---:|---:|
| GenMA | +0.002 | 0.061 | +0.003 | 0.049 |
| GenMA, prior center −1 | -0.001 | 0.061 | +0.001 | 0.050 |
| GenMA, prior center +1 | +0.005 | 0.062 | +0.003 | 0.050 |
| Naïve test-standardised REML | +0.019 | 0.070 | +0.058 | 0.083 |
| Fixed r=.5 REML | +0.192 | 0.215 | +0.247 | 0.261 |
| Observed/imputed κ plug-in REML | -0.024 | 0.062 | +0.020 | 0.060 |
| True κ REML benchmark | -0.043 | 0.062 | -0.015 | 0.038 |

All 30 GenMA fits converged at each sample size. Across both sample sizes,
its estimates were nearly unbiased, including when the prior centre was
shifted. The naïve t estimator targets the test scale, whereas the fixed-r
and plug-in methods approximate the outcome scale. The true-κ benchmark
uses the generating ratios, which are usually unknown. Prior-centre shifts
matter less when half the ratios are reported than when all are missing
(see below).

![Estimated effect RMSE and bias across five estimators at n=12 and n=35](../validation/figures/estimator-performance.png)

*RMSE and bias of the estimated mean outcome-scale effect across simulated literatures.*

## Publication selection with incomplete reporting

We generated 160 retained studies per design, with μ=.35, τ=.12; a two-sided
p<.05 study was always retained and an otherwise nonsignificant study retained
with probability .2. One third of reports expose t, one third expose only
significance, and one third expose only the outcome-standardised effect. The
reporting form was assigned independently of the test *after* publication.

With known κ and τ, a grid over μ yields:

| Design | Correctly selected likelihood μ | No selection μ |
|---|---:|---:|
| Paired | .32 | .45 |
| Within 2×2 | .36 | .57 |

When the publication probabilities are known, the adjusted model recovers
the generating mean (.35) more closely than the unadjusted model. Recovery
of unknown selection weights calls for a separate simulation of the full
Bayesian ensemble. The figure in the [prior sensitivity section](#all-test-only-prior-sensitivity) also shows these estimates (panel b).

## All-test-only prior sensitivity

In 20 additional simulated literatures of 30 studies at n=35, every reported
κ was hidden. Moving only the training-derived prior center changed the
mean fitted μ substantially (true μ=.40):

| Prior center shift | Mean μ | RMSE |
|---|---:|---:|
| −1 | .261 | .145 |
| 0 | .416 | .065 |
| +1 | .638 | .258 |

This is the expected identification difficulty: the signed t estimates the
ratio δ/κ, and an outcome-scale effect depends on the latent scale information.
The corresponding prior shifts with half the κ observed had a much smaller
effect.

![Sensitivity to prior centre with and without observed κ; adjusted and unadjusted estimates under publication selection](../validation/figures/prior-and-selection.png)

*Prior sensitivity (a) and publication selection adjustment (b).*

A separate simulation with 240 published studies stipulated test-report
probabilities .8 for significant and .25 for nonsignificant tests, with the
complementary descriptives-only reporting probability. Including that
mechanism and treating it as ignorable both gave a grid estimate of .35
for this particular seeded example. Different reporting mechanisms could yield different estimates. The
conditional reporting and selection probabilities are also checked numerically.

## Bayesian integration smoke

```sh
python validation/smc_smoke.py --draws 16
```

The smoke exercise ran all 36 PyMC models on the mixed exact/censored/
descriptive example, returned 576 joint particles, 36 finite marginal
likelihood estimates and model-weight sum 1.0000000000000002. Prospective
assurance was finite (.302). The tiny sampler exposed an extreme tail
numerical issue in SciPy's noncentral-t routine; the implementation now
falls back to the independent Normal/chi-square calculation for those
nodes. The smoke uses one deliberately small chain to verify execution;
its estimates should not be used for inference. Per-chain terminal
marginal likelihoods and the terminal annealing temperature are checked
and retained in production fits to aid diagnostics.

## Further validation

The next tests should vary dependence between studies, heterogeneity,
unequal error variances and nonnormal outcomes across independent corpora.
Larger simulation studies can assess interval coverage, recovery of
publication probabilities and Bayes-factor calibration. Trial-level data
would also allow separate estimation of measurement noise and stable
participant covariance.
