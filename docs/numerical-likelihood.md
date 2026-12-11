# Stable likelihood integration

Very large t statistics and precisely estimated within-participant
contrasts can concentrate the likelihood in a small region of the
parameter space. GenMA uses adaptive numerical integration to evaluate
that region accurately.

## Test statistics

When κ is known, integrating the population of effects gives the
scaled noncentral-t law. The central case is evaluated analytically;
ordinary noncentral densities use the scaled distribution, and adverse
or extreme noncentralities use a stable scale integral. The symbolic
backend evaluates the same density using the conditional-mode integral.

For the conditional Gaussian numerator X, write T=X/S where
df S² follows χ²(df). On the log-S scale the joint density of a reported
t and S has an analytic mode: with
A=df+t²/b², B=t·E[X]/b² and D=df+1,

```
A S_mode² − B S_mode − D = 0.
```

Separate quadrature to the left and right of this mode resolves the
conditional tail even if its mass lies far outside the unconditional
chi-square quantiles.

The problem was visible in actual MetaLab studies. At t=31.7, df=41,
the earlier default returned −91.131441 log-density units at μ=τ=0;
the correct answer is −68.945115. The new value is −68.94511509725474.
The independent review reran all 39 matched mutual-exclusivity studies:
at (μ,τ)=(0,0), (.5,0) and (.5,.5), the new likelihood agrees with the
independent scaled-t reference to 3×10⁻¹⁴ log units. A regression test
also compares the integrated effect-versus-null evidence on two of the
actual extreme tests with independent adaptive integration.

## Measured and missing experimental sensitivity

Under the existing independent contrast/orthogonal-scale model,
η̂−η=log(S²/U²) has a log-F distribution; conditional on η and η̂,
the contrast scale follows a rescaled χ² with df+ν_orth degrees of
freedom. The resulting likelihood for measured κ is the product of
the log-F measurement density, its Jacobian and the conditional
scaled-t density, integrated over the population distribution of η.

This factorisation separates two sources of numerical concentration.
The conditional-scale rule adapts to the actual test. The outer η
rule searches the joint observation likelihood, not just the marginal
measurement likelihood. A Laplace approximation locates its mass;
the final density itself is evaluated by quadrature. Test-only reports
likewise adapt η to the observed test.

Two original high-information fixtures now give:

| Participants | Measured κ | Earlier low-resolution discrepancy | New log likelihood | Difference from independent reference |
|---:|---:|---:|---:|---:|
| 100 | .75 | −1.59 | −1.628563668 | <2×10⁻¹³ |
| 500 | .60 | −6.62 | −2.807034260 | <2×10⁻¹³ |

The further stress cases include n=500/t=100 and n=1000/t=−100,
as well as tests without a measured κ. A separate two-dimensional
integration by the independent reviewer agreed within 4.7×10⁻⁹ log
units across six cases. For n=1000, t=−100, κ=.60, μ=1, τ=0,
the joint log likelihood is −1875.730317922. This previously
fell outside the effective support of the fixed rule.

The independent participant-level recheck generated 24 paired
studies with n=50 and varied equal-variance covariance structures
(seed 1003). Estimates from Q_h=11, 31 and 61 now agree within 2×10⁻⁸:
μ=.482512, τ=.122011 and the population η SD=1.078795.
The numerical resolution argument is a minimum resolution for
the adaptive rule; Q_h=1 retains the deliberate pooled-sensitivity
approximation.

## Incomplete reports and selection

Censored tests are integrated as signed intervals on the primary test
scale using log-domain normal masses and conditional-scale quadrature.
Measured κ uses the same conditional log-F law. For a descriptive
effect, the two independent chi-square scales are recast as their
total and their beta-distributed proportion. The implied t report
depends on the proportion but not the total, so publication and
reporting intervals can be integrated without rounded significance
indicators.

Every observation shares the same publication denominator: the
probability of publication over possible tests before observing
the report or its sensitivity ratio. Probabilities and weights are
combined on the log scale rather than subtracting rounded cumulative
tails or flooring probabilities. This includes extremely small
selection weights and adverse-tail reports. The outer population
sensitivity integral also adapts to the publication or observation
mass in broad/adverse cases. An independent two-dimensional reference
on six normalisation examples (weights from .5 to 10⁻²⁰⁰) agreed to
5×10⁻¹⁴ log-probability units; an especially adverse one-sided case
gave log P(publication)=−90.4695794263.

The optional Bayesian estimator still uses PyMC's sequential Monte
Carlo sampler. Its default numerical likelihood Op evaluates the same
adaptive model without building a separate large symbolic quadrature
graph for each component. Use `likelihood_backend="symbolic"` to
explicitly select the full PyTensor expression. A 100-particle,
two-chain mixed paired selection-model smoke test completed in about
34 seconds through the numerical kernel versus 254 seconds through
the full symbolic expression on the same cloud computer. These
small runs check execution, not convergence of a scientific fit.

## Scientific design comparisons and prior sensitivity

Fits return measured, latent and fixed sensitivity counts.
The [sensitivity guide](sensitivity.md) illustrates the effect of
changing the population sensitivity prior in an eight-study
test-only example, without changing the tests. The same workflow
is available for the Bayesian ensemble.

The transport Bayes factor now compares two explicitly supplied,
observed scientific moderator levels on a declared common effect
scale. It rejects a missing level, invalid level, or contradictory
row-scale information. The scientific grouping no longer depends
on whether the row's sensitivity is known or latent.

## Existing worked examples

All four archived tutorial inputs were rerun with the new fast
estimator. Each fit converged.

| Example | Archived μ | Repaired μ | Archived τ | Repaired τ |
|---|---:|---:|---:|---:|
| Infant-directed speech | .482956 | .482956 | .309650 | .309650 |
| Reward × transition | .979641 | .979086 | .760472 | .756120 |
| Visual-search PET benchmark | 1.209912 | 1.209912 | .313835 | .313835 |
| Simulation walkthrough | .375950 | .375855 | .101222 | .101136 |

The tutorial posterior files remain the archived runs identified by
their seeds and source versions. The cloud MetaLab exact-t comparison
already used wider scale integration for large tests; its reported
comparison is not overturned by the package repair. The changes here
improve the general default likelihood used for new fits.

## Reproduce

```sh
python -m pip install ".[bayesian,dev,plots]"
python -m pytest
```

The regression suite includes independent quadrature references for
extreme t and measured-ratio cases, evidence ratios, probability
normalisation, symbolic/numerical parity, actual SMC transport,
and the prior-shift workflow.

### Verification of the package

The cloud validation used Python 3.12.16, NumPy 2.3.5, SciPy 1.18.1,
pandas 3.1.2, PyMC 6.4.0, PyTensor 3.3.8 and pytest 9.2.
The wheel was installed outside the source checkout in separate clean
base and Bayesian/development/plotting environments; dependency checks,
base imports without PyMC, optional imports and a plotting smoke test
succeeded. The pinned tutorial data reproduced the README estimate.

The full integrated 92-test run initially passed 90 tests. The two
remaining strict symbolic parity checks exposed a scalar-precision
issue: PyTensor inferred float32 for exactly representable constants
before computing square roots or log weights. The repaired code uses
double precision for those intermediate operations, preserving the
scientific NumPy calculation. The mixed six-mode fixture's discrepancy
fell from 1.015×10⁻⁷ to approximately 3×10⁻¹⁵ log units.

A complete 36-component Bayesian ensemble also executed with the new
numerical Op on six fixed-scale synthetic studies (100 particles,
two chains per sampled model; the fixed null is analytic). This
small-particle run checks execution and particle/model-summary
construction rather than convergence of a substantive analysis.

Both original parity tests passed after the repair, with their
assertions unchanged. A separate full-graph no-optimisation rerun
also passed both tests in 125 seconds. As an independent check,
all 30 likelihood contributions (six reporting/design rows × five
bias specifications) were evaluated separately in the symbolic
backend and summed; the maximum discrepancy from the combined
numerical likelihood was 4.45×10⁻¹⁵. The standard integrated run
passed the other 90 tests. An independent installed-wheel run
passed all 43 new numerical, sensitivity and transport tests before
the final precision-only repair. The repaired wheel was rebuilt,
installed and checked in both clean environments.

Final tested wheel: `genma-0.1.0-py3-none-any.whl`, 45,633 bytes,
SHA-256
`928bf8238d151184191bb2b576e96e6bb43154b18c4b53bb653119331eb97397`.
On the repaired installed wheel, the descriptive reporting parity and
numerical likelihood Op regressions both passed in 39.65 seconds.
