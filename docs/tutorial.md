# GenMA: a worked example

We will analyse 16 simulated studies of the same outcome in different designs: four independent-group comparisons, eight paired comparisons and four mixed 2×2 designs. We drew each underlying study effect independently from a normal distribution with population mean μ = .45 reference outcome SDs and between-study SD τ = .14. We will fit a random-effects model, average over Bayesian models and use the results to predict a new experiment.

## 1. Prepare the input data

Install GenMA and its optional Bayesian and plotting dependencies:

```sh
python -m pip install -e '.[bayesian,plots]'
```

Each row describes one independent experimental contrast. For example:

| Study | Design | Effective n | Error df | Signed t | Observed κ |
|---|---|---:|---:|---:|---:|
| S01 | Independent groups | 25 | 98 | 1.734 | — |
| S05 | Paired | 30 | 29 | 1.532 | 1.015 |
| S06 | Paired | 35 | 34 | 2.096 | — |
| S13 | Mixed 2×2 | 20 | 78 | 2.342 | .914 |

The effect is a signed contrast of condition means divided by a reference outcome SD (the pooled within-condition SD in this example). For paired and factorial studies, κ is the ratio of the SD of the contrast errors to that reference SD. When a study reports both the signed test and κ, its observed effect is

`d = t × κ / √n_eff`.

For example, S05's effect is 1.532 × 1.015 / √30 = .284. In independent-group contrasts with common pooled variance, κ = 1; two groups of 50 participants give effective n = 25. A paired study's effective n is its participant count. A mixed 2×2 interaction has effective n = 20 for two groups of 40 participants.

S06 reports a paired test, t(34) = 2.096, but not the within-person covariance or the SD of the paired differences relative to the outcome SD. We therefore cannot calculate its κ directly. GenMA learns the distribution of this ratio from the other studies and the prior, and integrates over plausible ratios when estimating the average effect. Three studies in this example have this missing information.

The [complete input CSV](../examples/tutorial/studies.csv) is ready to fit. See [Model and inputs](model.md) for other designs, descriptive-only effects and censored tests. Choose a consistent contrast direction before pooling.

## 2. Estimate the mean effect and heterogeneity

```python
import pandas as pd
from genma import fit_re_mle

studies = pd.read_csv("examples/tutorial/studies.csv")
fit = fit_re_mle(studies)

print(fit["mu_hat"], fit["tau_hat"])
```

The fast fit gives **μ̂ = .376** and **τ̂ = .101**. The estimated mean effect is .376 outcome SDs, and the estimated between-study SD is .101. The default fit includes penalties on the population κ parameters.

## 3. Estimate uncertainty with Bayesian model averaging

```python
from genma.smc import fit_contrast_robma

bayes = fit_contrast_robma(studies, draws=500, chains=2, seed=20261210)

print(bayes["mu_mean"], bayes["mu_lower"], bayes["mu_upper"])
models = bayes["posterior_model_weights"]
print(models.loc[models.has_mu, "model_weight"].sum())
print(models.loc[models.has_tau, "model_weight"].sum())
```

GenMA fits 36 models with sequential Monte Carlo in PyMC, then averages their posteriors using each model's posterior probability. The ensemble includes models with a zero or nonzero population mean, with or without between-study heterogeneity, and with different publication-bias adjustments. The run retains 36,000 jointly weighted posterior particles.

| Quantity | Estimate |
|---|---:|
| Pooled mean effect, μ | .332 |
| 95% credible interval for μ | [0, .445] |
| Mean between-study SD, τ | .070 |
| Posterior probability of nonzero mean | 96.8% |
| Posterior probability of heterogeneity | 56.3% |

The unadjusted Bayesian random-effects model gives a mean of .372 [95% credible interval .278, .472], close to the fast estimate. The ensemble mean is .332 because it also assigns posterior weight to the null, common-effect and publication-bias models. With 3.2% probability on the exact null, the lower endpoint of the model-averaged 95% interval is zero even though the posterior probability of a nonzero effect is high.

![Study effects and model-averaged mean](../examples/tutorial/study-effects.png)

*Observed outcome-standardised contrasts for the studies with complete information, together with the estimated pooled mean and its 95% credible interval. Test-only studies also contributed to estimation.*

![Posterior evidence for the effect, heterogeneity and bias-model families](../examples/tutorial/model-probabilities.png)

## 4. Predict a replication

Suppose a prospective replication recruits 60 participants in a paired design, with correlation .70 between equal-variance conditions. Its κ is √[2(1−.70)] = √.6.

```python
import numpy as np
from genma import predict_replication

rep = predict_replication(
    bayes, "paired", n_eff=60, df=59, kappa=np.sqrt(.6),
    predictive_draws=30000, seed=20261210
)
print(rep["delta_interval"], rep["assurance"])
```

The 95% predictive interval for the new study's underlying effect is [0, .590], with a median of .346. The probability of a significant two-sided result at α = .05 is **83.4%** (82.6% positive and 0.8% negative).

![Posterior distribution of the mean, predictive distribution of the future effect and predicted test statistic](../examples/tutorial/posterior-prediction.png)

The smooth curves show the continuous part of each probability distribution; their areas reflect its probability. The separate bars give the posterior probabilities of an exactly zero mean or future effect. The posterior for μ describes uncertainty about the average effect across studies. The predictive distribution for δ describes the underlying effect in a new study; it can be wider because underlying effects vary as well. The predicted signed t statistic additionally includes sampling uncertainty. Predictive assurance integrates these sources of uncertainty to compute the probability of significance in the future unselected study.

## Reproduce the tutorial

The complete [example script](../examples/tutorial.py) generates the study data from participant-level simulations, fits both estimators and saves the results, model weights, posterior and predictive draws. The 16-study input, simulation truth, numerical summaries and plots are saved in [examples/tutorial](../examples/tutorial/).

```sh
python examples/tutorial.py
python examples/tutorial_plots.py  # regenerate plots after running the fit
```

The two independent SMC chains gave model-averaged means of .335 and .332, and nonzero-effect probabilities of 96.9% and 96.8%. The [model weights](../examples/tutorial/model_weights.csv) retain each chain's terminal marginal-likelihood estimate. The full run used 500 particles in each of two chains for each of 36 models; [results.json](../examples/tutorial/results.json) records the software versions and numerical summaries.

For method calibration across repeated simulated samples, see the [validation report](validation.md).
