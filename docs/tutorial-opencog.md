# OpenCogData: model-based choice in a two-step task

In the two-step reinforcement-learning task, people make a choice that leads probabilistically to a second choice state where they may receive a reward. Reward can encourage repeating a previous choice. Model-based planning predicts that this tendency changes with the structure of the transition: rewards after common transitions encourage staying, whereas rewards after rare transitions encourage switching.

We estimate the reward × transition interaction in first-stage stay probability across five independent cohorts (391 participants), from four papers catalogued in [OpenCogData](https://nimh-dsst.github.io/OpenCogData/about/). The four-condition covariance summaries let us reconstruct the signed interaction and its error SD.

## 1. Load the cohorts

The [input data](../examples/opencog_tutorial/studies.csv) contain the reward × transition interaction from five cohorts. Each participant contributes choice probabilities in four conditions: rewarded/common, rewarded/rare, unrewarded/common and unrewarded/rare. The interaction compares the effect of reward on choice repetition after common and rare transitions.

Study-level means and covariance matrices provide both the signed test and its error ratio, κ (the contrast-error SD relative to the outcome SD). The magic-carpet task has a noticeably larger interaction than the other variants.

## 2. Estimate the average effect

From the repository root:

```python
import pandas as pd
from genma import fit_re_mle

studies = pd.read_csv("examples/opencog_tutorial/studies.csv")
cols = ["design", "n_eff", "df", "t", "khat"]
fit = fit_re_mle(studies[cols])
print(fit["mu_hat"], fit["tau_hat"])
```

The saved fast fit (penalised maximum likelihood) estimates mean interaction μ = **0.980** outcome SDs and between-study SD τ = **0.760**. The estimated median population error ratio is 1.519. The updated likelihood returns μ = .979 and τ = .756 for these inputs (see [numerical validation](numerical-likelihood.md#existing-worked-examples)). The comparison below uses the saved results.

## 3. Model-average over scientific and bias models

```python
from genma.smc import fit_contrast_robma

bayes = fit_contrast_robma(studies[cols], draws=500, chains=2, seed=20261211)
print(bayes["mu_mean"], bayes["mu_lower"], bayes["mu_upper"])
```

The 36-model ensemble uses two independent SMC chains per model, 500 posterior particles each, with default priors and quadrature. It returns an effect-scale posterior incorporating model uncertainty.

| Quantity | Result |
|---|---:|
| Model-averaged mean interaction μ | 0.281 |
| 95% credible interval | [−0.085, 0.862] |
| Posterior probability of nonzero μ | 67.0% |
| Mean between-study SD τ | 0.213 |
| 95% credible interval for τ | [0, 0.782] |
| Posterior probability of heterogeneity | 61.1% |

The posterior assigns 33.0% probability to an exactly zero population mean, shown separately from the continuous density.

## 4. Compare with conventional meta-analysis

All five cohorts provide sufficient covariance information to reconstruct the same outcome-standardised reward × transition interaction and its estimated sampling variance. We fit a conventional inverse-variance random-effects model to those reconstructed effects.

Conventional REML starts with extracted outcome-standardised effects and estimated sampling variances and fits a normal random-effects likelihood. GenMA's fast estimator instead fits the original signed tests and reported covariance information using their design-specific sampling distributions, with default penalties on the population κ parameters. Both methods target the same underlying mean and between-study SD. The difference between maximum likelihood and restricted maximum likelihood also affects the heterogeneity estimate. With complete reports the estimates can be very similar. GenMA can also use tests reported without covariance information or as significance statements.

| Method | Mean interaction μ | 95% interval | Between-study SD τ |
|---|---:|---:|---:|
| Conventional REML | .998 | [−.291, 2.288] | .907 |
| GenMA fast fit (penalised ML) | .980 | — | .760 |
| GenMA Bayesian random effects, unadjusted | .777 | [.303, 1.305] | .517 |
| GenMA Bayesian model averaging | .281 | [−.085, .862] | .213 |

The conventional estimate uses R's metafor with REML and a Knapp–Hartung confidence interval; its normal-approximation confidence interval is [.162, 1.834]. Bayesian intervals are 95% credible intervals.

![Study-level reward by transition interactions and pooled REML and GenMA estimates](../examples/opencog_tutorial/effects.png)

The two unadjusted likelihood estimates are almost identical, close to one outcome SD. The Bayesian random-effects estimate is smaller under the priors for effect and heterogeneity. Model averaging reduces it further: the largest interaction (3.112 outcome SDs) came from the 24-person magic-carpet task, while the other four ranged from .465 to .786. That large effect in a small study favours PET/PEESE models of an association between effect and precision. Differences in task instructions and structure could also account for the association.

See the [comparison methods and reproducible code](frequentist-comparison.md) for the covariance-based sampling variances and the conventional fit.

## 5. Predict a new experiment

Use the posterior to ask about a similar new within-person 2 × 2 experiment with 100 participants, letting its κ vary according to the learned distribution:

```python
from genma import predict_replication

prediction = predict_replication(bayes, "within_2x2",
                                 n_eff=100, df=99,
                                 predictive_draws=30_000, seed=20261211)
print(prediction["assurance"])
print(prediction["delta_interval"])
```

A new study has a **56.6%** posterior predictive probability of a significant two-sided test at α = .05. Its underlying effect has median 0.328 and a 95% predictive interval [−0.629, 1.182] outcome SDs. The interval for a fresh study's true effect is wider than the interval for the population mean because study effects vary.

![Posterior effect density and predictive distribution of a new test](../examples/opencog_tutorial/prediction.png)

## Reproduce the analysis

```sh
python -m pip install -e '.[bayesian,plots]'
python examples/opencog_tutorial/run.py
```

The [script](../examples/opencog_tutorial/run.py) downloads and verifies the pinned archive CSV, extracts only these five cohorts, computes their signed tests and κ values and fits both models. Pass a local copy of the same pinned archive with `--archive`. It saves the [numerical results](../examples/opencog_tutorial/results.json), [model weights](../examples/opencog_tutorial/model_weights.csv), weighted joint posterior particles and predictive draws. Once the fit has generated its draw files, redraw the figures with `python examples/opencog_tutorial/plot.py`.

## Data and methods

### Cohort selection and effect reconstruction

The public [2 × 2 covariance archive](https://brain-body-cognition.github.io/outputs/covariance-matrices-2x2/) includes means, SDs and six correlations for each repeated-measures matrix. We use the following cohorts:

- [Decker et al. (2016)](https://doi.org/10.1177/0956797616639301) and [Potter et al. (2017)](https://doi.org/10.1016/j.dcn.2016.10.005), data from the Hartley lab’s [published reanalysis repository](https://github.com/hartleylabnyu/online_two_step_replication).
- [Feher da Silva & Hare (2020)](https://nimh-dsst.github.io/OpenCogData/da-silva-hare-2020/), two task variants: magic carpet and spaceship.
- [Seow et al. (2021)](https://nimh-dsst.github.io/OpenCogData/seow-et-al-2021/), two-step behavioural data collected with EEG.

The interaction is the reward-related change in stay probability following a common transition minus the change following a rare transition. Original source code and raw-data reconstruction establish that the archive’s common and rare labels are reversed for Decker and Potter; their signs are harmonised on import. [See the source audit, including matrix IDs and raw-data cross-checks](../examples/opencog_tutorial/provenance.md).

For the four cells in rewarded/common, rewarded/rare, unrewarded/common, unrewarded/rare order, define the contrast vector $c=(1,-1,-1,1)$. Write $S$ for the participant-level sample covariance matrix and $s_{ref}$ for the RMS of the four outcome SDs. The observed standardised interaction is $d=(c^\top\bar{x})/s_{ref}$; its error ratio is $\hat\kappa=\sqrt{c^\top Sc}/s_{ref}$, and the signed test is $t=\sqrt n\,d/\hat\kappa$. The sample size is the number of people, not the number of trials or cells.

| Cohort | n | Signed t | κ̂ | Interaction (outcome SDs) |
|---|---:|---:|---:|---:|
| Decker (2016) | 80 | 4.314 | 1.144 | 0.552 |
| Potter (2017) | 74 | 4.250 | 1.591 | 0.786 |
| da Silva (2020), magic carpet | 24 | 6.483 | 2.352 | 3.112 |
| da Silva (2020), spaceship | 21 | 1.376 | 1.548 | 0.465 |
| Seow (2021) | 192 | 5.220 | 1.513 | 0.570 |

The two independent SMC-chain summaries gave mean interactions 0.278 and 0.275, and effect-inclusion probabilities 66.9% and 67.0%; the maximum difference in terminal log marginal likelihood across chains was 0.212. The saved results contain both chain summaries.
