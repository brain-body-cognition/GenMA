# PET case: visual search and probabilistic cueing

People find a target faster in parts of a display where it has often appeared before. How large is this learned search advantage, and how much of it survives adjustment for publication bias?

[Giménez-Fernández et al. (2022)](https://doi.org/10.3758/s13423-021-02025-5) synthesised 42 experiments from 23 articles on probabilistic cueing. [Lindsay (2026), *Publication Bias Corrections Fail for Within-Participant Standardised Mean Differences*](https://github.com/shanelindsay/pet/blob/81380c6c290d2ed28c0870610b73dd295dd52210/manuscript/manuscript.qmd) reanalysed the biased-training phase in Study 2 of the methods manuscript. The apparent publication-bias correction changes dramatically with the choice of standard error.

## 1. Load the studies

The [input data](../examples/pet_tutorial/studies.csv) contain one contrast for each experiment, with sample sizes from 8 to 81. The contrast compares performance for targets in frequently versus rarely targeted locations, signed so that larger values mean a search advantage for the frequent locations.

The published meta-analysis standardises each effect by the SD of the within-participant differences (Cohen's *d*<sub>z</sub>). We preserve that scale so every method estimates the same quantity. Define each person's difference as the outcome in a one-sample analysis; the paired test is expressed as *t* = *d*<sub>z</sub>√*n*. The original source reports these tests. The ratio of contrast SD to reference SD is one on the difference-score scale. This is different from standardising by the SD of the condition scores, which would require the within-person covariance.

```python
import pandas as pd
from genma import fit_re_mle

studies = pd.read_csv("examples/pet_tutorial/studies.csv")
fit = fit_re_mle(studies[["design", "n_eff", "df", "t"]])
print(fit["mu_hat"], fit["tau_hat"])
```

The unadjusted GenMA fit estimates an average search advantage of **1.210 difference-score SDs**, with a between-study SD of .314. The conventional REML estimate is 1.194, virtually the same.

## 2. Why conventional publication-bias corrections differ

PET and PEESE regress the observed effect on its standard error or squared standard error. In these paired studies the conventional estimated variance is

`v = 1/n + d_z²/(2n)`.

A larger observed effect mechanically produces a larger estimated standard error, even at the same sample size. Consequently, the conventional regression can attribute a relationship created by the effect-size calculation to small-study effects or selective publication.

[Pustejovsky and Rodgers (2019)](https://doi.org/10.1002/jrsm.1332) proposed a modified standard error for testing funnel-plot asymmetry of independent-groups standardised mean differences, removing the dependence on the observed effect. The PET paper adapts this approach to paired difference-score standardised effects: the modified SE is 1/√*n*. It uses this as the precision predictor in the regressions and in the PET/PEESE components of RoBMA, retaining the conventional sampling variance in the normal likelihood. GenMA instead models the original signed tests with their noncentral-*t* sampling distribution. Its PET/PEESE components use the same effect-independent precision to shift the test's noncentrality.

## 3. Estimate the effect with Bayesian model averaging

```python
from genma.smc import fit_contrast_robma

bayes = fit_contrast_robma(studies[["design", "n_eff", "df", "t"]],
                          draws=750, chains=2, seed=20261210)
print(bayes["mu_mean"], bayes["mu_lower"], bayes["mu_upper"])
```

The model-averaged mean search advantage is **1.089 difference-score SDs**, with a 95% credible interval [.625, 1.314]. The posterior probability of a nonzero average effect is 99.86%, and the estimated between-study SD is .336 [.208, .505]. The posterior model probabilities are 22.7% for no adjustment, 40.7% for selection models, 19.6% for PET and 17.1% for PEESE.

## 4. Compare the estimates

All methods below use the same 42 experiments on the difference-score standardised scale. The PET-paper estimates are the saved numerical outputs from its Study 2 analysis; the GenMA estimates come from the fitted model above.

| Method | Mean search advantage | 95% interval |
|---|---:|---:|
| Conventional REML | 1.194 | [1.065, 1.323] |
| PET–PEESE, conventional | .853 | [.688, 1.018] |
| PET–PEESE, modified SE | 1.056 | [.788, 1.324] |
| PET–PEESE, variance-stabilised | 1.055 | [.822, 1.307] |
| RoBMA, conventional | .707 | [0, 1.007] |
| RoBMA, modified SE | 1.070 | [.817, 1.253] |
| GenMA maximum likelihood | 1.210 | — |
| GenMA Bayesian random effects, unadjusted | 1.202 | [1.061, 1.342] |
| GenMA Bayesian model averaging | 1.089 | [.625, 1.314] |

The conventional frequentist intervals are confidence intervals; the RoBMA and GenMA Bayesian intervals are credible intervals. All three PET–PEESE variants selected PEESE; the variance-stabilised estimate has been back-transformed to the same effect scale.

![Study effects and pooled estimates from the PET paper and GenMA](../examples/pet_tutorial/effects.png)

In the PET reanalysis, changing the precision predictor reduces RoBMA's posterior weight on PET/PEESE from 98.8% to 2.4%, shifting much of the weight to selection models. The conventional-SE RoBMA fit has a recorded convergence warning; the modified fit does not.

The GenMA model-averaged estimate is close to modified-SE RoBMA's, but its credible interval is wider. Modified-SE RoBMA assigns 95.6% probability to selection models, while GenMA assigns only 40.7%. GenMA's PET models estimate smaller effects than its selection models, so the difference in model probabilities contributes to its greater uncertainty.

| Model family | GenMA probability | RoBMA (modified SE) probability | GenMA mean effect | GenMA 95% credible interval |
|---|---:|---:|---:|---:|
| No adjustment | 22.66% | 1.95% | 1.202 | [1.061, 1.342] |
| Selection | 40.66% | 95.64% | 1.163 | [.982, 1.320] |
| PET | 19.56% | 1.24% | .875 | [.386, 1.218] |
| PEESE | 17.13% | 1.17% | .997 | [.726, 1.212] |

The archived RoBMA results contain these family probabilities and the overall effect posterior, but no separate effect summaries for each family.

Differences between the four family means account for 49% of GenMA's posterior variance. Reweighting the saved GenMA draws to match RoBMA's family probabilities narrows the credible interval from [.621, 1.315] to [.954, 1.320]. This isolates the influence of model probabilities; the remaining differences reflect the models, likelihoods and priors. Conventional RoBMA also assigns 2.65% probability to an exactly zero effect, so its 95% credible interval reaches zero.

## 5. Predict a new experiment

For a new paired experiment with 40 participants, the posterior gives a predictive distribution of the underlying difference-score effect and of its signed test statistic.

```python
from genma import predict_replication

prediction = predict_replication(
    bayes, "one_sample", n_eff=40, df=39,
    predictive_draws=30000, seed=20261211
)
print(prediction["assurance"])
```

Predictive assurance is **96.5%**: the probability that the new experiment's two-sided test is significant at the 5% level. Its underlying search advantage has median 1.093 and a 95% predictive interval [.294, 1.832] difference-score SDs. This captures both uncertainty about the average effect and variation between experiments.

![Posterior effect distributions and prediction of a new paired test](../examples/pet_tutorial/prediction.png)

## Reproduce the analysis

```sh
python -m pip install -e '.[bayesian,plots]'
python examples/pet_tutorial/run.py
```

The [script](../examples/pet_tutorial/run.py) refits GenMA and independently verifies the paper's conventional REML estimate and confidence interval against the included study data. The RoBMA and PET–PEESE estimates are saved outputs from the PET paper rather than new runs, so no R RoBMA or JAGS installation is needed. The [results](../examples/pet_tutorial/results.json) record all GenMA estimates and independent-chain summaries, and the run writes weighted joint posterior and predictive draws.

## Data and methods

### Estimand and study design

The original meta-analysis preferred reaction time when available, using accuracy or other performance measures where appropriate. Each experiment contributes its biased-phase contrast only; the separately reported unbiased-phase contrast uses the same experiment and is outside this analysis. The 42 experiment IDs represent 23 articles. As in the PET paper, the present model treats these experiment-level contrasts as independent; potential shared effects among different experiments in the same article are a separate modelling extension.

The original [OSF data workbook](https://osf.io/xejh7/) supplies Cohen's *d*<sub>z</sub> and the corresponding F or t test. Across all 42 rows the test reconstructed from the archived d_z and sample size agrees with the archived signed t (or signed √F) within .01. We use the archived error degrees of freedom: 36 are n−1, five are n−2, and one recorded test is F(1,21) with n=21. We retain the original recorded degrees of freedom and the source's effect standardisation.

A paired raw-score standardised effect would need separate condition SDs and their correlation to estimate the error ratio κ. Since the released data are difference-score standardised, the one-sample model preserves the common test-aligned estimand.

### Source files

- Original research: Giménez-Fernández, T., Luque, D., Shanks, D. R., & Vadillo, M. A. (2022). *Is probabilistic cuing of visual search an inflexible attentional habit? A meta-analytic review*. Psychonomic Bulletin & Review, 29, 521–529. [DOI](https://doi.org/10.3758/s13423-021-02025-5), [CC BY 4.0 data archive](https://osf.io/xejh7/).
- PET methods manuscript and prepared release, pinned commit [81380c6](https://github.com/shanelindsay/pet/tree/81380c6c290d2ed28c0870610b73dd295dd52210): [study data](https://github.com/shanelindsay/pet/blob/81380c6c290d2ed28c0870610b73dd295dd52210/release/data/probabilistic_cuing.csv), [frequentist saved results](https://github.com/shanelindsay/pet/blob/81380c6c290d2ed28c0870610b73dd295dd52210/release/outputs/reanalysis/study2_empirical_vst.csv), [RoBMA saved results](https://github.com/shanelindsay/pet/blob/81380c6c290d2ed28c0870610b73dd295dd52210/release/outputs/reanalysis/study2_robma_saved.csv), [case summary](https://github.com/shanelindsay/pet/blob/81380c6c290d2ed28c0870610b73dd295dd52210/release/outputs/reanalysis/study2_cases.csv). The [local excerpts](../examples/pet_tutorial/) preserve the exact numerical results for this case.

The full GenMA model set comprises 36 models, with 750 particles in each of two SMC chains for each sampled model (52,501 particles including one analytically evaluated null model). The independent chain estimates of the model-averaged mean were 1.085 and 1.089; the largest difference in terminal log marginal likelihood was .324.
