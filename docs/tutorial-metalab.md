# MetaLab: infant-directed speech preference (six-study numerical benchmark)

Do infants look longer towards infant-directed speech (IDS) than adult-directed speech (ADS)? Six studies from the [MetaLab infant-directed speech preference dataset](https://langcog.github.io/metalab/explorer.html?dataset=idspref) compared looking times for these forms of speech. Some compared independent groups of infants, while others measured the same infants in both conditions. We estimate the average difference in looking time and variation between studies in reference outcome SDs, with positive differences indicating a preference for IDS. We also predict the probability that a future experiment will detect a preference.

This numerical benchmark uses six studies with reconstructed effect-scale inputs. The [five-study HaRD example](hard-roundtrip.md) illustrates the same scientific question in the archive format, excluding Robertson et al. (2013) because pairing metadata in its frozen source copy are ambiguous. The examples use different subsets and should not have identical estimates.

## 1. Load the studies

The [input data](../examples/metalab_tutorial/studies.csv) give each study's design, sample size, signed test statistic and the SD of the contrast relative to the outcome SD (κ).

## 2. Fit the mean effect

From the repository root:

```python
import pandas as pd
from genma import fit_re_mle

studies = pd.read_csv("examples/metalab_tutorial/studies.csv")
fit = fit_re_mle(studies[["design", "n_eff", "df", "t", "khat"]])

print(fit["mu_hat"], fit["tau_hat"])
```

The fast random-effects fit estimates μ = 0.483 and τ = 0.310. In the unadjusted model, this corresponds to an average preference of about half an outcome SD, with appreciable variation between studies.

## 3. Estimate Bayesian uncertainty

```python
from genma.smc import fit_contrast_robma

posterior = fit_contrast_robma(
    studies[["design", "n_eff", "df", "t", "khat"]],
    draws=500, chains=2, seed=20261210,
)
print(posterior["mu_mean"], posterior["mu_lower"], posterior["mu_upper"])
```

The 36-model Bayesian ensemble uses 500 particles in each of two SMC chains per model (36,000 retained particles). Models vary in whether a mean effect or heterogeneity is included and in their publication-bias adjustment.

| Quantity | Result |
|---|---:|
| Model-averaged mean preference μ | 0.275 |
| 95% credible interval for μ | [−0.009, 0.708] |
| Posterior probability of a nonzero mean effect | 70.4% |
| Mean between-study SD τ | 0.339 |
| 95% credible interval for τ | [0, 0.709] |
| Posterior probability of heterogeneity | 92.0% |

The posterior mean is smaller than the unadjusted estimate. The posterior combines a continuous distribution with 29.6% probability assigned to the exact zero-effect model. The density figure below shows the exact-zero mass separately from the smooth distribution of nonzero effects. No bias adjustment receives 49.4% of the posterior model probability, selection models 21.0%, PET 19.7%, and PEESE 9.9%.

## 4. Compare with conventional meta-analysis

All methods use the same six studies, effect direction and reference outcome scale.

Conventional REML starts with extracted outcome-standardised effects and estimated sampling variances and fits a normal random-effects likelihood. GenMA's fast estimator instead fits the original signed tests and reported covariance information using their design-specific sampling distributions, with default penalties on the population κ parameters. Both methods target the same underlying mean and between-study SD. The difference between maximum likelihood and restricted maximum likelihood also affects the heterogeneity estimate. With complete reports the estimates can be very similar. GenMA can also use tests reported without covariance information or as significance statements.

| Method | Mean effect μ | 95% interval | Between-study SD τ |
|---|---:|---:|---:|
| Conventional REML | .447 | [−.003, .897] | .308 |
| GenMA fast fit (penalised ML) | .483 | — | .310 |
| GenMA Bayesian random effects, unadjusted | .443 | [.092, .774] | .332 |
| GenMA Bayesian model averaging | .275 | [−.009, .708] | .339 |

The conventional estimate uses R's metafor with REML and a Knapp–Hartung confidence interval; its normal-approximation confidence interval is [.127, .767]. All effect sizes are on the same uncorrected outcome scale. The Bayesian intervals are 95% credible intervals; the fast estimator returns point estimates.

![Study effects and pooled REML and GenMA estimates](../examples/metalab_tutorial/study-effects.png)

The three unadjusted estimates are similar, at about .44 to .48 outcome SDs. The model-averaged estimate is smaller because it includes zero-effect and publication-bias models.

See the [comparison methods and reproducible code](frequentist-comparison.md) for the sampling-variance calculation, interval definitions and the conventional fit.

## 5. Predict a new experiment

Suppose we run a new paired study with 40 infants, with a contrast-error SD equal to the reference outcome SD (κ = 1).

```python
from genma import predict_replication

prediction = predict_replication(
    posterior, "paired", n_eff=40, df=39, kappa=1.0,
    predictive_draws=30000, seed=20261211,
)
print(prediction["assurance"])
```

For a future paired study with 40 infants and κ = 1, the posterior predictive probability of a significant two-sided test at α = .05 is **58.9%**. That includes 48.4% probability of a significant preference for IDS and 10.4% of a significant preference for ADS. The future study’s true effect has median 0.313 and a 95% predictive interval [−0.689, 1.131] outcome SDs. This is wider than the credible interval for μ because it represents both uncertainty in the pooled mean and variation between experiments.

![Posterior mean and new study effects alongside the predicted test statistic](../examples/metalab_tutorial/posterior-prediction.png)

## Reproduce this tutorial

```sh
python -m pip install -e '.[bayesian,plots]'
python examples/metalab_tutorial/run.py
```

[Results JSON](../examples/metalab_tutorial/results.json) includes sampling settings and chain-specific results. The run also saves [model weights](../examples/metalab_tutorial/model-weights.csv), compressed joint posterior and predictive draws, and both plots. Supply `--source /path/to/infant_directed_speech_preference.csv` to use a local copy of the same pinned dataset.

## Data and methods

### Effect reconstruction and study selection

The independent-groups and paired designs use the same outcome scale, but generate their test statistics differently:

- Independent groups: effective sample size is `1/(1/n1 + 1/n2)` and error degrees of freedom are `n1+n2−2`. The pooled contrast-error and outcome SDs are the same under the common-variance model, so κ=1.
- Paired: effective sample size is the number of infants. With condition SDs s1, s2 and a sample correlation r, the contrast SD is `sqrt(s1² + s2² − 2*r*s1*s2)`. Divide by the RMS condition SD, `sqrt((s1²+s2²)/2)`, to obtain the observed κ. If both a signed paired t and the raw mean difference are coded, the contrast SD can instead be reconstructed as `mean_difference * sqrt(n) / t`.

| Source | Design | Effective n | Error df | Signed t | Observed κ |
|---|---|---:|---:|---:|---:|
| Cooper & Aslin (1994) | Independent groups | 5 | 18 | 0.57 | 1 (fixed) |
| Droucker et al. (2013) | Paired | 22 | 21 | 1.44 | 0.940 |
| Hayashi et al. (2001) | Paired | 24 | 23 | 5.60 | 0.678 |
| Robertson et al. (2013) | Paired | 9 | 8 | 2.52 | 0.447 |
| Singh et al. (2002) | Paired | 13 | 12 | 3.72 | 1.352 |
| Newman (unpublished) | Paired | 24 | 23 | −0.03 | 0.955 |

This snapshot contains 117 coded effects from 32 publications or reports. We selected native-language looking-time comparisons in typically developing infants with a coded t, retaining the first eligible source row per publication. The codebook identifies samples by design and sample-group codes; using one row per publication avoids counting repeated ages and experimental conditions separately.

We excluded Jusczyk (1992), which compares prosodic-coincidence effects, and Wang (2017), whose coded means, SDs, sample size and t in row 110 imply an impossible paired correlation. Newman's unpublished report describes 24 infants with different ages and means from the published Newman and Hussain (2006) samples (30 infants each) and has a separate source identifier. It is the only Newman report included.

Sample ages range from roughly one to eight months. Cooper's speech stimuli were spectrally filtered, and Singh's comparison also varies affect, so the pooled estimate covers a range of stimulus and study methods.

The [prepared rows](../examples/metalab_tutorial/studies.csv) record the original identifiers, citations, age, reporting mode and transformed statistics. The [extraction and analysis script](../examples/metalab_tutorial/run.py) downloads the pinned source, verifies its SHA-256 and reconstructs κ from the non-imputed correlation field or coded mean difference, t and condition SDs. It checks sign and covariance feasibility. Where condition means were coded, t's sign agrees with IDS−ADS. The source-based paired t for Robertson is independently confirmed by the [published article](https://doi.org/10.1044/1092-4388(2012/12-0110)). The [Outters et al. (2020) paper](https://doi.org/10.1111/infa.12334) reports t(18)=4.48 for its IDS-first cohort. Its coded record lacks the SD information needed to calculate the outcome-scale effect and variance, so this example uses the other six complete reports. The [simulation tutorial](tutorial.md) illustrates incorporating a study with missing covariance information.

The two SMC-chain summaries gave pooled means 0.276 and 0.275 and effect-inclusion probabilities 70.8% and 69.9%; the maximum difference in terminal log marginal likelihood across chains was 0.262.

### Data source and attribution

Source: [MetaLab, infant-directed speech preference](https://langcog.github.io/metalab/explorer.html?dataset=idspref), curated by Alejandrina Cristia; [pinned public CSV](https://github.com/langcog/metalab/blob/52626ac65c93436afe6a774615a24735e4c860d1/resources/csv/infant_directed_speech_preference.csv), repository commit `52626ac65c93436afe6a774615a24735e4c860d1`. MetaLab distributes datasets under [CC BY 4.0](https://langcog.github.io/metalab/about.html#license), unless otherwise noted. Only the selected, transformed aggregate records are redistributed here. The original dataset is based on Dunst, Gorman, & Hamby (2012), *Preference for infant-directed speech in preverbal young children*, Center for Early Literacy Learning, 5(1), and was extended through MetaLab and the [Zettersten et al. (2024) synthesis](https://doi.org/10.1162/opmi_a_00134). See also [Tsuji, Bergmann, & Cristia (2014)](https://pubmed.ncbi.nlm.nih.gov/26186116/) and [Bergmann et al. (2018)](https://doi.org/10.1111/cdev.13079) for the MetaLab framework.
