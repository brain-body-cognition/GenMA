# Conventional random-effects comparison

The worked tutorials compare GenMA with conventional inverse-variance random-effects meta-analysis using R's [metafor](https://wviechtb.github.io/metafor/) (version 5.0.1 in these runs). Both methods target the signed experimental contrast in reference outcome standard deviations.

## Effect-size inputs

For each complete report we calculate the observed effect as

`d = t × κ̂ / √n_eff`.

We use the uncorrected sample standardised effect to match the reference scale of the tutorial. The conventional model treats the effect's sampling variance as known after estimating it from the reported data. Using a first-order Normal-data approximation, its variance includes the uncertainty in both the sample contrast and the reference SD:

`v = κ̂²/n_eff + d² R/(2 df)`.

Here R = 1 for common-variance independent groups, for which the pooled sample variance has a chi-square sampling distribution. For repeated observations, R = tr(S²)/tr(S)², using the sample covariance matrix S. This follows from the Wishart variance of the reference variance, tr(S)/p, and the independence of the sample mean and covariance under Normal sampling. For equal-variance paired observations with correlation r, R = (1+r²)/2, giving the usual first-order variance contribution d²(1+r²)/(4 df).

The input uses reported condition SDs and recovered covariance from the MetaLab rows, and the full four-condition covariance matrices for OpenCogData. There is no assumed common correlation or additional Hedges correction. The sign corrections for two OpenCogData contrasts are those established in the [source audit](../examples/opencog_tutorial/provenance.md).

## Models and uncertainty

```r
library(metafor)
fit <- rma.uni(yi, vi, data=studies, method="REML", test="knha")
```

The conventional estimate is REML with a Knapp–Hartung confidence interval (the normal-approximation interval is also saved). GenMA's fast estimator fits the generative likelihood for reported tests and covariance information, with default penalties on the population κ parameters. The Bayesian estimates integrate parameter uncertainty; the model-averaged variant also integrates uncertainty about the presence of an effect, heterogeneity and publication-bias adjustments.

All six MetaLab studies and all five OpenCogData cohorts provide sufficient covariance information to reconstruct the observed effects and sampling variances. Each comparison uses exactly the same studies across all methods.

## Reproduce the comparison

Install R and metafor, alongside the Python Bayesian and plotting extras:

```r
install.packages("metafor")
```

```sh
python -m pip install -e '.[bayesian,plots]'
python examples/frequentist_comparison/run.py
python examples/frequentist_comparison/check.py
```

The [analysis script](../examples/frequentist_comparison/run.py) verifies the pinned source files, computes observed effects and sampling variances, and calls [metafor](../examples/frequentist_comparison/reml.R) on the same studies used in the GenMA tutorials. The Bayesian results are reused from the tutorials. The [saved outputs](../examples/frequentist_comparison/) include all input effects and variances and frequentist confidence intervals. The tutorials generate the combined forest figures using these inputs. Posterior draws and model weights remain in the tutorial folders.
