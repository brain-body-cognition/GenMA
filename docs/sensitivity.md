# Sensitivity to design information

GenMA separates the effect in reference-outcome SD units, δ, from the
study's sensitivity ratio κ. In an exact paired t report,
the noncentrality is δ√n / κ. A test on its own is therefore informative about δ/κ; it cannot identify δ
and κ separately.
Reports with both the test and an observed sensitivity ratio help constrain
the population distribution of κ.

Both the fast estimator and the Bayesian ensemble report
`n_paired_kappa_measured`, `n_paired_kappa_latent`, and `n_kappa_fixed`.
The first count includes paired reports with a measured or algebraically
reconstructed κ from compatible statistics. The second includes paired
reports with no observed κ. Fixed-scale rows have κ=1 by definition and are
not measured paired ratios. Analogous counts are available for within-2×2
contrasts (`n_within_2x2_kappa_measured`, `n_within_2x2_kappa_latent`).

## Prior shifts for test-only reports

The following small synthetic example contains only paired t statistics.
Fit the same data with three centres for the sensitivity hyperprior:

```python
import pandas as pd
from genma import fit_re_mle, fit_kappa_prior_sensitivity

studies = pd.DataFrame({
    "design": ["paired"] * 8,
    "n_eff": [40] * 8,
    "df": [39] * 8,
    "t": [2.4, 2.7, 3.2, 2.5, 3.1, 2.8, 3.0, 2.9],
})

fit = fit_re_mle(studies)
print(fit["n_paired_kappa_measured"], fit["n_paired_kappa_latent"])
print(fit_kappa_prior_sensitivity(studies)[
    ["prior_shift", "prior_m_mean", "mu_hat", "tau_hat", "paired_median_kappa"]
])
```

The default shifts are −1, 0 and +1 on the logit scale
η = logit(κ²/4) for paired designs. Each changes the centre of the existing
empirical prior on the population mean η; the hyperprior spread,
likelihood, and all other fitting settings stay the same. Use
`kappa_class="within_2x2"` for factorial contrasts (η = logit(κ²/16)).
For alternative centres, pass a tuple of shifts explicitly. In the synthetic
example, the fitted mean effect changes substantially with the prior:

| Shift | Prior centre η | Mean effect | Median κ |
| ---: | ---: | ---: | ---: |
| −1 | −2.47 | 0.251 | 0.559 |
| 0 | −1.47 | 0.388 | 0.865 |
| +1 | −0.47 | 0.556 | 1.240 |

All three fits use the same eight observed tests and have zero measured
sensitivity ratios.

For model-averaged Bayesian uncertainty, use the same command with
`method="bayesian"`. It fits the complete ensemble under each prior
using the specified seed, and returns posterior means, intervals and
model probabilities:

```python
sensitivity = fit_kappa_prior_sensitivity(
    studies, method="bayesian", seed=20261209,
    fit_kwargs={"draws": 750, "chains": 2},
)
print(sensitivity[["prior_m_mean", "mu_mean", "mu_lower", "mu_upper"]])
```

This is three full ensemble fits. Inspect the posterior changes together
with the measured/latent counts. In a literature with few or no measured
ratios, the outcome-scale effect can depend materially on plausible
differences in the prior centre even when the tests strongly constrain
the ratio δ/κ.

## Comparing two scientific designs

The optional transport Bayes factor compares a common effect with
different effects at two explicitly named scientific moderator levels.
Declare the outcome contrast and reference SD shared by both groups.
One-sample difference-score SDs and marginal-condition SDs are not
automatically a common scale.

```python
from genma.smc import fit_design_transport_bf

# Two synthetic protocol groups, on the same participant-score SD scale.
protocol_studies = pd.DataFrame({
    "design": ["one_sample"] * 6,
    "n_eff": [40] * 6,
    "df": [39] * 6,
    "t": [2.4, 2.7, 2.6, 3.2, 3.3, 3.5],
    "protocol": ["A"] * 3 + ["B"] * 3,
    "effect_scale": ["target contrast / participant score SD"] * 6,
})
transport = fit_design_transport_bf(
    protocol_studies,
    moderator_col="protocol",
    levels=("A", "B"),
    common_effect_scale="target contrast / participant score SD",
)
print(transport["BF10_moderation"], transport["delta_design_mean"])
```

The second level minus the first defines the shift δ_design.
Each level must be represented in the fitted studies; missing or extra
levels are rejected. If the data contain an `effect_scale` column, every
row must match the declared common scale. This comparison uses shared
heterogeneity and shared sensitivity hyperparameters and no publication
adjustment. It tests moderation by the supplied scientific grouping,
not whether a sensitivity ratio happens to be latent.
