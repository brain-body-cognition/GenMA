# GenMA — Generative Meta-Analysis

GenMA models how scientific evidence is generated, from measurement and experimental design through statistical analysis, reporting and publication selection.

The Python package currently focuses on synthesising experimental effects across independent-groups, repeated-measures and factorial designs.

## Why GenMA?

Conventional meta-analysis starts with an effect-size estimate and its standard error. This simplifies data extraction and computation, but can obscure how experimental design and measurement precision affect the reported results.

Consider two paired experiments with the same mean difference, condition SDs and sample size. The one with more strongly correlated condition scores has less variable difference scores, making the effect easier to detect. GenMA models this experimental sensitivity separately from the magnitude of the effect.

## How it works

The population effect δ is expressed in reference outcome SDs. The sensitivity ratio κ is the contrast-error SD divided by that reference SD. For a given study effect, the signed *t* statistic follows a noncentral *t* distribution with noncentrality √*n*<sub>eff</sub> δ/κ.

GenMA uses the statistics researchers actually report, such as t statistics, means, standard deviations and correlations. When covariance information is missing, the model accounts for uncertainty about experimental sensitivity. It offers a fast random-effects fit and a Bayesian ensemble that averages over effect, heterogeneity and publication-bias models. The same generative model supports participant-level simulation, power, sample-size planning and replication prediction.

See the [model and input guide](docs/model.md), [validation results](docs/validation.md) and [conventional meta-analysis comparison](docs/frequentist-comparison.md).

## Getting started

With Python 3.11 or later, run from the repository root:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

Estimate infants' preference for infant-directed speech from six studies in MetaLab:

```python
import pandas as pd
from genma import fit_re_mle

studies = pd.read_csv("examples/metalab_tutorial/studies.csv")
fit = fit_re_mle(studies)
print(fit["mu_hat"], fit["tau_hat"])
# 0.483, 0.310
```

Both estimates are in reference outcome SDs: the pooled mean effect and between-study SD. Install `python -m pip install -e '.[bayesian,plots]'` to run the Bayesian examples and regenerate their figures.

## Tutorials

- [Infant-directed speech preference](docs/tutorial-metalab.md): combine paired and independent-groups experiments.
- [Model-based choice in a two-step task](docs/tutorial-opencog.md): synthesise within-participant interactions.
- [Visual search and publication-bias adjustment](docs/tutorial-pet.md): compare PET–PEESE, RoBMA and GenMA across 42 experiments.
- [Simulated studies and incomplete reporting](docs/tutorial.md): recover generating effects and predict a replication.
- [Power and replication planning](docs/model.md#simulation-planning-and-replication): simulate experiments, vary participants and trials, and predict significance.

Try [GenMA Lab](https://brain-body-cognition.github.io/genma-lab/) to explore experimental design, publication selection and competing meta-analysis models interactively.

[Data examples](docs/data.md) · [Sensitivity to design information](docs/sensitivity.md) · [Validation figures and tests](docs/validation.md) · [Roadmap](ROADMAP.md)

## Citation and licence

Lindsay, S. (2026). *GenMA: A Python Package for Generative Meta-Analysis* (v0.1.1) [Computer software]. [https://doi.org/10.5281/zenodo.25061366](https://doi.org/10.5281/zenodo.25061366). Author ORCID: [0000-0002-0068-3468](https://orcid.org/0000-0002-0068-3468). See [CITATION.cff](CITATION.cff). Software: [MIT](LICENSE). Adapted research data and analytical outputs: [attribution and licences](DATA-ATTRIBUTION.md).
