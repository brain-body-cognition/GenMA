<picture><source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/brain-body-cognition/GenMA/main/docs/assets/logos/genma-lockup-dark.svg"><img src="https://raw.githubusercontent.com/brain-body-cognition/GenMA/main/docs/assets/logos/genma-lockup-light.svg" width="220" alt="GenMA"></picture>

GenMA (Generative Meta-Analysis) is a Python framework for synthesising evidence by modelling how study results are generated. It brings experimental design, measurement, sampling, statistical reporting and publication selection into a common model of the scientific effect.

It supports one-degree-of-freedom contrasts in independent-groups, repeated-measures and factorial experiments, with tools for estimation, publication-bias adjustment and prediction.

## Why GenMA?

Conventional meta-analysis summarises each study by an effect-size estimate and its standard error. When experiments differ in design or in the statistics they report, this representation can obscure information about the magnitude of the effect and the precision with which it was measured.

Consider two paired experiments with the same mean difference, condition SDs and sample size. The one with more strongly correlated condition scores has less variable difference scores, making the effect easier to detect. GenMA models this experimental sensitivity separately from the magnitude of the effect.

## How it works

GenMA represents the underlying effect in reference outcome standard deviations and models experimental sensitivity separately. Study-level signed *t* statistics are modelled using their design-specific noncentral *t* sampling distributions. The model can also use incomplete statistical reports, such as a statement that an effect was significant.

GenMA uses the statistics researchers actually report, such as t statistics, means, standard deviations and correlations. When covariance information is missing, the model accounts for uncertainty about experimental sensitivity. It offers a fast random-effects fit and a Bayesian ensemble that averages over effect, heterogeneity and publication-bias models. The same generative model supports participant-level simulation, power, sample-size planning and replication prediction.

See the [model and input guide](docs/model.md), [validation results](docs/validation.md) and [conventional meta-analysis comparison](docs/frequentist-comparison.md).

## Getting started

With Python 3.11 or later, run from the repository root:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

To install the packaged software without cloning the repository:

```sh
python -m pip install "https://github.com/brain-body-cognition/GenMA/releases/download/v0.2.0/genma-0.2.0-py3-none-any.whl"
```

The examples below use the files in the repository. Estimate infants' preference for infant-directed speech from six studies in MetaLab:

```python
import pandas as pd
from genma import fit_re_mle

studies = pd.read_csv("examples/metalab_tutorial/studies.csv")
fit = fit_re_mle(studies[["design", "n_eff", "df", "t", "khat"]])
print(fit["mu_hat"], fit["tau_hat"])
```

The pooled mean effect is 0.48 and the between-study SD is 0.31, both in reference outcome SDs. Install `python -m pip install -e '.[bayesian,plots]'` to run the Bayesian examples and regenerate their figures.

## From study data to evidence synthesis

A literature can contain original measurements from some experiments and only published statistical results from others. [HaRD (Harmonised Research Data)](https://github.com/brain-body-cognition/hard) provides a common way to store both, including the design, sample, measurements and provenance of each result.

GenMA reads compatible study-level results in HaRD and writes its estimates and uncertainty to a new HaRD dataset. The synthesis can then be queried, combined with further evidence or used to generate figures, tables and manuscript results. When original participant data are available, researchers can first analyse those measurements and save the study results in HaRD.

[The HaRD tutorial](docs/hard-roundtrip.md) demonstrates this workflow using paired and independent-group experiments, including incompletely reported results.

## Tutorials

- [Infant-directed speech preference](docs/tutorial-metalab.md): combine paired and independent-groups experiments.
- [Model-based choice in a two-step task](docs/tutorial-opencog.md): synthesise within-participant interactions.
- [Visual search and publication-bias adjustment](docs/tutorial-pet.md): compare PET–PEESE, RoBMA and GenMA across 42 experiments.
- [Simulated studies and incomplete reporting](docs/tutorial.md): recover generating effects and predict a replication.
- [Power and replication planning](docs/model.md#simulation-planning-and-replication): simulate experiments, vary participants and trials, and predict significance.

Try [GenMA Lab](https://brain-body-cognition.github.io/genma-lab/) to explore experimental design, publication selection and competing meta-analysis models interactively.

[Data examples](docs/data.md) | [Sensitivity to design information](docs/sensitivity.md) | [Validation figures and tests](docs/validation.md)

## Companion projects

| Project | Purpose |
| --- | --- |
| <a href="https://github.com/brain-body-cognition/hard"><picture><source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/brain-body-cognition/hard/main/docs/assets/logos/hard-lockup-dark.svg"><source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/brain-body-cognition/hard/main/docs/assets/logos/hard-lockup-light.svg"><img src="https://raw.githubusercontent.com/brain-body-cognition/hard/main/docs/assets/logos/hard-lockup-light.svg" width="116" alt="HaRD"></picture></a> | Shared specification and Python tools for research data, study designs and statistical results. |
| <a href="https://github.com/brain-body-cognition/hera"><picture><source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/brain-body-cognition/hera/main/docs/assets/logos/hera-lockup-dark.svg"><source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/brain-body-cognition/hera/main/docs/assets/logos/hera-lockup-light.svg"><img src="https://raw.githubusercontent.com/brain-body-cognition/hera/main/docs/assets/logos/hera-lockup-light.svg" width="116" alt="HERA"></picture></a> | Harmonised reading research, linking readers, words, text, fixations and experimental outcomes across languages. |
| <a href="https://github.com/brain-body-cognition/harp"><picture><source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/brain-body-cognition/harp/main/docs/assets/logos/harp-lockup-dark.svg"><source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/brain-body-cognition/harp/main/docs/assets/logos/harp-lockup-light.svg"><img src="https://raw.githubusercontent.com/brain-body-cognition/harp/main/docs/assets/logos/harp-lockup-light.svg" width="116" alt="HARP"></picture></a> | Harmonised respiratory physiology, linking recordings, breath cycles, experimental tasks and behavioural outcomes. |

## Citation and licence

Cite GenMA using [CITATION.cff](CITATION.cff) and the [Zenodo software archive](https://doi.org/10.5281/zenodo.25061365). Author ORCID: [0000-0002-0068-3468](https://orcid.org/0000-0002-0068-3468). Software: [MIT](LICENSE). Adapted research data and analytical outputs: [attribution and licences](DATA-ATTRIBUTION.md).
