# From archived experiments to a new synthesis

Do infants attend longer to infant-directed speech than adult-directed speech? Experiments investigate this question using different designs and report different amounts of statistical information. GenMA estimates their common effect while accounting for these differences.

This example uses five selected experiments from MetaLab's infant-directed speech preference corpus: one independent-groups comparison (10 infants per group) and four paired comparisons (22, 24, 13 and 24 infants). The effect is expressed in marginal outcome SDs, so it has the same interpretation across both designs.

The fast random-effects estimate is **0.50 outcome SDs**, with a between-study SD of **0.36**. The unadjusted Bayesian estimate is **0.46 (95% credible interval 0.02 to 0.86)**, with between-study SD 0.38 (0.10 to 0.77). These estimates are illustrative, not a new systematic review or publication-bias correction.

## What HaRD preserves

HaRD stores the original signed tests alongside the study and measurement context, sample counts, cell means, SDs and correlations. When a paired correlation is unavailable, the importer reconstructs the difference SE from the reported mean difference and signed test and records that derivation. It does not use MetaLab's imputed correlations. Denominator degrees of freedom are derived from the archived counts and design, assuming a pooled common-variance independent-groups test. The extraction has not independently reverified every original article.

The [six-study numerical benchmark](tutorial-metalab.md) includes one additional study. The five-study archive sets aside that study (Robertson et al., 2013) because the frozen source metadata about pairing are ambiguous.

## Run the example

This example uses GenMA 0.2.0 and HaRD 0.3.0.

From the GenMA repository root, with your GenMA virtual environment active:

```sh
python -m pip install -e .
python -m pip install "https://github.com/brain-body-cognition/hard/releases/download/v0.3.0/harmonised_research_data-0.3.0-py3-none-any.whl"
```

Download the frozen MetaLab source CSV. The importer checks its checksum before using it.

```sh
python - <<'PY'
import base64
import json
from pathlib import Path
from urllib.request import urlopen

url = ("https://api.github.com/repos/langcog/metalab/git/blobs/"
       "f4c34504f805220355445a379db3a3926abaacad")
with urlopen(url) as response:
    blob = json.load(response)
Path("infant_directed_speech_preference.csv").write_bytes(
    base64.b64decode(blob["content"])
)
PY
python examples/hard_roundtrip.py infant_directed_speech_preference.csv ids-fit \
  --revision 0.2.0
```

The script fits the fast model and creates:

- `ids-fit/evidence/`: the archived study evidence.
- `ids-fit/synthesis/`: the same evidence plus the synthesis estimates and their source relationships.
- `ids-fit/_variables.yml`: selected estimates ready for manuscript display.

The HaRD archive is the reusable evidence itself; the YAML file is a display derived from it. Both archives can be queried with HaRD or DuckDB.

For an unadjusted Bayesian fit, install the optional dependencies and choose a new output directory (releases are immutable):

```sh
python -m pip install -e '.[bayesian]'
python examples/hard_roundtrip.py infant_directed_speech_preference.csv ids-bayes \
  --revision 0.2.0 --bayesian unadjusted
```

The saved Bayesian example used four independent SMC chains of 500 particles each. To fit the full model-averaging ensemble instead, use `--bayesian ensemble`.

## Reuse the archived evidence

You can select results by ID or by a unique alias qualified by sample, measurement, contrast or analysis run. For the example archive:

```python
from genma import fit_hard

selection = [{"alias": "original-t", "sample_id": f"metalab:{i}:sample"}
             for i in (4, 10, 22, 50, 85)]
ids, fast, posterior = fit_hard(
    "ids-fit/evidence", selection, "ids-refit",
    alias="preference",
    target_description="Mean preference for infant-directed speech",
    same_estimand_confirmed=True,
    independent_studies_confirmed=True,
    model_revision="0.2.0",
)
print(fast["mu_hat"])
```

The target and independence declarations matter scientifically: the results must estimate the same underlying quantity and the selected observations must be independent under the fitted model. HaRD records the study, sample and contrast relationships needed to assess these assumptions; it cannot establish scientific comparability by itself. The returned IDs identify the new results in the synthesis archive.

## What if a paper reports less?

We can deliberately reduce the information available for two studies. Retain Droucker's signed test but omit its covariance evidence, and represent Hayashi's positive result as `p < .05` instead of a numerical test and covariance. This is a controlled illustration, not a description of what the original papers reported. Both representations remain linked in HaRD, and GenMA selects one per study.

| Evidence | Mean effect | Between-study SD | Median paired sensitivity κ |
| --- | ---: | ---: | ---: |
| Full selected evidence | .50 | .36 | .91 |
| Two test-only/censored studies | .52 | .38 | 1.06 |

The pooled mean is similar in this example, while estimated design sensitivity changes. With less covariance information, the model relies more on the distribution of design sensitivity learned from the complete reports and specified by the prior. There is no need to invent a numerical test or a correlation.

```sh
python examples/hard_partial_evidence.py infant_directed_speech_preference.csv ids-reduced \
  --revision 0.2.0
```

The [validation results](validation.md#all-test-only-prior-sensitivity) show why this calibration matters, especially when no studies report covariance.

## Supported evidence

The archive interface fits HaRD's `paired_t` and `pooled_t` methods, including contrasts in mixed experiments when the compared factor has the corresponding within- or between-participant role. The paired covariance must describe the analysed pairs and be in squared outcome units (or be a dimensionless correlation). A signed test or a typed inequality on t or p can contribute with known degrees of freedom and test convention. Exact p values of unknown rounding and general omnibus tests are preserved by HaRD but are not fitted here.

For missing paired sensitivity, set `allow_latent_sensitivity=True` when the complete paired sample and matching degrees of freedom are documented. The analysis retains the sensitivity prior and the measured and latent counts. The [model and input guide](model.md) describes the sampling model and its approximations, including unequal marginal variances.

The `prepare_hard` function can inspect compatible summary results in specialist archives such as HERA. To fit those results, first create a summary-only HaRD export that records its source lineage. GenMA writes a new summary archive without modifying the original or discarding its specialist data. The interface models statistical results, not raw observations.
