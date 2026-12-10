# Data examples

## Complete covariance information

[Shane Lindsay’s 2 × 2 archive](https://brain-body-cognition.github.io/outputs/covariance-matrices-2x2/) supplies 344 matrices from 97 publications under CC BY 4.0. The [ACE example](../examples/ace.py) verifies a pinned CSV and reconstructs the signed interaction from cell means, SDs and correlations in 18 laboratory samples. The archive also informed the default priors, so this example illustrates use rather than independent validation.

## Incomplete reporting

The [infant-directed speech tutorial](tutorial-metalab.md) shows how to reconstruct signed tests and observed κ from public MetaLab data. The [simulation tutorial](tutorial.md) includes studies that report signed t without κ; the [input guide](model.md#censored-reporting) also describes censored and descriptive-only reports.

When preparing another dataset, keep reported tests distinct from tests reconstructed from effect sizes. Imputed correlations are assumptions rather than observed covariance information. Check repeated samples before pooling, and choose a common reference SD across designs. Fisher z correlations are outside the present contrast model.
