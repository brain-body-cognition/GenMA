# A hierarchical trial-noise model

The current summary-statistic model uses covariance of participant condition
means. Here we specify a future extension that separates stable differences
between participants from measurement noise across trials.

For study s, participant i, condition c and trial j, let

```
y[s,i,c,j] = μ[s,c] + u[s,i,c] + ε[s,i,c,j]
u[s,i,:] ~ MVN(0, Σ_person[s])
```

The participant vector has a covariance across conditions. Trial error has
condition-specific variance, can covary across trials/conditions, and may
include item effects shared across participants. A full implementation should
model repeated item IDs and serial dependence rather than treat them as
independent trial noise. A log or other outcome link may be needed for skewed,
binary or bounded outcomes.

## What a condition mean measures

For independent trial errors with a common condition-specific variance
σ²_trial,c and m_i,c retained trials:

```
Var(ybar_i,c) = Σ_person[c,c] + σ²_trial,c / m_i,c
Cov(ybar_i,c, ybar_i,d) = Σ_person[c,d]  (independent errors)
Var(C_i) = c' Σ_person c + Σ_j c_j² σ²_trial,j / m_i,j
```

The general measurement contribution is c' Σ_measurement(m) c. Shared trials,
items and correlated errors can make off-diagonal terms nonzero. Varying trial
counts creates heteroscedastic participant condition means. Aggregating before
analysis generally discards the information needed to separate these components.

For a known vector of cell means μ and an RMS outcome reference SD,
δ(m) = c' μ / sqrt(mean(diag(Σ_person + Σ_measurement(m)))).
κ(m) = sqrt(c' (Σ_person + Σ_measurement(m)) c) divided by that same reference.
The paired example in GenMA uses the independent equal-variance special case.
Changing m can change both the observed outcome-standardised effect and contrast
precision. The stable-person estimand δ(∞) uses Σ_person alone; it is a distinct
scientific quantity. Report which target is estimated and the actual m.

The hierarchical extension should estimate study-level contrast effects and
study-level covariance components jointly and allow partial pooling across
studies. Publication selection operates on the chosen experiment's test,
whereas the scientific effect and target reference scale must remain explicit.
Prospective simulations draw participants and trials rather than using an
imputed trial count from another study.

## Required inputs

| Input | Purpose |
|---|---|
| Participant ID and study/sample ID | Repeated measures and shared cohorts |
| Condition labels, factor levels and contrast weights | Reconstruct the target comparison |
| Trial-level outcomes, trial IDs and timing/order | Identify within-person/trial residuals and serial dependence |
| Item/stimulus IDs and pairing | Shared item and repeated-trial covariance |
| Trial inclusion/missingness flags and preprocessing | Define the observed condition means |
| Allocation and trial counts by participant and cell | Correct sampling law and measurement precision |
| Registered test, sidedness and selection/report information | Link selection to the actual test |

With participant condition means and per-cell trial residual variances and
counts, an independent-error approximation is possible. A summary covariance
matrix alone identifies only the total covariance of the averaged condition
means at that aggregation level, not its stable/person and trial components.
If trial-level data are absent, treat an assumed measurement model as a
sensitivity analysis rather than a recovered variance decomposition.

## Validation design

Simulate multiple trial counts, participant counts, shared item effects and
autocorrelation with known covariance, then assess joint recovery, interval
coverage, posterior predictive distributions and held-out trial/participant
predictions. Repeat with real participant data, withholding trial blocks to
check the predicted change in measured variance. Test identification and prior
sensitivity before treating a trial-level decomposition as an empirical finding.
