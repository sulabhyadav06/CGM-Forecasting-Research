# Shanghai-to-Ohio Transfer: Episode and Alert-Safety Audit

**Status:** exploratory retrospective analysis; not clinical validation  
**Updated:** 2026-12-01  
**Branch:** `docs/transfer-safety-audit-progress`

This document consolidates the recent follow-up analyses of the Shanghai→Ohio glucose-forecast transfer experiment. The underlying predictions are held-out model outputs; episode and alert metrics are derived from those predictions. Results should be interpreted as exploratory until the exact analysis scripts and data provenance are independently rerun and reviewed.

## Evaluation setup

- Cross-dataset direction: Shanghai-trained Ridge transferred to Ohio-held-out participants.
- Comparators: Ohio-held-out Ridge and persistence.
- Hypoglycemia threshold: observed glucose <70 mg/dL.
- Primary episode definition for the latest sensitivity/cutoff audits: at least 2 consecutive target readings below 70 mg/dL, 15 minutes apart.
- Forecast horizon: 60 minutes.
- Minimum lead time: 30 minutes before episode onset.
- Sensitivity summaries are participant-macro; participant bootstrap intervals resample participants, not individual episodes.
- “False-alert clusters per 24 exposure-hours” is a retrospective exposure-normalized approximation. It is not verified device uptime or a prospective alarm rate.

## Episode-definition robustness

At 60-minute horizon and ≥30-minute minimum lead, the Transfer Ridge results depended materially on the minimum episode duration:

| Consecutive low readings | Transfer episodes detected | Transfer participant-macro sensitivity |
|---:|---:|---:|
| 2 | 19/50 | 49.5% |
| 3 | 12/37 | 42.7% |
| 4 | 6/25 | 29.6% |

These are different episode denominators, so the sensitivity values are not directly interchangeable without the definition. Stricter definitions yield fewer eligible episodes and lower sensitivity.

## Participant-bootstrap uncertainty

Participant-cluster percentile bootstrap intervals (20,000 resamples) for the same horizon/lead setting:

| Minimum consecutive lows | Transfer sensitivity (95% CI) | Transfer − Ohio Ridge (95% CI) | Transfer − persistence (95% CI) |
|---:|---:|---:|---:|
| 2 | 49.5% (26.4–73.1) | +40.4 percentage points (+19.0 to +63.8) | +35.4 pp (+5.2 to +65.6) |
| 3 | 42.7% (18.9–68.8) | +32.7 pp (+11.6 to +56.6) | +22.7 pp (−15.0 to +59.1) |
| 4 | 29.6% (5.6–57.4) | +18.5 pp (0.0 to +42.6) | +10.2 pp (−25.9 to +48.1) |

The number of participants contributing at least one qualifying episode fell from 11 to 9 as the episode definition became stricter. The transfer-versus-persistence interval includes zero for the 3- and 4-reading definitions; therefore the advantage is not robustly established across all definitions.

## False-alert burden

A false-low target point was defined as a forecast below 70 mg/dL when observed target glucose was at least 70 mg/dL. Consecutive false-low points 15 minutes apart were grouped into a cluster.

At the 60-minute horizon, the prior audit reported approximately:
- Transfer Ridge: 1.72 false-alert clusters / 24 exposure-hours
- Ohio-held-out Ridge: 0.25 / 24 exposure-hours
- Persistence: 0.71 / 24 exposure-hours

**Metric reconciliation note:** the subsequent cutoff sweep recalculated the Transfer value at the 70 mg/dL cutoff as 1.69, not 1.72 clusters / 24 exposure-hours. Use the cutoff-sweep value for that comparison; the discrepancy must be resolved by rerunning both calculations from the same input rows and denominator before publication. Do not silently treat the two values as identical.

## Alert-cutoff sweep

At 60-minute horizon, fixed two-reading episode definition and ≥30-minute lead:

| Alert cutoff | Transfer episodes detected | Transfer macro sensitivity | Transfer false-alert clusters / 24 exposure-hours |
|---:|---:|---:|---:|
| 70 mg/dL | 19/50 | 49.5% | 1.69 |
| 80 mg/dL | 34/50 | 75.5% | 2.71 |
| 90 mg/dL | 45/50 | 93.4% | 4.16 |
| 100 mg/dL | — | 99.2% | 5.79 |

At 90 mg/dL, the reported comparator sensitivities and burdens were:
- Ohio-held-out Ridge: 58.2% sensitivity; 1.33 false-alert clusters / 24 exposure-hours.
- Persistence: 76.9% sensitivity; 1.81 clusters / 24 exposure-hours.

Raising the cutoff increases sensitivity but also increases false-alert burden. No clinical operating threshold is selected by these retrospective data.

## Interpretation and limitations

1. This is an exploratory, retrospective analysis of held-out predictions, not a prospective alarm study.
2. “False alert” here is a point/cluster proxy based on predicted and observed glucose; it does not model device delivery, alert persistence, user acknowledgment, or clinical context.
3. The 24-hour normalization uses an exposure approximation, not measured device uptime.
4. Episode sensitivity is definition-dependent, and participant counts vary because some participants have no episodes under stricter definitions.
5. A cutoff chosen on these same data would be optimistically biased. Any operating point must be prespecified or calibrated separately and evaluated on an independent cohort.
6. There is a small numerical discrepancy between the earlier false-alert audit (1.72 at 70 mg/dL) and the cutoff sweep (1.69). Reconcile with a single locked implementation before reporting final results.
7. The present repository update records reported aggregate results and caveats. It does not add raw participant-level prediction data or licensed source datasets.

## Recommended next steps

- Re-run both false-alert calculations from the same locked prediction file and shared denominator implementation; add a unit test for the 70 mg/dL result.
- Commit the exact recalculation scripts and aggregate tables with versioned input hashes and environment details.
- Predefine the acceptable alert burden and threshold-selection procedure on a calibration set.
- Evaluate the locked threshold and episode definition on an independent cohort, reporting participant-level uncertainty and false-alert burden.

## Related repository materials

The repository already contains the broader forecasting experiments and baseline documentation. This update is a research-progress record for the subsequent episode/alert audits; it does not replace the original experiment protocols.
