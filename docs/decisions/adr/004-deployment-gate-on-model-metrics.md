# ADR-004: Deployment Gate Based on Model Metrics

**Status**: Accepted
**Date**: 2024-01-15
**Author**: Meet Zala
**Deciders**: Meet Zala

---

## Context

The CI/CD pipeline should only deploy models that meet minimum quality thresholds. This prevents degraded models from reaching production. The deployment gate must be configurable, auditable, and integrated with the DVC/MLflow pipeline.

Constraints:
- Thresholds defined in config (not hardcoded)
- Gate runs after model evaluation, before deployment
- Failed gate blocks deployment, alerts team
- Metrics sourced from MLflow or evaluation artifacts
- Configurable per project/environment

---

## Decision

**We will implement a metric-based deployment gate in the DVC pipeline that blocks deployment if model metrics fall below configured thresholds.**

---

## Alternatives Considered

| Alternative | Pros | Cons | Verdict |
|-------------|------|------|---------|
| **Manual Approval** | Human judgment, flexible | Slow, inconsistent, doesn't scale, bottleneck | Rejected |
| **Always Deploy Latest** | Simple, fast iteration | Risk of deploying worse models, no safety net | Rejected |
| **MLflow Model Stage Transition** | Native MLflow, UI-driven | Requires manual stage change, not automated in CI/CD | Rejected |
| **Custom Metric Gate in DVC** | Automated, config-driven, auditable, part of pipeline | Requires maintenance, thresholds need tuning | **Accepted** |
| **GitHub Actions Environment Protection** | Built-in, UI approval | Separate from ML metrics, manual step | Rejected |

---

## Consequences

### Positive
- **Automated Quality Assurance**: No manual intervention needed for good models
- **Configurable Thresholds**: `params.yaml` defines `deploy.min_f1_score`, `min_precision`, etc.
- **Auditable**: Gate decision logged in pipeline run, visible in DVC/MLflow
- **Fast Feedback**: Fails early in CI/CD, before deployment stage
- **Environment-Specific**: Different thresholds for staging vs production via params

### Negative
- **Threshold Tuning Required** - *Mitigation: Start conservative, adjust based on historical performance*
- **Metric Flakiness** - *Mitigation: Use cross-validation scores, require consistent performance across folds*
- **Blocks Legitimate Improvements** - *Mitigation: Override mechanism for exceptional cases (documented process)*

### Neutral / Risks
- **Metric Gaming** - *Monitoring: Track multiple metrics, not single metric*
- **Distribution Shift** - *Mitigation: Combine with drift detection gate (ADR-005)*

---

## Implementation Notes

- **Gate Stage**: Added as `model_deployment` stage in `dvc.yaml`
- **Parameters** (from `params.yaml`):
  ```yaml
  deploy:
    min_f1_score: 0.75
    min_precision: 0.70
    min_recall: 0.70
    min_roc_auc: 0.80
    require_all: true
  ```
- **Logic**: Reads `artifacts/evaluation_metrics.json`, compares to thresholds
- **Output**: `artifacts/deployment_status.json` with `{approved: bool, reason: str, metrics: {...}}`
- **CI/CD Integration**: GitHub Actions checks `deployment_status.json` before deploy step

---

## Related ADRs

- [ADR-001: DVC for Pipeline Orchestration](001-use-dvc-for-pipeline-orchestration.md)
- [ADR-005: Automated Drift Detection](005-automated-drift-detection.md)

---

## Revision History

| Date | Version | Author | Changes |
|------|---------|--------|---------|
| 2024-01-15 | 1.0 | Meet Zala | Initial version |