# ADR-005: Automated Data Drift Detection with Evidently AI

**Status**: Accepted
**Date**: 2024-01-15
**Author**: Meet Zala
**Deciders**: Meet Zala

---

## Context

Production models degrade over time due to data distribution shifts (covariate shift, concept drift, label drift). The project needs automated drift detection that runs periodically and alerts when retraining is needed.

Constraints:
- Must work with tabular data (primary use case)
- Compare production data against training reference data
- Configurable sensitivity thresholds
- Generate human-readable reports for stakeholders
- Integrate with DVC pipeline and GitHub Actions scheduling
- Open source, no vendor lock-in

---

## Decision

**We will use Evidently AI for automated data drift detection, integrated as a DVC pipeline stage and scheduled via GitHub Actions.**

---

## Alternatives Considered

| Alternative | Pros | Cons | Verdict |
|-------------|------|------|---------|
| **WhyLogs** | Streaming/incremental, lightweight, merges profiles, Apache Arrow | No built-in visualization, requires separate UI (Whylabs), less intuitive reports | Rejected |
| **Deepchecks** | Comprehensive checks (train/test, data integrity), good UI | Heavier, more oriented to validation than production monitoring | Rejected |
| **Great Expectations** | Industry standard, data contracts, expectations as code | More for pipeline validation than drift monitoring, complex setup | Rejected |
| **Custom KS/Chi-square Tests** | Full control, no dependencies | Reinventing wheel, no reports, maintenance burden | Rejected |
| **Evidently AI** | Beautiful HTML reports, comprehensive metrics (drift, quality, target drift), pandas-native, programmable API, open source | Memory intensive for large datasets, batch-oriented (not streaming) | **Accepted** |

---

## Consequences

### Positive
- **Rich Reports**: HTML reports with visualizations for stakeholder communication
- **Multiple Drift Types**: Data drift, target drift, prediction drift, data quality
- **Statistical Rigor**: Multiple statistical tests (KS, Chi-square, Jensen-Shannon, PSI)
- **Configurable**: Per-column thresholds, custom statistical tests
- **CI/CD Integration**: Exit code 1 on drift alert, blocks downstream stages
- **Extensible**: Custom metrics, custom report templates

### Negative
- **Memory Usage** - *Mitigation: Sample large datasets (>100k rows) before analysis; use `current_data.sample(n=10000)`*
- **Batch-Only** - *Mitigation: Schedule daily/weekly; for real-time, consider WhyLogs + Evidently hybrid*
- **Reference Data Management** - *Mitigation: Store reference data in DVC/artifacts, versioned with model*

### Neutral / Risks
- **Alert Fatigue** - *Mitigation: Tune `drift_threshold` (default 0.3 = 30% features drifted); separate warning/critical levels*
- **False Positives** - *Mitigation: Require drift in multiple consecutive runs before alert*

---

## Implementation Notes

- **Component**: `src/mlprojects/components/data_drift_detector.py`
- **Reference Data**: Saved during training (`artifacts/reference_data.parquet` + metadata)
- **Current Data**: Collected from API logs or feature store (`artifacts/current_data.parquet`)
- **Threshold**: `params.yaml` → `drift.drift_threshold: 0.3`
- **Schedule**: GitHub Actions cron (`0 2 * * *` daily at 2 AM UTC)
- **Outputs**:
  - `artifacts/drift_report.html` - Human-readable report
  - `artifacts/drift_metrics.json` - Machine-readable metrics
- **Alerting**: GitHub Actions workflow fails on drift, creates issue/comment

---

## Related ADRs

- [ADR-001: DVC for Pipeline Orchestration](001-use-dvc-for-pipeline-orchestration.md)
- [ADR-004: Deployment Gate on Model Metrics](004-deployment-gate-on-model-metrics.md)

---

## Revision History

| Date | Version | Author | Changes |
|------|---------|--------|---------|
| 2024-01-15 | 1.0 | Meet Zala | Initial version |