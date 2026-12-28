# ADR-002: Use MLflow for Experiment Tracking & Model Registry

**Status**: Accepted
**Date**: 2024-01-15
**Author**: Meet Zala
**Deciders**: Meet Zala

---

## Context

The project needs experiment tracking to log parameters, metrics, artifacts, and models during training. A model registry is required for versioning, staging, and deploying models. The solution must be open-source, self-hostable, and integrate with sklearn/PyTorch/TensorFlow.

Constraints:
- Must support autologging for sklearn (primary framework)
- Model registry with versioning and stage transitions (Staging → Production)
- Artifact storage compatible with S3/MinIO
- Free/self-hosted, no vendor lock-in
- Lightweight enough for local development and CI/CD

---

## Decision

**We will use MLflow for experiment tracking and model registry.**

---

## Alternatives Considered

| Alternative | Pros | Cons | Verdict |
|-------------|------|------|---------|
| **Weights & Biases (W&B)** | Excellent UI, rich visualizations, sweep hyperparameter optimization, team collaboration | SaaS (cost at scale), vendor lock-in, data leaves infrastructure, limited self-hosted free tier | Rejected |
| **ClearML** | Open source, self-hosted, auto-logging, pipelines, data management | More complex setup, heavier resource usage, smaller community | Rejected |
| **Neptune.ai** | Clean UI, flexible metadata, good for research | SaaS-focused, pricing at scale, less mature model registry | Rejected |
| **TensorBoard** | Built into TensorFlow, good for DL visualization | Limited to TensorFlow, no model registry, no parameter tracking for sklearn | Rejected |
| **Custom Solution (SQLite + JSON)** | Full control, zero dependencies | Reinventing wheel, no UI, no standardization, maintenance burden | Rejected |
| **MLflow** | Open source, self-hosted, sklearn autologging, model registry, multiple backends, artifact storage, REST API, large community | UI less polished than W&B, no built-in HPO (use Optuna), SQLite backend not concurrent-safe | **Accepted** |

---

## Consequences

### Positive
- **Native sklearn Integration**: `mlflow.sklearn.autolog()` captures params, metrics, model, signature automatically
- **Model Registry**: Versioned models with stages (None → Staging → Production → Archived)
- **Flexible Backend**: SQLite for local/dev, PostgreSQL/MySQL for production concurrency
- **Artifact Storage**: Pluggable (local, S3, GCS, Azure, FTP, SFTP)
- **REST API**: Programmatic access for CI/CD deployment gates
- **DVC Integration**: `dvc.yaml` can reference MLflow runs, models

### Negative
- **SQLite Concurrency Issues** - *Mitigation: Use PostgreSQL for shared/production tracking server*
- **UI Less Feature-Rich** - *Mitigation: Acceptable for experiment review; use notebooks for deep analysis*
- **No Built-in Hyperparameter Optimization** - *Mitigation: Integrate Optuna; log best params to MLflow*
- **Model Serving Separate** - *Mitigation: Use MLflow model deployer or export to FastAPI (chosen approach)*

### Neutral / Risks
- **Schema Evolution** - *Monitoring: MLflow handles model signature; validate on load*
- **Storage Growth** - *Mitigation: Set artifact retention policies, clean old runs periodically*

---

## Implementation Notes

- Tracking URI: `sqlite:///mlflow/mlflow.db` (local), PostgreSQL (production)
- Experiment: `mlproject-training`
- Autologging: `mlflow.sklearn.autolog(log_input_examples=True, log_model_signatures=True, registered_model_name="mlproject-model")`
- Model Registry: Registered as `mlproject-best-model` after selection
- Deployment Gate: CI/CD checks MLflow model stage before deployment
- Artifacts: Stored in configured artifact root (S3 in production)

---

## Related ADRs

- [ADR-001: DVC for Pipeline Orchestration](001-use-dvc-for-pipeline-orchestration.md)
- [ADR-003: FastAPI for Model Serving](003-use-fastapi-for-model-serving.md)
- [ADR-004: Deployment Gate on Model Metrics](004-deployment-gate-on-model-metrics.md)

---

## Revision History

| Date | Version | Author | Changes |
|------|---------|--------|---------|
| 2024-01-15 | 1.0 | Meet Zala | Initial version |