# ADR-001: Use DVC for Pipeline Orchestration

**Status**: Accepted
**Date**: 2024-01-15
**Author**: Meet Zala
**Deciders**: Meet Zala

---

## Context

The project needs a pipeline orchestration tool to manage the end-to-end ML workflow: data ingestion, validation, transformation, model training, evaluation, and deployment. The tool must support data versioning, reproducibility, and integration with cloud storage for artifacts.

Constraints:
- Small team (1-2 people), minimal DevOps overhead
- Must work with Git for code versioning
- Need data/model versioning with remote storage (S3/MinIO)
- Free/open-source preferred
- Should integrate with GitHub Actions CI/CD

---

## Decision

**We will use DVC (Data Version Control) for pipeline orchestration and data/model versioning.**

---

## Alternatives Considered

| Alternative | Pros | Cons | Verdict |
|-------------|------|------|---------|
| **Apache Airflow** | Mature, rich UI, complex DAGs, scheduling, sensors | Heavy operational overhead, separate scheduler/webserver, PostgreSQL required, overkill for simple linear pipelines | Rejected |
| **Prefect** | Modern Python API, hybrid execution, good UI | Cloud dependency for best features, more complex than needed | Rejected |
| **Dagster** | Software-defined assets, type checking, great testing | Steeper learning curve, newer ecosystem | Rejected |
| **Kubeflow Pipelines** | K8s-native, scalable, ML-specific | Requires Kubernetes, significant setup, overkill | Rejected |
| **Custom Python Scripts + Make** | Zero dependencies, full control | No data versioning, no reproducibility guarantees, manual artifact management | Rejected |
| **DVC** | Git-like data versioning, lightweight, cloud-agnostic storage, `dvc repro` for reproducibility, integrates with GitHub Actions | No built-in UI for pipeline visualization, limited scheduling (use cron/GHA), linear pipelines only | **Accepted** |

---

## Consequences

### Positive
- **Data + Code Versioning Together**: `git commit` + `dvc push` captures complete state
- **Reproducible Pipelines**: `dvc repro` re-runs only changed stages
- **Cloud-Agnostic Storage**: Works with S3, GCS, Azure Blob, SSH, local
- **Lightweight**: Single binary, no separate services, runs in CI/CD easily
- **GitHub Actions Friendly**: `dvc pull`/`dvc push` in workflow steps
- **Parameter Management**: `params.yaml` for hyperparameters, tracked by DVC

### Negative
- **No Visual Pipeline UI** - *Mitigation: Use `dvc dag` for terminal visualization, generate Mermaid diagrams for docs*
- **No Native Scheduling** - *Mitigation: GitHub Actions cron triggers for daily/weekly runs*
- **Linear Pipeline Assumption** - *Mitigation: Current workflow is linear; if DAG complexity grows, reassess*
- **Large File Handling** - *Mitigation: DVC handles large files via remote storage; ensure `.dvcignore` configured*

### Neutral / Risks
- **Team Learning Curve** - *Mitigation: DVC CLI is Git-like; document common commands in CONTRIBUTING.md*
- **Remote Storage Costs** - *Monitoring: Set S3 lifecycle policies, monitor bucket size*

---

## Implementation Notes

- Pipeline defined in `dvc.yaml` with 7 stages
- Parameters in `params.yaml`, accessed via `dvc.api.params_show()`
- Remote storage configured via `dvc remote add -d storage s3://bucket/path`
- Artifacts cached in `.dvc/cache`, pushed to remote with `dvc push`
- GitHub Actions workflow includes `dvc pull` before pipeline, `dvc push` after

---

## Related ADRs

- [ADR-002: MLflow for Experiment Tracking](002-use-mlflow-for-experiment-tracking.md)
- [ADR-003: FastAPI for Model Serving](003-use-fastapi-for-model-serving.md)

---

## Revision History

| Date | Version | Author | Changes |
|------|---------|--------|---------|
| 2024-01-15 | 1.0 | Meet Zala | Initial version |