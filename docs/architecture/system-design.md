# ML Project - System Design Documentation

## Overview

This document describes the architecture of the ML Project, a production-ready machine learning platform template featuring end-to-end MLOps capabilities including data versioning, model training, experiment tracking, model serving, monitoring, and drift detection.

---

## C4 Architecture Diagrams

### Level 1: System Context Diagram

```mermaid
C4Context
title System Context Diagram - ML Project Platform

Person(data_scientist, "Data Scientist", "Trains models, runs experiments, analyzes results")
Person(ml_engineer, "ML Engineer", "Deploys models, manages infrastructure, monitors production")
Person(external_user, "External User", "Consumes model predictions via API")

System_Boundary(ml_platform, "ML Project Platform") {
    System(api, "Model Serving API", "FastAPI + Prometheus metrics")
    System(mlflow, "MLflow Tracking", "Experiment tracking & model registry")
    System(dvc, "DVC Pipeline", "Data & model versioning, reproducible pipelines")
    System(monitoring, "Monitoring Stack", "Prometheus + Grafana dashboards")
    System(drift, "Drift Detection", "Evidently AI data drift monitoring")
}

System_Ext(github, "GitHub", "Source control, CI/CD, container registry")
System_Ext(render, "Render.com", "Free hosting for API & MLflow")
System_Ext(s3, "S3/MinIO", "Artifact storage (models, data, reports)")

Rel(data_scientist, github, "Push code, trigger CI/CD")
Rel(data_scientist, dvc, "Run pipelines, version data")
Rel(data_scientist, mlflow, "Track experiments, register models")
Rel(ml_engineer, github, "Review PRs, tag releases")
Rel(ml_engineer, monitoring, "Monitor production metrics")
Rel(ml_engineer, drift, "Review drift alerts")
Rel(external_user, api, "GET /health, POST /predict")
Rel(api, mlflow, "Load registered models")
Rel(api, monitoring, "Expose /metrics endpoint")
Rel(github, render, "Deploy on push/tag")
Rel(dvc, s3, "Push/pull artifacts")
Rel(mlflow, s3, "Store model artifacts")
```

### Level 2: Container Diagram

```mermaid
C4Container
title Container Diagram - ML Project Platform

Container_Boundary(platform, "ML Project Platform") {
    Container(api, "Model Serving API", "Python, FastAPI, Uvicorn", "REST API for predictions, health checks, Prometheus metrics")
    Container(mlflow, "MLflow Server", "Python, MLflow, SQLite/PostgreSQL", "Experiment tracking, model registry, artifact storage")
    Container(prometheus, "Prometheus", "Go, Prometheus", "Metrics collection & storage")
    Container(grafana, "Grafana", "TypeScript/Go, Grafana", "Visualization & dashboards")
    Container(dvc, "DVC Pipeline", "Python, DVC", "Data ingestion, validation, transformation, training, evaluation")
    Container(drift, "Drift Detection", "Python, Evidently AI", "Data drift detection & reporting")
}

ContainerDb(sqlite, "MLflow DB", "SQLite/PostgreSQL", "Experiments, runs, models, parameters, metrics")
ContainerDb(artifacts, "Artifact Store", "S3/MinIO/Local", "Model binaries, data files, reports, preprocessors")

Rel(api, mlflow, "Loads registered models", "HTTP/REST")
Rel(api, prometheus, "Exposes /metrics", "HTTP")
Rel(prometheus, api, "Scrapes metrics", "HTTP")
Rel(grafana, prometheus, "Queries metrics", "PromQL")
Rel(dvc, artifacts, "Pushes/pulls data & models", "S3 API")
Rel(mlflow, artifacts, "Stores model artifacts", "S3 API")
Rel(mlflow, sqlite, "Reads/writes metadata", "SQL")
Rel(drift, artifacts, "Reads reference/current data", "File I/O")
```

### Level 3: Component Diagram - Model Serving API

```mermaid
C4Component
title Component Diagram - Model Serving API

Container_Boundary(api, "Model Serving API") {
    Component(router, "API Router", "FastAPI", "Routes requests to handlers")
    Component(health, "Health Check", "FastAPI", "GET /health, GET /ready")
    Component(predict, "Prediction Endpoint", "FastAPI", "POST /predict, POST /predict_single")
    Component(model_info, "Model Info", "FastAPI", "GET /model/info")
    Component(metrics, "Metrics Endpoint", "Prometheus Client", "GET /metrics")
    Component(model_mgr, "Model Manager", "Python", "Loads model, handles versioning, preprocesses input")
    Component(prom_metrics, "Prometheus Metrics", "prometheus-client", "Counters, Histograms, Gauges")
}

Container(mlflow, "MLflow", "Model Registry")

Rel(router, health, "Delegates")
Rel(router, predict, "Delegates")
Rel(router, model_info, "Delegates")
Rel(router, metrics, "Delegates")
Rel(predict, model_mgr, "Calls predict()")
Rel(model_mgr, mlflow, "Loads model from registry (optional)")
Rel(model_mgr, prom_metrics, "Records prediction metrics")
Rel(health, model_mgr, "Checks model load status")
```

---

## Data Flow Description

### 1. Training Pipeline Flow

```
┌─────────────┐     ┌─────────────┐     ┌─────────────┐     ┌─────────────┐
│ Data Source │────▶│  Ingestion  │────▶│ Validation  │────▶│Transform &  │
│  (CSV/DB)   │     │  (DVC)      │     │  (DVC)      │     │  Split      │
└─────────────┘     └─────────────┘     └─────────────┘     └──────┬──────┘
                                                                   │
                                                                   ▼
┌─────────────┐     ┌─────────────┐     ┌─────────────┐     ┌─────────────┐
│  Artifact   │◀────│  MLflow     │◀────│  Training   │◀────│  Train/Val  │
│   Store     │     │  Tracking   │     │  (DVC)      │     │   Arrays    │
└─────────────┘     └─────────────┘     └─────────────┘     └─────────────┘
       │                                    │
       │         ┌─────────────┐            │
       └────────▶│ Evaluation  │────────────┘
                 │  (DVC)      │
                 └──────┬──────┘
                        │
                        ▼
                 ┌─────────────┐
                 │ Deployment  │
                 │   Gate      │
                 └──────┬──────┘
                        │
              ┌─────────┴─────────┐
              ▼                   ▼
        ┌─────────┐         ┌─────────┐
        │ Deploy  │         │ Reject  │
        │ to API  │         │ & Alert │
        └─────────┘         └─────────┘
```

### 2. Inference Flow

```
External User
      │
      ▼
┌─────────────┐
│  Load       │
│  Balancer   │
└──────┬──────┘
       │
       ▼
┌─────────────┐     ┌─────────────┐
│  FastAPI    │────▶│ Model       │
│  /predict   │     │ Manager     │
└─────────────┘     └──────┬──────┘
                           │
              ┌────────────┼────────────┐
              ▼            ▼            ▼
        ┌─────────┐  ┌──────────┐ ┌──────────┐
        │Preprocess│  │ Predict  │ │Postprocess│
        │(scaler)  │  │ (model)  │ │(probas)  │
        └─────────┘  └──────────┘ └──────────┘
                           │
                           ▼
                    ┌──────────────┐
                    │ Prometheus   │
                    │ Metrics      │
                    └──────────────┘
                           │
                           ▼
                    ┌──────────────┐
                    │   Grafana    │
                    │  Dashboards  │
                    └──────────────┘
```

---

## Key Design Decisions & Tradeoffs

### 1. Orchestration: DVC over Airflow/Prefect

**Decision**: Use DVC for pipeline orchestration instead of Airflow/Prefect.

**Rationale**:
- ✅ Lightweight, no separate scheduler service needed
- ✅ Native data versioning with Git-like semantics
- ✅ Works with any cloud storage (S3, GCS, Azure, SSH)
- ✅ Reproducible pipelines with `dvc repro`
- ❌ No built-in UI for pipeline visualization
- ❌ Limited scheduling (relies on cron/GitHub Actions)
- ❌ No native support for complex DAGs with dynamic tasks

**Alternative Considered**: Apache Airflow - rejected due to operational overhead for a template project.

### 2. Experiment Tracking: MLflow over Weights & Biases/ClearML

**Decision**: MLflow as the experiment tracking backend.

**Rationale**:
- ✅ Open source, self-hosted, no vendor lock-in
- ✅ Integrated model registry with versioning
- ✅ Supports multiple backends (SQLite, PostgreSQL, MySQL)
- ✅ Native sklearn/pytorch/tensorflow autologging
- ❌ UI less polished than W&B
- ❌ No built-in hyperparameter optimization (use Optuna separately)

### 3. Model Serving: FastAPI over TorchServe/Triton/BentoML

**Decision**: Custom FastAPI service with Prometheus instrumentation.

**Rationale**:
- ✅ Full control over preprocessing, postprocessing, business logic
- ✅ Native Prometheus metrics via `prometheus-fastapi-instrumentator`
- ✅ Easy to extend with authentication, rate limiting, batching
- ✅ Lightweight, fast startup (<1s)
- ❌ Manual work for model optimization (ONNX, TensorRT)
- ❌ No built-in model repository management (handled by MLflow)

**Alternative**: BentoML - good but adds abstraction layer; Triton - overkill for single-model serving.

### 3. Monitoring: Prometheus + Grafana over Datadog/CloudWatch

**Decision**: Self-hosted Prometheus/Grafana stack.

**Rationale**:
- ✅ Free, open source, no per-host costs
- ✅ Rich query language (PromQL)
- ✅ Grafana dashboards as code (JSON provisioning)
- ✅ Works identically in dev/staging/prod
- ❌ Operational burden (storage, retention, HA)
- ❌ No built-in alerting (Alertmanager separate)

### 4. Drift Detection: Evidently AI over WhyLogs/Deepchecks

**Decision**: Evidently AI for data drift monitoring.

**Rationale**:
- ✅ Beautiful HTML reports for stakeholder communication
- ✅ Comprehensive metrics (drift, quality, target drift)
- ✅ Pandas-native, works with any tabular data
- ✅ Programmable API for CI/CD integration
- ❌ Memory intensive for large datasets (>100k rows)
- ❌ No built-in streaming/incremental drift detection

### 5. Deployment: Render.com Free Tier for Demo

**Decision**: Render.com for zero-cost production deployment.

**Rationale**:
- ✅ Free tier: 750 hrs/month, auto-sleep, custom domains, HTTPS
- ✅ Native Docker support, GitHub integration
- ✅ Managed PostgreSQL (for MLflow) on free tier
- ❌ Sleeps after 15 min inactivity (cold start ~30s)
- ❌ Limited resources (512 MB RAM, shared CPU)
- ❌ Not suitable for production workloads

---

## Non-Functional Requirements

| Requirement | Target | Implementation |
|-------------|--------|----------------|
| **Availability** | 99.9% (staging) | Health checks, graceful shutdown, Render auto-restart |
| **Latency (p99)** | < 500ms | FastAPI async, model caching, connection pooling |
| **Throughput** | 200 req/s | Uvicorn workers, horizontal scaling |
| **Model Load Time** | < 5s | Joblib serialization, lazy loading |
| **Data Freshness** | < 24h | Daily DVC pipeline via GitHub Actions cron |
| **Drift Detection** | Daily | Scheduled GitHub Actions + Evidently |
| **Metric Retention** | 30 days | Prometheus TSDB default |
| **Artifact Retention** | 90 days | S3 lifecycle policies |

---

## Security Considerations

| Layer | Measures |
|-------|----------|
| **Network** | HTTPS enforced, CORS configured, no public MLflow UI |
| **API** | Input validation (Pydantic), rate limiting (future), auth (future) |
| **Container** | Non-root user, distroless base image, minimal dependencies |
| **Secrets** | GitHub Actions secrets, environment variables, no hardcoded creds |
| **Data** | S3 encryption at rest, IAM least-privilege access |

---

## Scaling Strategy

### Horizontal Scaling (API)
```yaml
# docker-compose.yml or k8s deployment
replicas: 3  # Start with 3, scale based on CPU/memory
resources:
  limits:
    memory: "1Gi"
    cpu: "1000m"
```

### Vertical Scaling (MLflow)
- Migrate SQLite → PostgreSQL for concurrent access
- Use managed PostgreSQL (RDS, Cloud SQL) for production

### Storage Scaling
- S3/MinIO for artifacts (unlimited)
- Prometheus: remote write to Thanos/Cortex for long-term retention

### Model Serving Scaling
- Multiple model versions behind single API (A/B testing)
- Batch prediction endpoint for high-throughput async workloads

---

## Disaster Recovery

| Scenario | RTO | RPO | Mitigation |
|----------|-----|-----|------------|
| API pod crash | < 30s | 0 | Health checks, auto-restart, stateless |
| MLflow DB corruption | < 1h | < 24h | Daily SQLite backup to S3 |
| Model artifact loss | < 1h | 0 | DVC + S3 versioning, MLflow registry |
| Drift detection failure | < 24h | 24h | Alert on missing drift report |

---

## Future Improvements

1. **Authentication & Authorization**: JWT/OAuth2 for API, RBAC for MLflow
2. **Model Optimization**: ONNX export, TensorRT, quantization
3. **Feature Store**: Feast integration for consistent feature engineering
4. **A/B Testing**: Built-in traffic splitting, statistical significance
5. **Auto-retraining**: Trigger on drift alert + performance threshold
6. **Multi-model Serving**: Model router for ensemble/champion-challenger
7. **Data Contracts**: Great Expectations for pipeline data validation
8. **Kubernetes Deployment**: Helm charts, ArgoCD GitOps