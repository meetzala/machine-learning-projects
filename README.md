# ML Project - Production-Ready MLOps Template

[![CI/CD](https://github.com/meetzala/machine-learning-projects/actions/workflows/ci-cd.yml/badge.svg)](https://github.com/meetzala/machine-learning-projects/actions/workflows/ci-cd.yml)
[![DVC](https://img.shields.io/badge/DVC-Pipeline-blue)](https://dvc.org/)
[![MLflow](https://img.shields.io/badge/MLflow-Tracking-orange)](https://mlflow.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-Serving-green)](https://fastapi.tiangolo.com/)
[![Prometheus](https://img.shields.io/badge/Prometheus-Monitoring-red)](https://prometheus.io/)
[![Grafana](https://img.shields.io/badge/Grafana-Dashboards-orange)](https://grafana.com/)
[![Docker](https://img.shields.io/badge/Docker-Containerized-blue)](https://www.docker.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

> A production-ready MLOps project template featuring end-to-end ML pipeline orchestration, experiment tracking, model serving, monitoring, and drift detection.

## 🎯 Quick Start

```bash
# Clone and setup
git clone https://github.com/meetzala/machine-learning-projects.git
cd machine-learning-projects

# Install dependencies
pip install -r requirements.txt
pip install -e .

# Start local stack (API + MLflow + Prometheus + Grafana)
docker-compose up -d

# Run training pipeline
dvc repro

# Access services
# API:        http://localhost:8000/docs
# MLflow:     http://localhost:5000
# Grafana:    http://localhost:3000 (admin/admin)
# Prometheus: http://localhost:9090
```

## 🏗️ Architecture

### System Context

```mermaid
C4Context
title System Context - ML Project Platform

Person(ds, "Data Scientist", "Experiments, training, analysis")
Person(mle, "ML Engineer", "Deployment, monitoring, ops")
Person(user, "API Consumer", "Real-time predictions")

System_Boundary(platform, "ML Project Platform") {
    System(api, "Model API", "FastAPI + Prometheus")
    System(mlflow, "MLflow", "Tracking + Registry")
    System(dvc, "DVC", "Pipeline + Versioning")
    System(mon, "Monitoring", "Prometheus + Grafana")
    System(drift, "Drift Detection", "Evidently AI")
}

System_Ext(gh, "GitHub", "Source, CI/CD, Registry")
System_Ext(render, "Render.com", "Hosting (Free Tier)")
System_Ext(s3, "S3/MinIO", "Artifact Storage")

Rel(ds, gh, "Push code")
Rel(ds, dvc, "Run pipelines")
Rel(ds, mlflow, "Track experiments")
Rel(mle, gh, "Review, tag releases")
Rel(mle, mon, "Monitor dashboards")
Rel(mle, drift, "Review alerts")
Rel(user, api, "POST /predict")
Rel(api, mlflow, "Load models")
Rel(api, mon, "Expose metrics")
Rel(gh, render, "Deploy on tag")
Rel(dvc, s3, "Artifacts")
Rel(mlflow, s3, "Models")
```

### Container Diagram

```mermaid
C4Container
title Container Diagram - ML Project Platform

Container_Boundary(p, "Platform") {
    Container(api, "Model API", "FastAPI, Uvicorn", "REST, Health, Metrics")
    Container(mlflow, "MLflow", "Python, SQLite/PG", "Tracking, Registry")
    Container(prom, "Prometheus", "Go", "Metrics Collection")
    Container(graf, "Grafana", "TypeScript/Go", "Dashboards")
    Container(dvc, "DVC", "Python", "Pipelines, Versioning")
    Container(drift, "Drift", "Python, Evidently", "Drift Detection")
}

ContainerDb(db, "MLflow DB", "SQLite/PostgreSQL", "Experiments, Models")
ContainerDb(store, "Artifacts", "S3/MinIO", "Models, Data, Reports")

Rel(api, mlflow, "Load Model", "HTTP")
Rel(api, prom, "Metrics", "HTTP")
Rel(prom, api, "Scrape", "HTTP")
Rel(graf, prom, "Query", "PromQL")
Rel(dvc, store, "Push/Pull", "S3")
Rel(mlflow, store, "Artifacts", "S3")
Rel(mlflow, db, "Metadata", "SQL")
Rel(drift, store, "Read Data", "File")
```

### Inference Flow

```mermaid
flowchart LR
    Client[API Client] --> LB[Load Balancer]
    LB --> API[FastAPI /predict]
    API --> MM[Model Manager]
    MM --> Pre[Preprocessor]
    Pre --> Model[Sklearn Model]
    Model --> Post[Probabilities]
    Post --> Client
    API --> Prom[Prometheus Metrics]
    Prom --> Grafana[Grafana Dashboards]
```

## ✨ Features

| Feature | Technology | Status |
|---------|------------|--------|
| **Pipeline Orchestration** | DVC | ✅ |
| **Data Versioning** | DVC + S3 | ✅ |
| **Experiment Tracking** | MLflow | ✅ |
| **Model Registry** | MLflow | ✅ |
| **Model Serving** | FastAPI + Uvicorn | ✅ |
| **Input Validation** | Pydantic | ✅ |
| **Prometheus Metrics** | prometheus-client | ✅ |
| **Grafana Dashboards** | Grafana (provisioned) | ✅ |
| **Data Drift Detection** | Evidently AI | ✅ |
| **Deployment Gate** | Metric thresholds | ✅ |
| **Containerization** | Docker (multi-stage) | ✅ |
| **CI/CD** | GitHub Actions | ✅ |
| **Load Testing** | k6 | ✅ |
| **Architecture Docs** | C4 + ADRs | ✅ |

## 📁 Project Structure

```
machine-learning-projects/
├── .github/workflows/          # CI/CD pipelines
├── configs/                    # Configuration files
├── data/                       # Raw data (gitignored)
├── artifacts/                  # DVC-tracked artifacts (models, data, reports)
├── docs/
│   ├── architecture/           # C4 diagrams, system design
│   └── decisions/adr/          # Architecture Decision Records
├── k6/                         # Load test scripts
├── monitoring/
│   ├── prometheus.yml          # Prometheus config
│   └── grafana/                # Grafana provisioning
├── src/mlprojects/
│   ├── components/             # Pipeline components
│   │   ├── data_ingestion.py
│   │   ├── data_validation.py
│   │   ├── data_transformation.py
│   │   ├── model_trainer.py    # MLflow autologging
│   │   ├── model_evaluation.py
│   │   └── data_drift_detector.py
│   ├── pipelines/              # DVC pipeline stages
│   ├── serving/                # FastAPI model server
│   │   └── api.py
│   ├── config/                 # Configuration management
│   ├── utils/                  # Utilities
│   └── exception.py / logger.py
├── tests/                      # Unit & integration tests
├── dvc.yaml                    # DVC pipeline definition
├── params.yaml                 # Pipeline parameters
├── Dockerfile                  # Multi-stage build
├── docker-compose.yml          # Local development stack
├── requirements.txt            # Python dependencies
└── setup.py                    # Package setup
```

## 🚀 Deployment

### Local Development

```bash
# Start full stack
docker-compose up -d

# Run training pipeline
dvc repro

# Run drift detection
python -m mlprojects.components.data_drift_detector

# View API docs
open http://localhost:8000/docs
```

### Production (Render.com Free Tier)

1. **Connect Repository**: Link GitHub repo to Render
2. **Create Services**:
   - **Web Service**: Docker, auto-deploy on push to main
   - **PostgreSQL**: For MLflow (free tier)
   - **Redis**: Optional, for caching
3. **Environment Variables**:
   ```env
   MLFLOW_TRACKING_URI=postgresql://user:pass@host:5432/mlflow
   MLFLOW_ARTIFACT_ROOT=s3://bucket/mlflow
   AWS_ACCESS_KEY_ID=***
   AWS_SECRET_ACCESS_KEY=***
   ```
4. **Custom Domain**: Configure in Render dashboard

### Kubernetes (Future)

```bash
# Helm chart (to be created)
helm install ml-project ./helm/ml-project \
  --set mlflow.postgresql.enabled=true \
  --set prometheus.retention=30d
```

## 📊 Monitoring

### Key Metrics

| Metric | Description | Target |
|--------|-------------|--------|
| `http_request_duration_seconds` | API latency (p50/p95/p99) | p99 < 500ms |
| `prediction_duration_seconds` | Model inference latency | p99 < 100ms |
| `predictions_total` | Prediction throughput | > 100 req/s |
| `model_load_status` | Model health (1=loaded) | 1 |
| `drift_share` | Fraction of drifted features | < 0.3 |

### Grafana Dashboards

- **ML Project Overview**: API health, latency, predictions, errors
- **Drift Detection**: Drift trends, feature-level details
- **Training Pipeline**: Run duration, metrics, artifacts

### Alerting Rules (Future)

```yaml
# prometheus/rules/alerts.yml
groups:
  - name: ml-project
    rules:
      - alert: HighPredictionLatency
        expr: histogram_quantile(0.99, rate(prediction_duration_seconds_bucket[5m])) > 0.5
        for: 5m
        labels: {severity: warning}
        annotations:
          summary: "Prediction p99 > 500ms"
      - alert: DataDriftDetected
        expr: drift_share > 0.3
        for: 0m
        labels: {severity: critical}
        annotations:
          summary: "Data drift detected: {{ $value | humanizePercentage }} features drifted"
```

## 🔄 Drift Detection

Run manually:
```bash
python -m mlprojects.components.data_drift_detector \
  --reference artifacts/reference_data.parquet \
  --current artifacts/current_data.parquet \
  --threshold 0.3
```

Automated via GitHub Actions cron (daily at 2 AM UTC).

## ⚙️ Configuration

All pipeline parameters in `params.yaml`:

```yaml
# Key sections
data_ingestion:      # Source, split ratios
data_validation:     # Thresholds for missing, correlation
data_transformation: # Scaling, encoding, imbalance
model:               # Algorithm, hyperparameters
evaluation:          # Metrics, threshold optimization
deploy:              # Deployment gate thresholds
drift:               # Drift detection sensitivity
api:                 # Server config
mlflow:              # Tracking URI, experiment name
```

## 🧪 Testing

```bash
# Unit tests
pytest tests/ -v --cov=src/mlprojects

# Load test (requires running API)
cd k6 && k6 run -e BASE_URL=http://localhost:8000 load-test.js

# Pipeline test
dvc repro --dry-run
```

## 📖 Documentation

| Document | Description |
|----------|-------------|
| [System Design](docs/architecture/system-design.md) | C4 diagrams, data flows, tradeoffs |
| [ADR Index](docs/decisions/adr/) | Architecture Decision Records |
| [Operations Guide](docs/operations/) | Runbooks, PromQL cheatsheet (TODO) |

## ⚠️ Limitations & Known Issues

> **Honest assessment of current limitations — these are intentional tradeoffs or future work items.**

### Data & Pipeline
- **No Data Contracts**: Schema validation uses basic checks; Great Expectations integration planned
- **Linear Pipeline Only**: DVC pipeline is sequential; no parallel/branching stages
- **No Feature Store**: Features recomputed per run; Feast integration for consistency planned
- **Single Dataset Assumption**: Pipeline expects one dataset; multi-source not supported

### Model Training
- **Limited Algorithms**: Only 3 sklearn classifiers; no XGBoost/LightGBM/Neural Networks yet
- **Basic Hyperparameter Tuning**: GridSearchCV only; Optuna/Bayesian optimization planned
- **No Cross-Validation in Gate**: Deployment gate uses holdout metrics; CV scores not enforced
- **No Model Validation Stage**: Missing model validation (fairness, robustness, adversarial)

### Model Serving
- **No Authentication**: API open; JWT/OAuth2 planned for production
- **No Rate Limiting**: Add Redis-backed rate limiter for public endpoints
- **Single Model**: No A/B testing, champion/challenger, or model routing
- **Cold Start**: Model loads on startup; no lazy loading for multiple models
- **Python GIL**: Single-threaded inference; use multiple Uvicorn workers

### Monitoring & Observability
- **No Distributed Tracing**: OpenTelemetry integration planned
- **No Log Aggregation**: Structured logging exists but no central log store (Loki/ELK)
- **Basic Alerting**: Grafana alerting only; Alertmanager with PagerDuty/Slack planned
- **Short Retention**: Prometheus 15d default; long-term storage (Thanos/S3) needed

### Infrastructure
- **SQLite MLflow Backend**: Not concurrent-safe; PostgreSQL required for team use
- **Local Artifact Store**: DVC/MLflow use local paths; S3/MinIO config needed for team
- **No Secrets Management**: GitHub Actions secrets only; Vault/SealedSecrets for K8s
- **Render.com Limitations**: Free tier sleeps after 15min; cold start ~30s

### Testing & Quality
- **Limited Test Coverage**: Unit tests only; integration/e2e tests needed
- **No Contract Testing**: API schema changes not automatically validated
- **No Chaos Engineering**: Resilience testing not implemented

### Security
- **No Input Sanitization Beyond Pydantic**: Adversarial input handling not implemented
- **No Model Signing/Verification**: Supply chain security (Sigstore) planned
- **CORS Wildcard**: `allow_origins=["*"]` for development; restrict in production

## 🗺️ Roadmap

### Phase 1: Production Hardening (Q1 2025)
- [ ] PostgreSQL for MLflow
- [ ] S3/MinIO for artifacts
- [ ] JWT authentication on API
- [ ] Rate limiting
- [ ] Alertmanager + Slack/PagerDuty

### Phase 2: ML Capabilities (Q2 2025)
- [ ] Feature store (Feast)
- [ ] Optuna hyperparameter optimization
- [ ] Model validation (fairness, robustness)
- [ ] A/B testing framework

### Phase 3: Platform Features (Q3 2025)
- [ ] Multi-model serving + routing
- [ ] Feature store integration
- [ ] Kubernetes Helm charts
- [ ] GitOps with ArgoCD

## 🤝 Contributing

1. Fork the repository
2. Create feature branch: `git checkout -b feature/amazing-feature`
3. Run tests: `pytest tests/ -v`
4. Run linting: `ruff check src/ && black --check src/`
5. Commit: `git commit -m 'feat: add amazing feature'`
6. Push: `git push origin feature/amazing-feature`
7. Open Pull Request

See [CONTRIBUTING.md](CONTRIBUTING.md) for detailed guidelines.

## 📝 License

MIT License - see [LICENSE](LICENSE) for details.

## 🙏 Acknowledgments

- [DVC](https://dvc.org/) for pipeline orchestration
- [MLflow](https://mlflow.org/) for experiment tracking
- [FastAPI](https://fastapi.tiangolo.com/) for model serving
- [Evidently AI](https://evidentlyai.com/) for drift detection
- [Prometheus](https://prometheus.io/) & [Grafana](https://grafana.com/) for monitoring
- [k6](https://k6.io/) for load testing

---

**Built with ❤️ for the MLOps community**

*Last updated: 2024-01-15 | Template version: 1.0.0*