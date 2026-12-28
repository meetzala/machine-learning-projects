# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- Complete MLOps pipeline with DVC orchestration
- MLflow experiment tracking with autologging
- FastAPI model serving with Prometheus metrics
- Evidently AI data drift detection
- Grafana dashboards with Prometheus
- GitHub Actions CI/CD pipeline
- Multi-stage Docker build
- Architecture documentation (C4, ADRs)
- k6 load testing

### Changed
- Refactored into modular package structure
- Centralized configuration via params.yaml + configs/config.yaml

### Fixed
- N/A (initial release)

---

## [1.0.0] - 2024-01-15

### Added
- **Pipeline Orchestration**: DVC pipeline with 7 stages (ingestion → validation → transformation → training → evaluation → drift detection → deployment gate)
- **Experiment Tracking**: MLflow integration with sklearn autologging, model registry, artifact storage
- **Model Serving**: FastAPI REST API with `/predict`, `/predict_single`, `/health`, `/ready`, `/model/info`, `/metrics`
- **Input Validation**: Pydantic models for request/response validation
- **Monitoring**: Prometheus metrics (latency, throughput, errors, predictions) + Grafana dashboards
- **Drift Detection**: Evidently AI for data drift, target drift, data quality with HTML reports
- **Deployment Gate**: Configurable metric thresholds (F1, precision, recall, ROC-AUC) blocking deployment
- **Containerization**: Multi-stage Dockerfile, docker-compose for local stack
- **CI/CD**: GitHub Actions with lint, test, DVC pipeline, Docker build, staging/prod deployment
- **Load Testing**: k6 script with realistic stages (ramp, stress, spike, recovery)
- **Architecture Docs**: C4 diagrams (Context, Container, Component), tradeoffs, scaling strategy
- **ADRs**: 6 Architecture Decision Records (DVC, MLflow, FastAPI, Deployment Gate, Drift Detection, Prometheus/Grafana)
- **Limitations Section**: Honest assessment of current constraints

### Changed
- N/A

### Fixed
- N/A

---

## [0.1.0] - 2024-01-01

### Added
- Initial project structure
- Basic DVC pipeline
- MLflow integration
- FastAPI serving
- Basic documentation

---

## Release Notes Template

### [X.Y.Z] - YYYY-MM-DD

#### Added
- New features

#### Changed
- Changes to existing functionality

#### Deprecated
- Soon-to-be removed features

#### Removed
- Removed features

#### Fixed
- Bug fixes

#### Security
- Vulnerability fixes

---

## Version History

| Version | Date | Description |
|---------|------|-------------|
| 1.0.0 | 2024-01-15 | First production-ready release |
| 0.1.0 | 2024-01-01 | Initial prototype |

---

## Upgrade Guide

### From 0.x to 1.0.0

**Breaking Changes:**
- Package structure changed to `src/mlprojects/`
- Configuration moved to `params.yaml` + `configs/config.yaml`
- Pipeline stages restructured in `dvc.yaml`
- API endpoints modified

**Migration Steps:**
1. Update imports: `from mlprojects.components import ...`
2. Move local config to `configs/config.yaml`
3. Re-run `dvc repro` to regenerate artifacts
4. Update Docker image references

---

## Support Policy

| Version | Status | Support Until |
|---------|--------|---------------|
| 1.x | Active | 2025-01-15 |
| 0.x | Deprecated | 2024-07-01 |

---

## Links

- [GitHub Releases](https://github.com/meetzala/machine-learning-projects/releases)
- [Docker Images](https://github.com/meetzala/machine-learning-projects/pkgs/container/machine-learning-projects)
- [Documentation](https://github.com/meetzala/machine-learning-projects/tree/main/docs)