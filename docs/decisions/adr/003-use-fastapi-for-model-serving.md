# ADR-003: Use FastAPI for Model Serving

**Status**: Accepted
**Date**: 2024-01-15
**Author**: Meet Zala
**Deciders**: Meet Zala

---

## Context

The project needs a model serving layer to expose trained models via REST API for real-time inference. The serving layer must provide health checks, metrics, input validation, and be deployable as a Docker container.

Constraints:
- Low latency (<100ms p99 for single prediction)
- Prometheus metrics exposition
- Input validation and serialization
- Docker-first deployment
- Python ecosystem (model is sklearn)
- Free/self-hosted, no vendor lock-in
- Support for batch and single predictions

---

## Decision

**We will use FastAPI with Uvicorn for model serving.**

---

## Alternatives Considered

| Alternative | Pros | Cons | Verdict |
|-------------|------|------|---------|
| **TorchServe** | Multi-model, batching, model management, metrics | PyTorch-specific, complex config, overkill for sklearn | Rejected |
| **Triton Inference Server** | High performance, multi-framework, concurrent model execution, dynamic batching | Heavy, complex, requires GPU for best value, steep learning curve | Rejected |
| **BentoML** | Model store, API server, Docker image building, Yatai deployment | Abstraction layer over FastAPI, adds complexity, newer | Rejected |
| **MLflow Model Server** | Built-in, serves MLflow models directly | Limited customization, no batch endpoint, basic metrics | Rejected |
| **Flask + Gunicorn** | Simple, mature | No async, no built-in validation, no OpenAPI, slower | Rejected |
| **FastAPI + Uvicorn** | Async, fast, Pydantic validation, auto OpenAPI, Prometheus integration, Docker-friendly, Python-native | Single-threaded per worker (use multiple workers) | **Accepted** |

---

## Consequences

### Positive
- **Performance**: Async + Uvicorn workers handle concurrent requests efficiently
- **Validation**: Pydantic models for request/response schemas with automatic docs
- **Observability**: `prometheus-fastapi-instrumentator` provides metrics out of the box
- **Developer Experience**: Auto-generated Swagger UI (`/docs`), ReDoc (`/redoc`)
- **Docker Friendly**: Small images, fast startup, health check support
- **Extensible**: Easy to add auth, rate limiting, caching, batching
- **Testing**: TestClient for fast unit/integration tests

### Negative
- **Single-Threaded Workers** - *Mitigation: Run multiple Uvicorn workers (`--workers 4`), use Gunicorn as process manager in production*
- **No Built-in Model Management** - *Mitigation: Custom ModelManager class handles loading, versioning, hot-reload*
- **No Native Batching Optimization** - *Mitigation: Implemented `/predict` batch endpoint; for high throughput, consider Triton later*

### Neutral / Risks
- **ASGI vs WSGI** - *Mitigation: Uvicorn is ASGI; compatible with modern Python async ecosystem*
- **Dependency on Starlette/Pydantic** - *Monitoring: Pin versions, test upgrades*

---

## Implementation Notes

- **Endpoints**:
  - `GET /health` - Liveness probe (service up)
  - `GET /ready` - Readiness probe (model loaded)
  - `POST /predict` - Batch prediction
  - `POST /predict_single` - Single prediction convenience
  - `GET /model/info` - Model metadata, version, schema
  - `GET /metrics` - Prometheus metrics
- **Model Loading**: Joblib for sklearn, lazy-loaded on startup
- **Preprocessing**: Preprocessor (scaler/encoder) loaded with model, applied in `/predict`
- **Metrics**: Custom Prometheus metrics for predictions, latency, errors
- **Configuration**: Environment variables for port, model path, log level
- **Docker**: Multi-stage build, non-root user, health check

---

## Related ADRs

- [ADR-002: MLflow for Experiment Tracking](002-use-mlflow-for-experiment-tracking.md)
- [ADR-004: Deployment Gate on Model Metrics](004-deployment-gate-on-model-metrics.md)

---

## Revision History

| Date | Version | Author | Changes |
|------|---------|--------|---------|
| 2024-01-15 | 1.0 | Meet Zala | Initial version |