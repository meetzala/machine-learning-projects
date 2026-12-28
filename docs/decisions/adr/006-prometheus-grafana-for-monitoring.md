# ADR-006: Prometheus + Grafana for Monitoring & Observability

**Status**: Accepted
**Date**: 2024-01-15
**Author**: Meet Zala
**Deciders**: Meet Zala

---

## Context

The model serving API and ML pipeline need comprehensive observability: metrics collection, visualization, alerting, and dashboards. The solution must be free/open-source, self-hostable, and work consistently across local, staging, and production environments.

Constraints:
- Metrics: HTTP latency, prediction latency, throughput, error rates, custom business metrics
- Dashboards: Code-defined (GitOps), version-controlled
- Alerting: Threshold-based, multi-channel (future)
- Cost: Free for development and small production
- Kubernetes-ready for future migration

---

## Decision

**We will use Prometheus for metrics collection/storage and Grafana for visualization/dashboards.**

---

## Alternatives Considered

| Alternative | Pros | Cons | Verdict |
|-------------|------|------|---------|
| **Datadog** | Full APM, logs, traces, metrics, great UI | Expensive ($31/host/mo), vendor lock-in, SaaS only | Rejected |
| **New Relic** | Full observability, free tier (100GB/mo) | Vendor lock-in, complex pricing, SaaS | Rejected |
| **Grafana Cloud** | Managed Prometheus/Grafana, generous free tier | SaaS, data leaves infrastructure, limited retention on free | Rejected |
| **AWS CloudWatch / Azure Monitor** | Native cloud integration | Vendor lock-in, limited PromQL, expensive at scale | Rejected |
| **VictoriaMetrics / Thanos** | Prometheus-compatible, better compression, long-term storage | Additional complexity, not needed for current scale | Rejected (future) |
| **Prometheus + Grafana (self-hosted)** | Free, open source, PromQL, GitOps dashboards, K8s native, no vendor lock-in | Operational burden (storage, HA, upgrades) | **Accepted** |

---

## Consequences

### Positive
- **Zero Cost**: Free forever, no per-host/per-metric pricing
- **PromQL**: Powerful query language for complex aggregations
- **GitOps Dashboards**: JSON provisioning, version-controlled in `monitoring/grafana/dashboards/`
- **Kubernetes Native**: ServiceMonitor, PodMonitor, Prometheus Operator for future K8s migration
- **Ecosystem**: Exporters for everything (node, postgres, kafka, nginx, etc.)
- **Consistent Across Environments**: Same stack local → staging → production

### Negative
- **Operational Burden** - *Mitigation: Docker Compose for local, managed services (Grafana Cloud) for production if needed*
- **Storage Growth** - *Mitigation: Default 15d retention; configure `--storage.tsdb.retention.time=30d`; remote write to S3 for long-term*
- **No Built-in Alerting** - *Mitigation: Add Alertmanager (future); for now, Grafana alerting or custom PromQL rules*
- **Single Point of Failure** - *Mitigation: For production, run HA Prometheus pair + Thanos/Cortex*

### Neutral / Risks
- **Metric Cardinality** - *Monitoring: Avoid high-cardinality labels (user_id, request_id); use bounded labels (endpoint, status_code, model_version)*
- **Learning Curve** - *Mitigation: Document common PromQL queries in `docs/operations/promql-cheatsheet.md`*

---

## Implementation Notes

- **Prometheus Config**: `monitoring/prometheus.yml` with scrape jobs for API, MLflow, node-exporter
- **Grafana Provisioning**:
  - Datasources: `monitoring/grafana/datasources/datasources.yml`
  - Dashboards: `monitoring/grafana/dashboards/dashboard.yml` + JSON dashboards
- **Key Dashboards**:
  - `ml-project-overview.json` - API health, latency, predictions, errors
  - Future: `drift-detection.json`, `training-pipeline.json`, `business-metrics.json`
- **Application Metrics** (in `api.py`):
  - `http_requests_total` - Counter by method, endpoint, status
  - `http_request_duration_seconds` - Histogram
  - `predictions_total` - Counter by model_version, prediction
  - `prediction_duration_seconds` - Histogram
  - `model_load_status` - Gauge
  - `active_model_version` - Gauge
- **Scrape Interval**: 15s default, 10s for API

---

## Related ADRs

- [ADR-003: FastAPI for Model Serving](003-use-fastapi-for-model-serving.md)

---

## Revision History

| Date | Version | Author | Changes |
|------|---------|--------|---------|
| 2024-01-15 | 1.0 | Meet Zala | Initial version |