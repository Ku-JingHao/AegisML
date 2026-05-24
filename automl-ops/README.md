# AegisML — AutoML Ops Platform

**Autonomous MLOps Pipeline for Production-Grade Model Lifecycle Management**

AegisML is a full-stack, production-quality MLOps platform that autonomously
monitors deployed models for data drift, triggers distributed retraining,
evaluates governance gates, and promotes or rolls back model versions — all
with end-to-end audit trails and real-time observability.

---

## Architecture Overview

```
┌─────────────────────────────────────────────────────────────────────────┐
│                          AegisML Platform                               │
│                                                                         │
│  Prediction Traffic                                                      │
│       │                                                                 │
│       ▼                                                                 │
│  TrafficRouter ──► Ray Serve Deployment (Production / Canary)           │
│       │                    │                                            │
│       │              PredictionLogger                                   │
│       │                    │                                            │
│       ▼                    ▼                                            │
│   Kafka Topics ◄─────────────────                                       │
│       │                                                                 │
│       ▼                                                                 │
│  KafkaConsumer ──► PostgreSQL (prediction_logs) + S3 (Parquet)          │
│                          │                                              │
│                          ▼                                              │
│            ┌─────────────────────────┐                                  │
│            │   DriftMonitoringFlow   │  (Metaflow, every 6h)           │
│            └─────────────────────────┘                                  │
│                          │                                              │
│            ┌─────────────▼──────────┐                                  │
│            │  MonitoringCoordinator │  (Ray Actor)                     │
│            └─────────────┬──────────┘                                  │
│                   ┌──────┴──────┐                                       │
│                   ▼             ▼                                       │
│           ModelMonitorActor  ModelMonitorActor  ...                     │
│                   │                                                     │
│          DriftReport (PSI, KS, JS, WD, Chi2, Cosine)                   │
│                   │                                                     │
│                   ▼                                                     │
│           ┌───────────────┐                                             │
│           │ DriftClassifer│  (covariate/label/concept/quality)         │
│           └───────────────┘                                             │
│                   │                                                     │
│           Threshold Breach?                                             │
│                   │                                                     │
│                   ▼                                                     │
│            ┌──────────────┐                                             │
│            │RetrainingFlow│  (Metaflow)                                │
│            └──────────────┘                                             │
│                   │                                                     │
│            Ray Tune HPO ──► Best Model                                  │
│                   │                                                     │
│         ┌─────────▼──────────┐                                         │
│         │  6-Gate Promotion  │  (perf, fairness, stability,            │
│         │     Engine         │   calibration, schema, canary)          │
│         └────────────────────┘                                         │
│                   │                    │                                │
│            ┌──────┘              ┌─────┘                               │
│            ▼                     ▼                                      │
│    CanaryDeploymentFlow    Archive Candidate                            │
│            │                                                            │
│    Observe 10% traffic                                                  │
│            │                                                            │
│      Healthy?──Yes──► Promote to Production                             │
│            │                                                            │
│            No──────► RollbackFlow                                       │
│                                                                         │
│  Observability: Prometheus ──► Grafana Fleet Dashboard                  │
│  Audit:         PostgreSQL (audit_log) + MLflow tags                   │
└─────────────────────────────────────────────────────────────────────────┘
```

---

## Quick Start — Local Development

### Prerequisites

- Docker Desktop (with Docker Compose)
- Python 3.11+
- Git

### 1. Clone and Configure

```bash
git clone <repo-url> aegisml
cd aegisml/automl-ops
cp .env.example .env
# Edit .env with your preferred passwords / ports
```

### 2. Start All Services

```bash
docker-compose up -d
```

This starts:

| Service | Port | Description |
|---------|------|-------------|
| PostgreSQL | 5432 | Metadata DB (prediction_logs, audit_log, drift_records) |
| MinIO | 9000 / 9001 | S3-compatible artifact store |
| MLflow | 5000 | Experiment tracking + Model Registry |
| Kafka + Zookeeper | 9092 | Prediction log streaming |
| Ray Head | 6379 / 8265 | Distributed compute cluster |
| Ray Worker × 2 | — | Compute workers |
| Prometheus | 9090 | Metrics scraping |
| Grafana | 3000 | Dashboards |

Wait for all services to be healthy:

```bash
docker-compose ps
```

### 3. Install Python Dependencies

```bash
pip install -e ".[dev]"
```

### 4. Verify Services

```bash
# MLflow UI
open http://localhost:5000

# Ray Dashboard
open http://localhost:8265

# Grafana (admin/admin)
open http://localhost:3000

# MinIO Console
open http://localhost:9001
```

---

## Running the Drift Monitoring Pipeline

### Single Drift Check (Smoke Test)

```bash
# From automl-ops/ directory
python flows/drift_monitoring_flow.py run \
    --monitoring_interval_hours 0 \
    --max_concurrent 4
```

Confirm the drift monitoring run appears in MLflow:

```bash
open http://localhost:5000/#/experiments
# Look for "drift_monitoring" experiment
```

### Scheduled Monitoring (Production)

```bash
# Run every 6 hours via cron
python flows/drift_monitoring_flow.py run --schedule "0 */6 * * *"

# Or run manually any time
python flows/drift_monitoring_flow.py run
```

---

## Running the Retraining Pipeline

### Trigger Retraining Manually

```bash
python flows/retraining_flow.py run \
    --model_id fraud_model \
    --model_type xgboost \
    --lookback_days 90 \
    --trigger manual
```

### Dry Run (Gates Only, No Promotion)

```bash
python flows/retraining_flow.py run \
    --model_id fraud_model \
    --dry_run
```

---

## Canary Deployment

### Deploy a Staging Model to 10% Traffic

```bash
python flows/canary_deployment_flow.py run \
    --model_id fraud_model \
    --candidate_version 3 \
    --canary_pct 10 \
    --observation_minutes 120
```

### Emergency Rollback

```bash
# Roll back to most recent Archived version
python flows/rollback_flow.py run \
    --model_id fraud_model \
    --reason "P1 incident: error rate spike"

# Roll back to a specific version
python flows/rollback_flow.py run \
    --model_id fraud_model \
    --target_version 2 \
    --reason "Critical bug in v3"
```

---

## Ray Serve Deployment

```bash
# Deploy a model to Ray Serve
python serving/ray_serve_deployment.py \
    --model_id fraud_model \
    --version Production

# Send an inference request
curl -X POST http://localhost:8080/ \
    -H "Content-Type: application/json" \
    -d '{"features": {"amount": 150.0, "merchant_category": "online"}}'
```

---

## Running Tests

```bash
# All unit + integration tests
python -m pytest tests/unit/ tests/integration/ -v \
    --override-ini="addopts=" \
    -p "no:fugue_test"

# Unit tests only (fast, no ML training)
python -m pytest tests/unit/ -v --override-ini="addopts="

# With coverage
python -m pytest tests/ --cov=. --cov-report=term-missing \
    --override-ini="addopts="
```

**Current test count: 85 tests, all passing.**

---

## Directory Structure

```
automl-ops/
├── config.py                          # Centralised Pydantic settings
├── models.py                          # Shared Pydantic data models
├── conftest.py                        # pytest configuration
├── pyproject.toml                     # Dependencies + tool config
├── docker-compose.yml                 # Local dev environment
├── .env.example                       # Environment variable template
│
├── flows/                             # Metaflow orchestration flows
│   ├── drift_monitoring_flow.py       # Scheduled drift monitoring
│   ├── retraining_flow.py             # Triggered retraining + HPO
│   ├── canary_deployment_flow.py      # Gradual traffic rollout
│   └── rollback_flow.py               # Emergency rollback
│
├── monitoring/                        # Drift detection layer
│   ├── actors/
│   │   ├── model_monitor_actor.py     # Per-model Ray actor
│   │   └── monitoring_coordinator.py  # Fleet coordinator Ray actor
│   ├── metrics/
│   │   ├── drift_metrics.py           # PSI, KS, KL, JS, WD, Chi2, Cosine
│   │   └── performance_proxy.py       # Proxy AUC estimator
│   └── drift_classifier/
│       ├── train_meta_model.py        # Drift type classifier training
│       └── classify_drift.py          # Inference: covariate/label/concept
│
├── training/                          # Model training layer
│   ├── ray_tune_config.py             # Distributed HPO configuration
│   └── adapters/
│       ├── base_adapter.py            # Abstract ModelAdapter interface
│       ├── xgboost_adapter.py         # XGBoost implementation
│       ├── lightgbm_adapter.py        # LightGBM implementation
│       ├── pytorch_adapter.py         # PyTorch MLP implementation
│       └── huggingface_adapter.py     # HuggingFace Transformers
│
├── governance/                        # Model governance layer
│   ├── fairness_metrics.py            # Demographic parity, equalized odds
│   ├── promotion_gate.py              # 6-gate promotion engine
│   └── audit_logger.py               # Full lifecycle audit trail
│
├── registry/                          # MLflow registry layer
│   ├── baseline_logger.py             # Baseline statistics to MLflow
│   ├── drift_logger.py                # Drift metrics to MLflow + Postgres
│   ├── promotion_manager.py           # Auto-promotion executor
│   └── rollback_manager.py            # High-level rollback API
│
├── serving/                           # Model serving layer
│   ├── prediction_logger.py           # Async Kafka prediction logger
│   ├── traffic_router.py              # Canary / A/B traffic splitter
│   └── ray_serve_deployment.py        # Ray Serve deployment wrapper
│
├── ingestion/                         # Data ingestion layer
│   ├── kafka_consumer.py              # Prediction log consumer → Postgres/S3
│   ├── data_validator.py              # Great Expectations contract validator
│   └── feature_store_client.py        # Feast feature store wrapper
│
├── contracts/                         # Data contract YAML files
│   ├── fraud_model_v2.yaml
│   └── churn_model_v1.yaml
│
├── observability/                     # Monitoring & alerting configs
│   ├── prometheus.yml
│   ├── alerts/
│   │   ├── drift_alerts.yaml
│   │   └── infra_alerts.yaml
│   └── grafana/
│       ├── fleet_overview.json
│       └── datasources.yml
│
├── k8s/                               # Kubernetes manifests
│   ├── ray-cluster.yaml               # Ray head + workers + HPA
│   ├── mlflow-deployment.yaml         # MLflow + secrets
│   └── kafka-statefulset.yaml         # Kafka 3-node cluster + Zookeeper
│
├── scripts/
│   └── init_postgres.sql              # DB schema initialisation
│
└── tests/
    ├── unit/
    │   ├── test_drift_metrics.py
    │   ├── test_models.py
    │   ├── test_data_validator.py
    │   ├── test_fairness_metrics.py
    │   └── test_adapters.py
    └── integration/
        └── test_retraining_flow.py
```

---

## Key Environment Variables

Copy `.env.example` to `.env` and configure:

| Variable | Description | Default |
|----------|-------------|---------|
| `MLFLOW_TRACKING_URI` | MLflow server URL | `http://localhost:5000` |
| `POSTGRES_URL` | PostgreSQL connection string | `postgresql://...` |
| `KAFKA_BOOTSTRAP_SERVERS` | Kafka broker addresses | `localhost:9092` |
| `S3_ENDPOINT_URL` | MinIO / S3 endpoint | `http://localhost:9000` |
| `RAY_HEAD_ADDRESS` | Ray cluster address | `auto` |
| `DRIFT_PSI_WARN` | PSI warning threshold | `0.10` |
| `DRIFT_PSI_CRITICAL` | PSI critical threshold | `0.25` |
| `RETRAINING_COOLDOWN_HOURS` | Minimum hours between retrains | `24` |
| `GRAFANA_ADMIN_PASSWORD` | Grafana admin password | `admin` |

---

## Kubernetes Deployment

### Prerequisites

- Kubernetes cluster (1.27+)
- kubectl + Helm 3
- Persistent volumes for Kafka and PostgreSQL

### Deploy

```bash
# Create namespace
kubectl apply -f k8s/mlflow-deployment.yaml  # Creates namespace + secrets

# Update secrets in mlflow-deployment.yaml before deploying!
# Replace all CHANGE_ME values with real values from a secrets manager.

# Deploy Ray cluster
kubectl apply -f k8s/ray-cluster.yaml

# Deploy Kafka
kubectl apply -f k8s/kafka-statefulset.yaml

# Verify
kubectl get pods -n automl-ops
```

---

## Observability Runbook

### Drift Alert Fired

1. Check Grafana Fleet Overview (`http://grafana:3000/d/fleet-overview`)
2. Identify model with critical PSI (red row in heatmap)
3. Check MLflow `drift_monitoring` experiment for most recent run
4. If retraining cooldown has not elapsed, trigger manually:
   ```bash
   python flows/retraining_flow.py run --model_id <model_id> --trigger manual
   ```

### Canary Degradation

1. RollbackFlow is auto-triggered by CanaryDeploymentFlow
2. Verify in Grafana: canary error rate panel
3. Check audit log: `SELECT * FROM audit_log WHERE event_type = 'rollback' ORDER BY created_at DESC LIMIT 5;`

### Emergency Rollback (< 2 minutes SLA)

```bash
python flows/rollback_flow.py run \
    --model_id <model_id> \
    --reason "P0: <describe issue>" \
    --triggered_by "<your-name>"
```

### Verify Rollback Success

```bash
# Check registry stage
python -c "
import mlflow
mlflow.set_tracking_uri('http://localhost:5000')
from mlflow.tracking import MlflowClient
c = MlflowClient()
print(c.get_latest_versions('<model_id>', stages=['Production']))
"
```

---

## Non-Functional Requirements

| Requirement | Target | Implementation |
|-------------|--------|----------------|
| Drift check latency | < 30s per model | Ray parallel actors |
| Retraining trigger | < 5 min after detection | DriftMonitoringFlow → RetrainingFlow |
| Rollback time | < 2 minutes | RollbackFlow (registry + routing) |
| Fleet monitoring | 100+ models concurrently | MonitoringCoordinator fan-out |
| Audit retention | 2 years | PostgreSQL `audit_log` |
| Prediction log retention | 90 days online, 2 years S3 | KafkaConsumer flush policy |

---

## Contributing

1. All functions must have Google-style docstrings and full type hints.
2. All secrets via environment variables — never hardcoded.
3. New modules must have corresponding unit tests with ≥ 90% coverage.
4. Run `ruff check . && black --check .` before committing.
