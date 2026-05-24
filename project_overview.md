# AutoML Ops: Autonomous MLOps Pipeline for Production-Grade Model Lifecycle Management

> **Project Blueprint v1.0** — End-to-End Architecture for Distributed Model Monitoring, Automated Retraining, and Governed Deployment

---

## Table of Contents

1. [Executive Summary](#1-executive-summary)
2. [Problem Statement & Motivation](#2-problem-statement--motivation)
3. [System Overview](#3-system-overview)
4. [Technology Stack](#4-technology-stack)
5. [Detailed Architecture](#5-detailed-architecture)
   - 5.1 [Ingestion & Feature Layer](#51-ingestion--feature-layer)
   - 5.2 [Distributed Monitoring Engine (Ray)](#52-distributed-monitoring-engine-ray)
   - 5.3 [Lifecycle & Experiment Brain (MLflow)](#53-lifecycle--experiment-brain-mlflow)
   - 5.4 [Orchestration & Decision Engine (Metaflow)](#54-orchestration--decision-engine-metaflow)
   - 5.5 [Retraining Pipeline](#55-retraining-pipeline)
   - 5.6 [Deployment & Serving Layer](#56-deployment--serving-layer)
   - 5.7 [Observability & Alerting Layer](#57-observability--alerting-layer)
6. [End-to-End Workflow](#6-end-to-end-workflow)
7. [Drift Detection Design](#7-drift-detection-design)
8. [Auto-Retraining Decision Logic](#8-auto-retraining-decision-logic)
9. [Model Promotion & Governance](#9-model-promotion--governance)
10. [Advanced Capabilities](#10-advanced-capabilities)
11. [Data Contracts & Schemas](#11-data-contracts--schemas)
12. [Project Directory Structure](#12-project-directory-structure)
13. [Implementation Roadmap](#13-implementation-roadmap)
14. [Non-Functional Requirements](#14-non-functional-requirements)
15. [Key Design Decisions & Tradeoffs](#15-key-design-decisions--tradeoffs)
16. [Glossary](#16-glossary)

---

## 1. Executive Summary

**AutoML Ops** is a production-grade, autonomous MLOps control plane designed to monitor, maintain, and govern the health of machine learning models at scale. Rather than addressing a single model in isolation, this system acts as a **control tower** over an entire fleet of deployed models — continuously observing input data distributions, detecting statistical drift, estimating performance degradation, and autonomously triggering governed retraining and deployment pipelines.

The system is built on three pillars:

| Pillar | Technology | Role |
|--------|-----------|------|
| **Distributed Compute** | Ray | Parallel drift detection and distributed training |
| **Lifecycle Management** | MLflow | Experiment tracking, model registry, drift logging |
| **Orchestration** | Metaflow | Workflow automation, decision logic, reproducibility |

This blueprint is intended as a **complete specification** for building the system from scratch, suitable for engineering teams, ML platform engineers, and senior ML engineers seeking to implement a scalable, auditable, and automated model maintenance platform.

---

## 2. Problem Statement & Motivation

### 2.1 The Production ML Problem

Deploying a machine learning model is not the finish line — it is the starting line. In production, models face a set of continuous, compounding challenges:

| Challenge | Description | Consequence |
|-----------|-------------|-------------|
| **Data Drift** | Input feature distributions shift over time | Predictions become unreliable |
| **Concept Drift** | The relationship between inputs and outputs changes | Model logic becomes outdated |
| **Label Shift** | Output label frequencies change in production | Class-imbalanced performance degradation |
| **Stale Features** | Upstream data pipelines change schemas or semantics | Silent prediction errors |
| **Delayed Feedback** | Ground truth labels arrive late or never | Blind performance monitoring |
| **Model Staleness** | No retraining cadence; model diverges from reality | Accumulated business impact |

### 2.2 Real-World Use Cases Addressed

- **Financial Services**: Fraud detection models degrade as fraud patterns evolve
- **E-Commerce**: Recommendation models drift as user preferences change seasonally
- **SaaS Platforms**: Churn prediction degrades as product features and pricing change
- **Insurance & Lending**: Risk pricing models become miscalibrated with macroeconomic shifts

### 2.3 What This System Provides

- **Automated detection** of statistical drift across 50+ models simultaneously
- **Proxy performance estimation** without ground truth labels
- **Policy-governed retraining** triggered by measurable thresholds
- **Canary deployments** with automated rollback on degradation
- **Full audit trail** of every model version, decision, and metric

---

## 3. System Overview

```
┌─────────────────────────────────────────────────────────────────────────┐
│                        AUTOML OPS CONTROL PLANE                         │
│                                                                         │
│  ┌──────────────┐    ┌──────────────────────────────────────────────┐   │
│  │  Production  │    │              MONITORING LAYER                │   │
│  │   Serving    │───▶│  Ray Cluster: Parallel Drift Detection       │   │
│  │   Layer      │    │  (PSI, KL, KS, Embedding Distance)          │   │
│  └──────────────┘    └────────────────────┬─────────────────────────┘   │
│                                           │                             │
│  ┌──────────────┐    ┌───────────────────▼─────────────────────────┐   │
│  │   Feature    │    │            LIFECYCLE LAYER (MLflow)          │   │
│  │   Store /    │───▶│  Experiment Tracking · Model Registry        │   │
│  │   Data Lake  │    │  Drift Time-Series · Baseline Storage        │   │
│  └──────────────┘    └────────────────────┬─────────────────────────┘   │
│                                           │                             │
│                       ┌──────────────────▼─────────────────────────┐   │
│                       │         ORCHESTRATION LAYER (Metaflow)      │   │
│                       │  Drift Monitor Flow · Retrain Flow          │   │
│                       │  Promotion Flow · Rollback Flow             │   │
│                       └────────────────────┬─────────────────────────┘  │
│                                            │                            │
│                       ┌──────────────────▼─────────────────────────┐   │
│                       │         DEPLOYMENT & GOVERNANCE LAYER       │   │
│                       │  Canary · Shadow · Blue-Green · Rollback    │   │
│                       └─────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────────────────┘
```

The system is **model-agnostic** — it operates only on:
- Input features (any shape or modality)
- Output predictions (class probabilities, scores, embeddings)
- Optional: Ground truth labels (when available)

---

## 4. Technology Stack

### 4.1 Core Components

| Component | Technology | Purpose |
|-----------|-----------|---------|
| Distributed Compute | **Ray 2.x** | Parallel actor-based monitoring, distributed training |
| Experiment Tracking | **MLflow 2.x** | Run logging, metric history, artifact storage |
| Model Registry | **MLflow Model Registry** | Versioning, stage transitions, governance |
| Orchestration | **Metaflow 2.x** | Workflow DAGs, branching, retry, scheduling |
| Feature Store | **Feast / Tecton** | Offline/online feature retrieval, point-in-time joins |
| Serving | **BentoML / Seldon Core** | REST/gRPC model serving with traffic splitting |
| Message Queue | **Apache Kafka** | Real-time prediction log streaming |
| Object Storage | **AWS S3 / GCS** | Artifact storage, dataset snapshots |
| Metadata DB | **PostgreSQL** | Drift records, audit logs, threshold configs |
| Orchestration Scheduler | **Apache Airflow / Argo** | Cron-triggered Metaflow pipelines |
| Observability | **Prometheus + Grafana** | System and model health dashboards |
| Alerting | **PagerDuty / Slack Webhooks** | Threshold breach notifications |
| Container Runtime | **Docker + Kubernetes** | Deployment infrastructure |

### 4.2 Python Libraries

```
ray[serve]==2.x
mlflow==2.x
metaflow==2.x
scipy
numpy
pandas
scikit-learn
shap
evidently
alibi-detect
feast
bentoml
kafka-python
prometheus-client
great-expectations
```

---

## 5. Detailed Architecture

### 5.1 Ingestion & Feature Layer

**Purpose**: Capture production predictions and inputs in real time, and maintain a versioned baseline dataset for drift comparison.

#### Components

- **Prediction Logger**: A lightweight middleware injected into each model serving endpoint. Every inference call logs:
  - `request_id`
  - `model_id` + `model_version`
  - Input feature vector
  - Output prediction(s) + probability scores
  - Timestamp
  - Optional: Ground truth label (if available)

- **Kafka Topic per Model**: Each model has a dedicated topic (`predictions.fraud_model.v2`). This decouples monitoring from serving latency.

- **Prediction Consumer**: A Kafka consumer writes incoming prediction logs to:
  - A rolling window table in PostgreSQL (last 7/14/30 days)
  - Parquet files in S3 (long-term storage)

- **Baseline Dataset**: At training time, the feature distribution of the training set is computed and stored in MLflow as a baseline artifact:
  - Feature-level statistics: mean, std, min, max, percentiles
  - Distribution histogram per feature
  - Categorical value frequencies
  - Dataset schema and hash

#### Data Contracts

Each model registers a **data contract** at training time:
```yaml
model_id: fraud_model_v2
feature_schema:
  - name: transaction_amount
    dtype: float
    required: true
  - name: merchant_category
    dtype: categorical
    required: true
drift_thresholds:
  psi_warn: 0.10
  psi_critical: 0.25
  ks_warn: 0.05
  performance_proxy_floor: 0.82
retraining_policy:
  trigger: "psi_critical OR performance_proxy_floor_breach"
  cooldown_hours: 24
```

---

### 5.2 Distributed Monitoring Engine (Ray)

**Purpose**: Compute statistical drift metrics across all deployed models simultaneously using distributed actors.

#### Architecture

```
Ray Cluster
│
├── MonitoringCoordinator (Ray Actor)
│   ├── Schedules model checks
│   └── Aggregates results
│
├── ModelMonitorActor[fraud_model] (Ray Actor)
├── ModelMonitorActor[recommendation_model] (Ray Actor)
├── ModelMonitorActor[pricing_model] (Ray Actor)
└── ModelMonitorActor[churn_model] (Ray Actor)
    │
    ├── fetch_production_window()
    ├── load_baseline_from_mlflow()
    ├── compute_drift_metrics()
    │   ├── PSI (Population Stability Index)
    │   ├── KS Statistic (Kolmogorov-Smirnov)
    │   ├── KL Divergence
    │   ├── Jensen-Shannon Distance
    │   ├── Wasserstein Distance (for continuous)
    │   ├── Chi-squared test (for categorical)
    │   └── Embedding cosine distance (for NLP/Vision)
    ├── compute_performance_proxy()
    └── log_results_to_mlflow()
```

#### ModelMonitorActor Specification

```python
@ray.remote
class ModelMonitorActor:
    """
    Stateful Ray actor responsible for monitoring a single deployed model.
    One actor per model_id. Actors are long-lived and reused across cycles.
    """

    def __init__(self, model_id: str, config: MonitorConfig):
        self.model_id = model_id
        self.config = config
        self.mlflow_client = MlflowClient()
        self.baseline = self._load_baseline()

    def _load_baseline(self) -> BaselineStats:
        """Load pre-computed training baseline from MLflow artifacts."""
        ...

    def run_monitoring_cycle(self, window_days: int = 7) -> DriftReport:
        """Execute a full drift check and return a structured report."""
        production_data = self._fetch_production_window(window_days)
        drift_metrics = self._compute_drift(production_data)
        performance_proxy = self._estimate_performance(production_data)
        self._log_to_mlflow(drift_metrics, performance_proxy)
        return DriftReport(
            model_id=self.model_id,
            drift_metrics=drift_metrics,
            performance_proxy=performance_proxy,
            threshold_breached=self._evaluate_thresholds(drift_metrics),
            timestamp=datetime.utcnow()
        )
```

#### Drift Metric Reference

| Metric | Type | Best For | Threshold (Warn / Critical) |
|--------|------|----------|-----------------------------|
| PSI | Continuous / Categorical | Overall feature stability | 0.10 / 0.25 |
| KS Statistic | Continuous | Distribution shape comparison | 0.05 / 0.10 |
| KL Divergence | Continuous | Probability distribution shift | 0.10 / 0.30 |
| Chi-Squared | Categorical | Category frequency shift | p < 0.05 / p < 0.01 |
| JS Distance | Any | Symmetric, bounded version of KL | 0.05 / 0.15 |
| Wasserstein | Continuous | Earth mover's distance | Domain-specific |
| Cosine Distance | Embedding | NLP/Vision model monitoring | 0.05 / 0.15 |

#### Distributed Computation for Large Datasets

For models with millions of rows or hundreds of features, Ray distributes computation:

```python
@ray.remote
def compute_feature_drift(feature_name: str, production: np.ndarray, 
                           baseline: np.ndarray) -> FeatureDriftResult:
    """Compute all drift metrics for a single feature in parallel."""
    return FeatureDriftResult(
        feature=feature_name,
        psi=compute_psi(production, baseline),
        ks_stat=ks_2samp(production, baseline).statistic,
        js_distance=compute_js_distance(production, baseline)
    )

# Dispatched in parallel across all features
futures = [
    compute_feature_drift.remote(feat, prod_data[feat], baseline[feat])
    for feat in feature_list
]
results = ray.get(futures)
```

#### Performance Proxy Estimation

When ground truth labels are unavailable (common in real-time scoring scenarios), a **meta-model** estimates likely performance degradation:

- **Input to meta-model**: Rolling drift metrics over time (last N monitoring cycles)
- **Output**: Predicted AUC / RMSE / F1 range
- **Training**: Historically validated on periods where labels eventually became available
- This approach is logged as a separate MLflow experiment: `meta_model_perf_proxy`

---

### 5.3 Lifecycle & Experiment Brain (MLflow)

**Purpose**: Serve as the system of record for all model versions, drift signals, training experiments, and promotion decisions.

#### MLflow Structure

```
MLflow Tracking Server
│
├── Experiment: baseline_training/
│   └── Run per model: stores baseline feature stats, schema, dataset hash
│
├── Experiment: drift_monitoring/
│   └── Run per monitoring cycle per model:
│       ├── Metrics: psi_transaction_amount, ks_score, aggregate_drift_index
│       ├── Metrics: performance_proxy_auc, confidence_interval_lower
│       └── Tags: model_id, window_days, triggered_retrain
│
├── Experiment: retraining/
│   └── Run per retrain event:
│       ├── Params: training_data_hash, feature_set_version, hyperparameters
│       ├── Metrics: val_auc, val_f1, fairness_score, drift_score
│       └── Artifacts: model pickle, feature importances, SHAP plots
│
└── Model Registry
    ├── fraud_model
    │   ├── Version 1 (Production) — current live model
    │   ├── Version 2 (Staging)    — candidate after retraining
    │   └── Version 3 (Archived)   — previous production
    ├── recommendation_model
    └── churn_model
```

#### Baseline Logging (at Training Time)

```python
with mlflow.start_run(experiment_name="baseline_training"):
    mlflow.log_params({
        "model_id": model_id,
        "training_date": training_date,
        "dataset_hash": compute_sha256(training_data),
        "num_features": len(feature_names),
        "num_samples": len(training_data)
    })
    mlflow.log_dict(feature_baseline_stats, "baseline/feature_stats.json")
    mlflow.log_dict(drift_thresholds, "baseline/thresholds.json")
    mlflow.sklearn.log_model(model, "model", registered_model_name=model_id)
```

#### Drift Signal Logging (per Monitoring Cycle)

```python
with mlflow.start_run(experiment_name="drift_monitoring", tags={"model_id": model_id}):
    # Log per-feature drift metrics
    for feature, metrics in drift_results.items():
        mlflow.log_metric(f"psi_{feature}", metrics.psi)
        mlflow.log_metric(f"ks_{feature}", metrics.ks_stat)

    # Log aggregate scores
    mlflow.log_metric("aggregate_drift_index", aggregate_drift)
    mlflow.log_metric("performance_proxy_auc", proxy_auc)

    # Log decision outcome
    mlflow.set_tag("retrain_triggered", str(retrain_decision))
    mlflow.set_tag("drift_classification", drift_type)  # covariate/label/concept
```

#### Model Registry Stage Transitions

```
Registered ──► None ──► Staging ──► Production ──► Archived
                              ▲
                         (Promoted only if
                          governance checks pass)
```

---

### 5.4 Orchestration & Decision Engine (Metaflow)

**Purpose**: Automate the full lifecycle as a versioned, reproducible, retry-capable workflow. Metaflow manages branching logic, step-level retry, artifact versioning, and conditional promotion.

#### Flow 1: Drift Monitoring Flow

```
DriftMonitoringFlow

start
  └─► fetch_active_models         # Query model registry for all Production models
       └─► run_ray_drift_checks   # Dispatch Ray monitoring actors (fan-out)
            └─► collect_results   # Aggregate DriftReport objects
                 └─► evaluate_thresholds
                      ├─► [retrain_required == True]  ──► trigger_retraining
                      └─► [retrain_required == False] ──► no_action
                           └─► end
```

```python
class DriftMonitoringFlow(FlowSpec):

    @schedule(cron="0 */6 * * *")  # Every 6 hours
    @step
    def start(self):
        self.active_models = get_production_models_from_registry()
        self.next(self.run_ray_drift_checks)

    @step
    def run_ray_drift_checks(self):
        # Fan out to Ray cluster — all models checked in parallel
        self.drift_reports = run_parallel_drift_checks(self.active_models)
        self.next(self.evaluate_thresholds)

    @step
    def evaluate_thresholds(self):
        self.retrain_queue = [
            r for r in self.drift_reports 
            if r.threshold_breached and not r.in_cooldown
        ]
        self.next(self.trigger_retraining, foreach="retrain_queue")

    @step
    def trigger_retraining(self):
        model_id = self.input.model_id
        launch_retraining_flow(model_id)
        self.next(self.join)

    @step
    def join(self, inputs):
        self.results = [i for i in inputs]
        self.next(self.end)

    @step
    def end(self):
        log_monitoring_cycle_summary(self.results)
```

#### Flow 2: Auto-Retraining Flow

```
RetrainingFlow

start
  └─► validate_data_contract      # Confirm schema hasn't changed unexpectedly
       └─► data_pull               # Pull fresh training window from data lake
            └─► feature_engineering
                 └─► ray_distributed_training   # Fan-out hyperparameter search
                      └─► evaluation
                           └─► mlflow_log_and_register
                                └─► promotion_decision
                                     ├─► promote_to_staging
                                     └─► rollback_candidate
```

```python
class RetrainingFlow(FlowSpec):

    model_id = Parameter("model_id", required=True)

    @retry(times=3)
    @step
    def data_pull(self):
        self.train_data = fetch_training_window(
            model_id=self.model_id,
            lookback_days=90
        )
        self.next(self.feature_engineering)

    @resources(cpu=4, memory=8000)
    @step
    def ray_distributed_training(self):
        # Distributed hyperparameter search via Ray Tune
        self.best_model, self.best_params = run_ray_tune_training(
            train_data=self.train_data,
            model_type=self.model_config.model_type
        )
        self.next(self.evaluation)

    @step
    def promotion_decision(self):
        production_metrics = get_production_model_metrics(self.model_id)
        self.should_promote = (
            self.new_metrics.auc > production_metrics.auc
            and self.new_metrics.fairness_score >= self.config.fairness_threshold
            and self.new_metrics.drift_score < production_metrics.drift_score
        )
        self.next(self.promote_to_staging if self.should_promote else self.rollback)
```

#### Flow 3: Canary Deployment Flow

```
CanaryDeploymentFlow

start
  └─► deploy_canary_10pct         # Route 10% traffic to new model version
       └─► monitor_canary_window  # 2-hour observation window (Ray monitoring)
            ├─► [canary_healthy]  ──► promote_to_100pct ──► archive_old_model
            └─► [canary_degraded] ──► rollback ──► alert_team
```

---

### 5.5 Retraining Pipeline

**Purpose**: Retrain any model in the fleet using fresh production data, with distributed hyperparameter search via Ray.

#### Retraining Architecture

```
Data Pull Layer
  ├── Pull last 90-day window from feature store
  ├── Apply point-in-time join to prevent label leakage
  └── Validate schema against data contract

Feature Engineering Layer
  ├── Run registered feature transformer pipeline
  ├── Handle new categories (OOV encoding)
  └── Produce train/validation/test splits (80/10/10)

Distributed Training Layer (Ray)
  ├── Ray Tune: parallel hyperparameter search
  │   ├── ASHA scheduler for early stopping
  │   └── Bayesian optimization for sampling
  ├── Ray Train: distributed model training (for deep learning)
  └── Cross-validation in parallel

Evaluation Layer
  ├── Standard metrics: AUC, F1, Precision, Recall, RMSE
  ├── Fairness metrics: demographic parity, equalized odds
  ├── Calibration: Brier score, reliability diagrams
  ├── SHAP-based feature importance comparison vs. production model
  └── Residual drift: does new model reduce observed drift?

MLflow Registration
  ├── Log all metrics, params, artifacts
  ├── Register as new model version in Registry
  └── Tag: retrain_trigger, data_window, baseline_hash
```

#### Model-Agnostic Design

The retraining pipeline supports any model type through a `ModelAdapter` interface:

```python
class ModelAdapter(ABC):
    """Abstract base for model-type-specific training logic."""

    @abstractmethod
    def train(self, X_train, y_train, params: dict) -> Any: ...

    @abstractmethod
    def predict(self, X: pd.DataFrame) -> np.ndarray: ...

    @abstractmethod
    def get_feature_importance(self) -> dict: ...

# Concrete implementations
class XGBoostAdapter(ModelAdapter): ...
class LightGBMAdapter(ModelAdapter): ...
class PyTorchAdapter(ModelAdapter): ...     # Deep learning
class HuggingFaceAdapter(ModelAdapter): ... # NLP / Transformers
class ProphetAdapter(ModelAdapter): ...     # Time-series
```

---

### 5.6 Deployment & Serving Layer

**Purpose**: Serve models with traffic management, canary support, shadow mode, and rollback capability.

#### Deployment Strategies

| Strategy | Description | Use Case |
|----------|-------------|----------|
| **Blue-Green** | Full cutover between two identical environments | Low-risk, fast rollback |
| **Canary** | Gradual traffic shift (10% → 50% → 100%) | High-risk model types |
| **Shadow Mode** | New model runs silently without serving responses | Pre-validation before live traffic |
| **A/B Testing** | Sustained split for business metric comparison | Recommendation models |

#### Traffic Splitting Configuration

```yaml
# BentoML / Seldon traffic routing config
model_id: fraud_model
deployment_strategy: canary
traffic_split:
  production_v1: 90
  staging_v2: 10
canary_evaluation:
  window_hours: 2
  success_metric: false_positive_rate
  threshold: production_v1_fpr * 1.05  # Allow max 5% degradation
  auto_promote: true
  rollback_on_failure: true
```

#### Ray Serve Integration

```python
@serve.deployment(num_replicas=3, ray_actor_options={"num_cpus": 2})
class ModelServingActor:
    def __init__(self, model_id: str, version: str):
        self.model = load_model_from_registry(model_id, version)
        self.logger = PredictionLogger(model_id, version)

    async def __call__(self, request: starlette.requests.Request):
        features = await request.json()
        prediction = self.model.predict(features)
        self.logger.log(features, prediction)  # Async to Kafka
        return {"prediction": prediction}
```

---

### 5.7 Observability & Alerting Layer

**Purpose**: Provide full visibility into system health and model behavior through dashboards and automated alerts.

#### Grafana Dashboards

1. **Fleet Overview Dashboard**
   - Drift index per model (heatmap)
   - Models in warning / critical state
   - Retraining pipeline status

2. **Model Deep-Dive Dashboard**
   - Feature-level drift time series
   - Prediction distribution over time
   - Performance proxy trend

3. **Infrastructure Dashboard**
   - Ray cluster utilization
   - Kafka consumer lag
   - MLflow server health

#### Alert Policies

| Alert | Trigger | Severity | Action |
|-------|---------|----------|--------|
| Drift Warning | PSI > 0.10 for any feature | Warning | Slack notification |
| Drift Critical | PSI > 0.25 or aggregate drift > threshold | Critical | PagerDuty + auto-retrain |
| Retrain Failed | Retraining flow error after 3 retries | Critical | PagerDuty + escalate |
| Canary Degraded | Canary model exceeds error threshold | Critical | Auto-rollback + alert |
| Schema Breach | Input schema violates data contract | Critical | Block predictions + alert |
| Performance Drop | Proxy AUC drops > 5% week-over-week | Warning | Slack + drift review |

---

## 6. End-to-End Workflow

```
                          ┌─────────────────────────────┐
                          │     MODEL TRAINING (T=0)     │
                          │  · Train on historical data  │
                          │  · Log baseline stats        │
                          │  · Register in MLflow        │
                          │  · Deploy to Production      │
                          └─────────────┬───────────────┘
                                        │
              ┌─────────────────────────▼─────────────────────────┐
              │             PRODUCTION SERVING (T > 0)             │
              │  · Receive inference requests                      │
              │  · Log features + predictions → Kafka → S3        │
              └─────────────────────────┬─────────────────────────┘
                                        │ (every 6 hours)
              ┌─────────────────────────▼─────────────────────────┐
              │         METAFLOW: DRIFT MONITORING FLOW            │
              │  · fetch_active_models()                           │
              │  · run_ray_drift_checks() [parallel]               │
              │  · evaluate_thresholds()                           │
              └────────────┬──────────────────────────┬───────────┘
                           │                          │
              ┌────────────▼──────────┐   ┌───────────▼────────────┐
              │   NO ACTION           │   │   RETRAIN TRIGGERED     │
              │   · Log results       │   │   · Cooldown check      │
              │   · Update dashboard  │   │   · Queue model         │
              └───────────────────────┘   └───────────┬────────────┘
                                                      │
              ┌───────────────────────────────────────▼────────────┐
              │         METAFLOW: AUTO-RETRAINING FLOW              │
              │  · validate_data_contract()                         │
              │  · data_pull() [retry=3]                            │
              │  · feature_engineering()                            │
              │  · ray_distributed_training() [parallel HPO]       │
              │  · evaluation() [metrics + fairness + calibration]  │
              │  · mlflow_log_and_register()                        │
              └────────────────────────┬────────────────────────────┘
                                       │
              ┌────────────────────────▼────────────────────────────┐
              │         PROMOTION DECISION ENGINE                    │
              │  if new_auc > prod_auc                               │
              │     AND fairness_score >= threshold                  │
              │     AND drift_score < prod_drift                     │
              │     AND no_schema_regression                         │
              │  → PROMOTE else → ARCHIVE CANDIDATE                 │
              └────────────────────────┬────────────────────────────┘
                                       │
              ┌────────────────────────▼────────────────────────────┐
              │         METAFLOW: CANARY DEPLOYMENT FLOW             │
              │  · deploy_to_10pct_traffic()                         │
              │  · monitor_canary_window(hours=2)                    │
              │  · [healthy] → promote_to_100pct()                  │
              │  · [degraded] → rollback() + alert()                │
              └─────────────────────────────────────────────────────┘
                                       │
                          (Loop back to PRODUCTION SERVING)
```

---

## 7. Drift Detection Design

### 7.1 Drift Type Classification

Rather than simply detecting "drift exists", the system classifies the **type** of drift:

| Drift Type | Definition | Detection Signal | Recommended Response |
|------------|-----------|-----------------|---------------------|
| **Covariate Shift** | P(X) changes; P(Y\|X) stable | Feature distribution drift (PSI, KS) | Retrain with fresh data |
| **Label Shift** | P(Y) changes; P(X\|Y) stable | Prediction distribution drift | Recalibrate + retrain |
| **Concept Drift** | P(Y\|X) changes | Model performance proxy drops | Full retrain + feature review |
| **Data Quality Drift** | Schema violations, nulls, outliers | Contract checks, null rate change | Upstream pipeline fix |

A **drift classifier** is trained on labeled historical drift episodes:

```python
# Drift classification model (meta-model)
# Input features: [psi_aggregate, ks_max, prediction_dist_shift, null_rate_delta, ...]
# Output: drift_type label (covariate / label / concept / quality)

drift_classifier = XGBClassifier(...)
drift_classifier.fit(drift_feature_matrix, drift_type_labels)
```

### 7.2 Feature Importance for Drift

SHAP values identify **which features** are driving drift, enabling targeted debugging:

```python
explainer = shap.TreeExplainer(drift_classifier)
shap_values = explainer.shap_values(current_drift_features)
# Top drifted features identified for engineering team review
```

### 7.3 Windowing Strategy

| Window Type | Use Case | Size |
|-------------|----------|------|
| Rolling Fixed | Stable monitoring | Last 7 days |
| Expanding Baseline | Progressive learning | Training date → now |
| Seasonal | Time-series / seasonal models | Same week prior year |
| Adaptive | High-velocity data | Auto-tuned based on data velocity |

---

## 8. Auto-Retraining Decision Logic

### 8.1 Trigger Conditions

```python
def should_retrain(drift_report: DriftReport, config: RetrainConfig) -> bool:
    """
    Returns True if any hard trigger is met.
    Cooldown prevents repeated retraining within config.cooldown_hours.
    """
    if is_in_cooldown(drift_report.model_id, config.cooldown_hours):
        return False

    hard_triggers = [
        drift_report.aggregate_psi > config.psi_critical,
        drift_report.performance_proxy_auc < config.auc_floor,
        drift_report.feature_null_rate_delta > config.null_rate_threshold,
        drift_report.schema_violation_detected,
    ]

    soft_triggers = [
        drift_report.aggregate_psi > config.psi_warn,
        drift_report.prediction_drift_score > config.pred_drift_warn,
    ]

    # Hard trigger: retrain immediately
    if any(hard_triggers):
        return True

    # Soft trigger: retrain only if multiple soft signals align
    if sum(soft_triggers) >= config.soft_trigger_threshold:
        return True

    return False
```

### 8.2 Cooldown & Rate Limiting

- Minimum cooldown between retrains: configurable per model (default 24h)
- Maximum retrains per week: configurable (default 3)
- Emergency override: manual trigger via API bypasses cooldown

### 8.3 Scheduled vs. Triggered Retraining

| Mode | Trigger | Frequency |
|------|---------|-----------|
| Scheduled | Calendar cron | Weekly / Monthly (low-risk models) |
| Threshold-Triggered | Drift exceeds threshold | On-demand |
| Emergency | Manual override | On-demand |
| Shadow-Triggered | Shadow model outperforms production | On-demand |

---

## 9. Model Promotion & Governance

### 9.1 Promotion Criteria

```
Promotion Gate: ALL conditions must pass

✅ Performance Gate:    new_auc >= prod_auc * 1.01          (1% improvement floor)
✅ Fairness Gate:       fairness_score >= config.threshold   (no fairness regression)
✅ Stability Gate:      residual_drift < prod_residual_drift (reduced drift)
✅ Calibration Gate:    brier_score <= prod_brier_score      (no calibration regression)
✅ Schema Gate:         new_feature_schema == prod_schema    (no breaking changes)
✅ Canary Gate:         canary_error_rate <= prod * 1.05     (within 5% of production)
```

### 9.2 Rollback Triggers

Automatic rollback is initiated if, at any point after deployment:

- Error rate exceeds 2x the baseline
- Latency p99 exceeds SLA threshold
- Canary performance drops below gate
- On-call engineer triggers manual rollback

### 9.3 Audit Trail

Every promotion, demotion, and rollback event is logged with:
- Timestamp
- Triggered by (automated / human + name)
- From version → To version
- Metrics at decision time
- Promotion gate outcome (pass/fail per gate)

---

## 10. Advanced Capabilities

### 10.1 Drift Type Classifier

Train a meta-classifier to output structured drift diagnosis:

```
Input: [psi_per_feature_vector, ks_scores, prediction_shift, null_rates, ...]
Output: {
  "drift_type": "covariate",
  "confidence": 0.89,
  "top_drifted_features": ["transaction_amount", "merchant_category"],
  "recommended_action": "retrain_with_recency_weighted_data"
}
```

### 10.2 Performance Proxy Meta-Model

For models without real-time ground truth labels:

- Train a secondary model that maps (drift signals) → (performance estimate)
- Validated on historical windows where labels eventually arrived
- Produces confidence intervals, not just point estimates
- Logged as `perf_proxy_v{n}` in MLflow

### 10.3 Canary Retraining

1. Trigger full retraining pipeline
2. Deploy new model to 10% of production traffic
3. Ray monitoring actors observe canary model in parallel with production
4. Automatically promote or rollback based on live comparison metrics
5. No human intervention required for standard promotions

### 10.4 Embedding-Based Monitoring (NLP / Vision)

For deep learning models that output embeddings:

- At training time, compute centroid and covariance of embedding space
- In production, compute cosine distance of incoming embeddings from centroid
- Flag requests with high embedding distance as potential distribution shift
- Useful for detecting novel entity types, unknown languages, OOD images

### 10.5 Fairness-Aware Monitoring

Beyond statistical drift, monitor model fairness continuously:

```python
fairness_metrics = {
    "demographic_parity_delta": abs(P(Y=1|A=0) - P(Y=1|A=1)),
    "equalized_odds_delta": abs(TPR_A0 - TPR_A1),
    "calibration_gap": abs(ECE_A0 - ECE_A1)
}
```

Fairness drift triggers the same alert/retrain pipeline as statistical drift.

---

## 11. Data Contracts & Schemas

### 11.1 Model Contract Definition

Each model registers a contract at onboarding time:

```yaml
# contracts/fraud_model_v2.yaml

model_id: fraud_model
version: v2
owner: data-science-team@company.com
sla_latency_ms: 50
sla_availability: 0.9999

input_schema:
  - name: transaction_amount   dtype: float    required: true   range: [0, 1000000]
  - name: merchant_category    dtype: string   required: true   allowed_values: [...]
  - name: user_age_bucket      dtype: int      required: false  range: [0, 10]

output_schema:
  - name: fraud_probability    dtype: float    range: [0.0, 1.0]
  - name: decision             dtype: string   allowed_values: [APPROVE, REVIEW, DECLINE]

drift_thresholds:
  psi_warn: 0.10
  psi_critical: 0.25
  performance_proxy_floor_auc: 0.82

retraining_policy:
  mode: threshold_triggered
  cooldown_hours: 24
  max_retrains_per_week: 3
  data_lookback_days: 90
```

### 11.2 Contract Validation

Every incoming prediction batch is validated against the registered contract using Great Expectations:

```python
ge_context.run_checkpoint(
    checkpoint_name=f"{model_id}_input_validation",
    batch_request=batch_request
)
```

Contract violations are:
- Logged to MLflow as a `schema_violation` event
- Surfaced in Grafana dashboard
- Escalated if violation rate exceeds threshold

---

## 12. Project Directory Structure

```
automl-ops/
├── README.md
├── pyproject.toml
├── docker-compose.yml
├── k8s/
│   ├── ray-cluster.yaml
│   ├── mlflow-deployment.yaml
│   └── kafka-statefulset.yaml
│
├── contracts/                      # Model data contracts (YAML)
│   ├── fraud_model_v2.yaml
│   └── churn_model_v1.yaml
│
├── monitoring/                     # Ray-based monitoring engine
│   ├── actors/
│   │   ├── model_monitor_actor.py
│   │   └── monitoring_coordinator.py
│   ├── metrics/
│   │   ├── drift_metrics.py        # PSI, KS, KL, JS, Wasserstein
│   │   └── performance_proxy.py
│   └── drift_classifier/
│       ├── train_meta_model.py
│       └── classify_drift.py
│
├── flows/                          # Metaflow pipeline definitions
│   ├── drift_monitoring_flow.py
│   ├── retraining_flow.py
│   ├── canary_deployment_flow.py
│   └── rollback_flow.py
│
├── training/                       # Model training adapters
│   ├── adapters/
│   │   ├── base_adapter.py
│   │   ├── xgboost_adapter.py
│   │   ├── pytorch_adapter.py
│   │   └── huggingface_adapter.py
│   └── ray_tune_config.py
│
├── serving/                        # Model serving layer
│   ├── ray_serve_deployment.py
│   ├── prediction_logger.py        # Kafka prediction logging
│   └── traffic_router.py           # Canary / A/B routing
│
├── registry/                       # MLflow registry helpers
│   ├── baseline_logger.py
│   ├── drift_logger.py
│   ├── promotion_manager.py
│   └── rollback_manager.py
│
├── ingestion/                      # Data pipeline
│   ├── kafka_consumer.py
│   ├── feature_store_client.py
│   └── data_validator.py           # Great Expectations
│
├── governance/                     # Fairness, audit, reporting
│   ├── fairness_metrics.py
│   ├── audit_logger.py
│   └── promotion_gate.py
│
├── observability/                  # Dashboards & alerting
│   ├── grafana/
│   │   ├── fleet_overview.json
│   │   └── model_deep_dive.json
│   └── alerts/
│       ├── drift_alerts.yaml
│       └── infra_alerts.yaml
│
└── tests/
    ├── unit/
    ├── integration/
    └── e2e/
```

---

## 13. Implementation Roadmap

### Phase 1 — Foundation (Weeks 1–4)

- [ ] Set up Ray cluster (local or cloud)
- [ ] Deploy MLflow tracking server with PostgreSQL backend
- [ ] Implement `ModelMonitorActor` with PSI + KS metrics
- [ ] Build baseline logging pipeline at training time
- [ ] Implement `DriftMonitoringFlow` in Metaflow (single model)
- [ ] Integrate Kafka prediction logging

### Phase 2 — Multi-Model Scale (Weeks 5–8)

- [ ] Extend monitoring to fleet of models (fan-out architecture)
- [ ] Implement all drift metrics (KL, JS, Wasserstein, Chi-squared)
- [ ] Build drift signal time-series in MLflow
- [ ] Implement data contract validation with Great Expectations
- [ ] Build Grafana Fleet Overview Dashboard

### Phase 3 — Retraining Automation (Weeks 9–12)

- [ ] Implement `RetrainingFlow` in Metaflow
- [ ] Integrate Ray Tune for distributed hyperparameter search
- [ ] Build model evaluation pipeline (metrics + fairness + calibration)
- [ ] Implement auto-promotion logic with all governance gates
- [ ] Test full end-to-end loop on one model type

### Phase 4 — Advanced Capabilities (Weeks 13–16)

- [ ] Implement canary deployment flow
- [ ] Build performance proxy meta-model
- [ ] Build drift type classifier
- [ ] Add embedding-based monitoring for NLP model
- [ ] Add fairness monitoring layer
- [ ] Implement rollback flow with automated triggering

### Phase 5 — Production Hardening (Weeks 17–20)

- [ ] Kubernetes deployment with autoscaling
- [ ] PagerDuty / Slack alerting integration
- [ ] Full audit trail system
- [ ] Load testing (simulate 50+ models)
- [ ] Runbook documentation
- [ ] On-call playbook for drift incidents

---

## 14. Non-Functional Requirements

| Requirement | Target |
|-------------|--------|
| Monitoring Latency | < 5 minutes per model per cycle |
| Fleet Scale | 50+ models simultaneously |
| Retraining Throughput | ≥ 5 concurrent retraining jobs |
| System Availability | 99.9% uptime for monitoring |
| Prediction Logging Latency | < 5ms added to serving latency |
| Audit Log Retention | 2 years |
| Model Registry History | All versions retained indefinitely |
| Drift Check Frequency | Configurable: 1 min → 24 hours |
| Rollback Time | < 2 minutes for canary rollback |

---

## 15. Key Design Decisions & Tradeoffs

| Decision | Choice Made | Alternative | Rationale |
|----------|-------------|-------------|-----------|
| Monitoring compute | Ray actors | Celery / Airflow tasks | Ray enables in-memory shared state and sub-second task dispatch; better for stateful monitoring |
| Orchestration | Metaflow | Airflow / Prefect | Metaflow's built-in versioning and `@step` reproducibility reduces audit burden |
| Experiment tracking | MLflow | Weights & Biases | MLflow's model registry is tightly integrated; W&B has superior UI but weaker governance |
| Drift baseline | Training distribution | Recent production window | Training distribution is the ground truth reference; avoids reference drift |
| Performance estimation | Proxy meta-model | Wait for labels | Many production use cases have days-to-weeks label delay; proxy enables proactive action |
| Model registry stages | None/Staging/Production | Custom stages | Standard MLflow stages reduce custom logic; well-understood by practitioners |

---

## 16. Glossary

| Term | Definition |
|------|-----------|
| **PSI** | Population Stability Index — measures distribution shift between two datasets; values > 0.25 indicate major shift |
| **KS Statistic** | Kolmogorov-Smirnov — non-parametric test for distribution equality |
| **Covariate Shift** | Change in input feature distribution P(X) while P(Y\|X) remains stable |
| **Concept Drift** | Change in the relationship P(Y\|X) — the model's learned mapping becomes invalid |
| **Canary Deployment** | Routing a small percentage of traffic to a new model version before full promotion |
| **Shadow Mode** | Running a new model in parallel with production without serving its predictions |
| **Data Contract** | A formal specification of expected input schema, ranges, and drift thresholds for a model |
| **Promotion Gate** | A set of conditions that must all pass before a new model version is promoted to production |
| **Performance Proxy** | An estimate of model performance in the absence of ground truth labels |
| **Control Plane** | The management layer sitting above deployed models, orchestrating their health and lifecycle |
| **Ray Actor** | A stateful, long-running distributed worker managed by the Ray framework |
| **MLflow Run** | A single execution of an ML experiment with associated parameters, metrics, and artifacts |
| **Metaflow Flow** | A versioned workflow graph of steps with retry, branching, and scheduling capabilities |

---

*Blueprint Version: 1.0 | Last Updated: 2026 | Status: Implementation-Ready*