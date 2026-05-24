-- AutoML Ops — PostgreSQL Initialization
-- Creates both the application database and the MLflow database

CREATE DATABASE mlflow;
CREATE USER mlflow WITH ENCRYPTED PASSWORD 'mlflow_password';
GRANT ALL PRIVILEGES ON DATABASE mlflow TO mlflow;

-- Main application schema
\c automl_ops;

CREATE TABLE IF NOT EXISTS prediction_logs (
    id              BIGSERIAL PRIMARY KEY,
    request_id      UUID NOT NULL,
    model_id        VARCHAR(255) NOT NULL,
    model_version   VARCHAR(64) NOT NULL,
    features        JSONB NOT NULL,
    prediction      JSONB NOT NULL,
    probability     FLOAT,
    ground_truth    FLOAT,
    latency_ms      FLOAT,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX idx_prediction_logs_model_id     ON prediction_logs(model_id);
CREATE INDEX idx_prediction_logs_created_at   ON prediction_logs(created_at DESC);
CREATE INDEX idx_prediction_logs_model_window ON prediction_logs(model_id, created_at DESC);

CREATE TABLE IF NOT EXISTS drift_records (
    id                  BIGSERIAL PRIMARY KEY,
    model_id            VARCHAR(255) NOT NULL,
    model_version       VARCHAR(64) NOT NULL,
    window_start        TIMESTAMPTZ NOT NULL,
    window_end          TIMESTAMPTZ NOT NULL,
    aggregate_psi       FLOAT,
    max_ks_stat         FLOAT,
    js_distance         FLOAT,
    wasserstein         FLOAT,
    performance_proxy   FLOAT,
    threshold_breached  BOOLEAN NOT NULL DEFAULT FALSE,
    retrain_triggered   BOOLEAN NOT NULL DEFAULT FALSE,
    drift_type          VARCHAR(64),
    mlflow_run_id       VARCHAR(255),
    created_at          TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX idx_drift_records_model_id    ON drift_records(model_id);
CREATE INDEX idx_drift_records_created_at  ON drift_records(created_at DESC);

CREATE TABLE IF NOT EXISTS retraining_cooldown (
    model_id        VARCHAR(255) PRIMARY KEY,
    last_retrain_at TIMESTAMPTZ NOT NULL,
    retrain_count   INT NOT NULL DEFAULT 0,
    updated_at      TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS audit_log (
    id              BIGSERIAL PRIMARY KEY,
    event_type      VARCHAR(64) NOT NULL,
    model_id        VARCHAR(255),
    from_version    VARCHAR(64),
    to_version      VARCHAR(64),
    triggered_by    VARCHAR(255) NOT NULL,
    gates_passed    JSONB,
    metrics         JSONB,
    notes           TEXT,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX idx_audit_log_model_id   ON audit_log(model_id);
CREATE INDEX idx_audit_log_event_type ON audit_log(event_type);
CREATE INDEX idx_audit_log_created_at ON audit_log(created_at DESC);
