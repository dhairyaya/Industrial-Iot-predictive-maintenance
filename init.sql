CREATE EXTENSION IF NOT EXISTS timescaledb;

CREATE TABLE IF NOT EXISTS engine_telemetry (
    time TIMESTAMPTZ NOT NULL,
    run_id TEXT NOT NULL DEFAULT 'default',
    engine_id INTEGER NOT NULL,
    cycle INTEGER NOT NULL,
    setting_1 DOUBLE PRECISION,
    setting_2 DOUBLE PRECISION,
    setting_3 DOUBLE PRECISION,
    sensor_readings JSONB NOT NULL
);

-- The RUL label was never populated; it is computed by the model at inference time.
ALTER TABLE engine_telemetry DROP COLUMN IF EXISTS rul;
ALTER TABLE engine_telemetry ADD COLUMN IF NOT EXISTS run_id TEXT NOT NULL DEFAULT 'default';

SELECT create_hypertable('engine_telemetry', 'time', if_not_exists => TRUE);

-- Hypertables require the partition column in every unique index.
-- (engine_id, cycle, time) lets the consumer dedupe QoS-1 redeliveries:
-- a redelivered payload carries the same time, so the insert conflicts.
CREATE UNIQUE INDEX IF NOT EXISTS uq_engine_cycle_time
    ON engine_telemetry (engine_id, cycle, time);

-- Query index for "latest N cycles for one engine" and fleet rollups.
CREATE INDEX IF NOT EXISTS idx_engine_cycle_time
    ON engine_telemetry (engine_id, cycle DESC, time DESC);
