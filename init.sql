CREATE EXTENSION IF NOT EXISTS timescaledb;

CREATE TABLE IF NOT EXISTS engine_telemetry (
    time TIMESTAMPTZ NOT NULL,
    engine_id INTEGER NOT NULL,
    cycle INTEGER NOT NULL,
    setting_1 DOUBLE PRECISION,
    setting_2 DOUBLE PRECISION,
    setting_3 DOUBLE PRECISION,
    sensor_readings JSONB,
    rul INTEGER
);

SELECT create_hypertable('engine_telemetry', 'time', if_not_exists => TRUE);

-- Create composite index for time-series queries filtered by engine
CREATE INDEX IF NOT EXISTS idx_engine_time ON engine_telemetry (engine_id, time DESC);