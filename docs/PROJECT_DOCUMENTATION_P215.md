# Project Documentation: Project P_215
## Industrial Machine Remaining Useful Life (RUL) Prediction
### Simulated IoT Telemetry, TimescaleDB Persistence, Bidirectional LSTM Prognostics & Streamlit Dashboard

---

## Project Overview

**Project P_215** is a predictive-maintenance project for high-bypass turbofan engines. A **simulated sensor publisher** reads the **NASA C-MAPSS FD001** dataset and can stream it over an **MQTT** broker into a **TimescaleDB** hypertable. A **Bidirectional LSTM** estimates Remaining Useful Life (RUL), and an interactive **Streamlit** dashboard presents prognostics, early-maintenance warnings, fleet status and held-out NASA test benchmarks.

The public deployment **replays the NASA C-MAPSS FD001 dataset**. It does not attach a broker or database. The MQTT → TimescaleDB stack is a separately tested local pipeline. No embedded hardware is involved.

| Area | Current Implementation Details |
|---|---|
| **Project Code / ID** | `P_215` |
| **System Category** | Industrial IoT / Predictive Maintenance / Industry 4.0 |
| **Core Essential Stack** | **MQTT + Python + LSTM + Streamlit** |
| **Message Broker** | HiveMQ CE (MQTT v5.0, Port 1883) |
| **Time-Series Database** | TimescaleDB 2.x (PostgreSQL 14, Port 5432) |
| **Machine Learning Model** | Bidirectional LSTM with Piecewise-Linear RUL (Cap: 125 cycles) |
| **Test Set Accuracy — capped truth** | **RMSE: 13.06 cycles** \| **MAE: 9.09 cycles** \| **$R^2$: 0.8938** \| **NASA: 269.62** |
| **Test Set Accuracy — uncapped truth** | RMSE: 14.42 cycles \| MAE: 10.16 cycles \| $R^2$: 0.8796 \| NASA: 304.97 |
| **Live Web Application** | **[https://industrial-iot-rul.streamlit.app](https://industrial-iot-rul.streamlit.app)** |
| **GitHub Repository** | **[https://github.com/dhairyaya/Industrial-Iot-predictive-maintenance](https://github.com/dhairyaya/Industrial-Iot-predictive-maintenance)** |
| **Deployment Modes** | Streamlit Community Cloud (replay front-end) + local Docker Compose pipeline |

---

## How a Telemetry Packet is Handled

```
┌─────────────────┐       ┌─────────────────┐       ┌──────────────────┐       ┌──────────────────┐       ┌─────────────────┐
│   SIMULATED     │       │     HIVEMQ      │       │    INGESTION     │       │   TIMESCALEDB    │       │  STREAMLIT UI   │
│     SENSOR      │ ────▶ │   MQTT BROKER   │ ────▶ │     CONSUMER     │ ────▶ │    HYPERTABLE    │ ────▶ │ + BI-LSTM INFER │
│  [producer.py]  │       │   [Port 1883]   │       │  [consumer.py]   │       │   [Port 5432]    │       │  [dashboard.py] │
└─────────────────┘       └─────────────────┘       └──────────────────┘       └──────────────────┘       └─────────────────┘
  Reads C-MAPSS             Publishes topic:          Validates packet           Chunks on 'time'           Evaluates 30-cyc
  21 sensor readings        factory/engine/           JSON schema;               Unique index on            sliding window;
  at configurable           telemetry with            deduplicates on            (engine_id, cycle,         outputs RUL and
  speed (0.1s - 0.5s)       QoS 1 + MQTTv5            (engine_id,cycle,time)     time); raw JSONB           early warnings
```

---

## 1. Architecture and Pipeline Layers

| Layer | Implementation Class / File | Primary Technical Role |
|---|---|---|
| **IoT Sensing & Simulation** | `src/producer.py` | Simulates a 21-channel sensor array; reads C-MAPSS and publishes JSON telemetry over MQTT v5. |
| **Message Transport Bus** | HiveMQ CE container | MQTT broker decoupling ingestion from persistence. |
| **Data Ingestion Gateway** | `src/consumer.py` | Subscribes with QoS 1, validates payloads, deduplicates and inserts into the database. |
| **Time-Series Storage** | TimescaleDB / `init.sql` | Partitioned hypertable with a unique `(engine_id, cycle, time)` index. |
| **Deep Prognostics Engine** | `src/train_model.py` / Keras | Bidirectional LSTM over 30-cycle windows; seed-controlled, engine-grouped validation. |
| **Diagnostic Dashboard** | `src/dashboard.py` | Streamlit frontend with Plotly telemetry charts, radar drift view, alarm banners and benchmark views. |

---

## 2. Simulated IoT Publisher & MQTT Protocol

`src/producer.py` simulates the sensor package; it does not talk to real avionics hardware.

### MQTT Specifications
* **Topic:** `factory/engine/telemetry`
* **Protocol:** MQTT v5.0 (`paho-mqtt` Callback API v2)
* **Quality of Service:** `1` (at least once)
* **Sampling Rate:** configurable from 0.1 s (fast replay) to 0.5 s

### Telemetry Packet Payload
```json
{
  "time": "2026-11-19T11:45:00.123456+00:00",
  "run_id": "sim-20261119T114500Z-1a2b3c4d",
  "engine_id": 1,
  "cycle": 142,
  "setting_1": -0.0007,
  "setting_2": 0.0004,
  "setting_3": 100.0,
  "sensor_readings": {
    "s1": 518.67, "s2": 642.88, "s3": 1589.70, "s4": 1406.96,
    "s5": 14.62, "s6": 21.61, "s7": 553.75, "s8": 2388.08,
    "s9": 9054.12, "s10": 1.30, "s11": 47.45, "s12": 521.88,
    "s13": 2388.07, "s14": 8138.46, "s15": 8.4195, "s16": 0.03,
    "s17": 392, "s18": 2388, "s19": 100.0, "s20": 38.88, "s21": 23.37
  }
}
```

### CLI Options
* `python src/producer.py --engine 1 --speed 0.1` — stream one engine's run-to-failure degradation.
* `python src/producer.py --loop` — continuously loop the simulation.

Only FD001 is accepted (`--dataset train_FD001.txt`).

---

## 3. Ingestion Gateway & TimescaleDB Persistence

1. Resilient retry loops to both HiveMQ and TimescaleDB.
2. JSON payload parsing and type coercion.
3. Deduplicating inserts into the `engine_telemetry` hypertable:

```sql
INSERT INTO engine_telemetry
(time, run_id, engine_id, cycle, setting_1, setting_2, setting_3, sensor_readings)
VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
ON CONFLICT (engine_id, cycle, time) DO NOTHING;
```

A QoS-1 redelivery carries the same `time`, so the unique index prevents duplicate `(engine_id, cycle)` rows. The unused `rul` column was removed; the dashboard deduplicates with `DISTINCT ON (cycle)` when reading.

---

## 4. Bidirectional LSTM Neural Network & Prognostics

### Why Bidirectional LSTM?
Turbofan degradation combines short-term thermodynamic fluctuation with long-term mechanical wear. The Bidirectional LSTM processes a 30-cycle window in both temporal directions.

### Model Architecture Topology
```
Input: (30 cycles, 15 active sensors)
   │
Bidirectional LSTM (64 units) → (30, 128)
   │
Dropout (0.2)
   │
LSTM (32 units) → (32)
   │
Dropout (0.2)
   │
Dense (32, ReLU) → Dense (16, ReLU) → Dense (1, Linear)
```

### Training Procedure
* Labels are attached to the **last cycle of each window** (`y[i + 29]`), matching inference.
* RUL target: `min(125, max_cycle - cycle)`.
* Validation is an **explicit engine-grouped split** (`GroupShuffleSplit`, 15 % of engines); validation engine IDs are logged in `model_metrics.json`.
* Seeds are fixed with `tf.keras.utils.set_random_seed` and NumPy; deterministic ops are enabled.
* The final shipped model is refit on all training engines for the best-epoch count chosen on the grouped split.
* Loss/validation loss per epoch is written to `training_history.json`.
* `--seeds N` trains N seeds and reports mean ± std; `--analysis` adds plain-LSTM, 1D-CNN and Random-Forest baselines plus window-length and RUL-cap ablations.

**Baselines & ablations limitation:** the baselines and ablation arms are **single runs** (seed 0, 40-epoch budget, no all-engine refit), not 5-seed repeats. Seed variance is about ±2 RMSE cycles (5-seed std), as large as most gaps between arms; the dashboard therefore shows them on uncapped truth only and flags them as single runs. The deployed model is seed 42, refit on all 100 training engines.

### Official Test Set Benchmark (`test_FD001.txt` + `RUL_FD001.txt`)

| Metric | Capped truth (≤125) | Uncapped truth |
|---|---|---|
| RMSE | 13.06 cycles | 14.42 cycles |
| MAE | 9.09 cycles | 10.16 cycles |
| R² | 0.8938 | 0.8796 |
| NASA asymmetric score (corrected) | 269.62 | 304.97 |
| Early / late predictions | 52 early / 48 late | — |

The NASA score uses `d = predicted − actual`, with early predictions (`d < 0`) penalised by `exp(−d/13) − 1` and late predictions (`d > 0`) by `exp(d/10) − 1`.

Reproducibility: 5 seeds (42–46): RMSE 15.07 ± 2.06 cycles, MAE 10.53 ± 1.32 cycles, R² 0.86 ± 0.04, NASA 488.77 ± 261.42 (capped truth)

---

## 5. Diagnostic Workspaces & Early Maintenance Warnings

### Early Maintenance Warning System
* 🟢 **NOMINAL (`RUL > 60`):** routine monitoring.
* 🟡 **EARLY WARNING (`25 < RUL ≤ 60`):** Level 2 amber advisory; schedule inspection and spares.
* 🔴 **CRITICAL ALARM (`RUL ≤ 25`):** Level 1 red alarm; emergency overhaul.

### Six Diagnostic Workspaces
1. **📈 Subsystem Telemetry** — configurable sensor grid with 5-cycle smoothing and raw envelopes; latest readings vs baseline.
2. **🎯 AI Prognostics & RUL Trajectory** — gauge, normalised RUL (RUL / 125) and predicted vs true RUL at every cycle ≥ 30.
3. **🕸️ Multi-Sensor Fingerprint** — drift vs baseline as a percentage of the fixed training-set range.
4. **🏭 Fleet-Wide Health Matrix** — predicted RUL and status for every asset at the scrubbed cycle.
5. **🧪 Model Benchmark & NASA Ground Truth** — capped/uncapped metrics, all 100 test engines, residuals, early/late counts, training history, baselines and ablations.
6. **📋 Raw Telemetry Hypertable** — latest 100 records with CSV export.

---

## 6. Running, Testing, and Deployment

### Mode A: Local Quickstart (no Docker required)
```powershell
cd C:\Users\acer\OneDrive\Desktop\project_215_hcl
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
.\venv\Scripts\streamlit.exe run src/dashboard.py
```
Open `http://localhost:8501`.

### Mode B: Full Multi-Container Docker Pipeline
```powershell
docker compose up -d timescaledb hivemq
python src/consumer.py
python src/producer.py --engine 1 --speed 0.2
streamlit run src/dashboard.py
```
`docker compose up --build` starts TimescaleDB, HiveMQ, the consumer, the simulated producer and the dashboard together.

### Mode C: Streamlit Community Cloud (replay front-end)
* **Live Website:** **[https://industrial-iot-rul.streamlit.app](https://industrial-iot-rul.streamlit.app)**
* **GitHub Repository:** **[https://github.com/dhairyaya/Industrial-Iot-predictive-maintenance](https://github.com/dhairyaya/Industrial-Iot-predictive-maintenance)**
* The cloud app replays FD001; it does not connect to a broker or database.

### Testing
```powershell
pytest tests -q
```
`tests/test_dashboard_smoke.py` uses `streamlit.testing.v1.AppTest` to render every view, the no-trace checkbox combination, and the minimum-cycle / last-engine scrub.

---

## 7. Limitations

* FD001 only; FD002/FD004 need operating-condition normalisation.
* No cycle-to-hour mapping exists in C-MAPSS, so no hours are reported.
* The public site is a simulation front-end, not a live IoT deployment.
* Alert thresholds are fixed constants, not derived from a maintenance schedule.
* Demo credentials are unauthenticated and intended for local use only.
