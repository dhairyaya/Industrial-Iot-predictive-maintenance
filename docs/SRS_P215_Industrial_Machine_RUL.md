# SOFTWARE REQUIREMENTS SPECIFICATION
## Project P_215: Industrial Machine Remaining Useful Life (RUL) Prediction
### Simulated IoT Telemetry Streaming, TimescaleDB Persistence, Bidirectional LSTM Prognostics & Streamlit Dashboard

| Document Item | Details |
|---|---|
| **Document Type** | Software Requirements Specification (SRS) |
| **Project Code / ID** | `P_215` |
| **System Name** | Industrial Machine Remaining Useful Life Prediction & Early Warning System |
| **Domain** | Industrial IoT / Predictive Maintenance / Industry 4.0 |
| **Core Technology Stack** | **MQTT + Python + LSTM + Streamlit** |
| **Database & Broker** | TimescaleDB (PostgreSQL 14) + HiveMQ CE (MQTT v5.0) |
| **Machine Learning** | TensorFlow / Keras 3 (Deep Bidirectional LSTM Network) |
| **Live Dashboard URL** | [https://industrial-iot-rul.streamlit.app](https://industrial-iot-rul.streamlit.app) |
| **GitHub Repository** | [https://github.com/dhairyaya/Industrial-Iot-predictive-maintenance](https://github.com/dhairyaya/Industrial-Iot-predictive-maintenance) |
| **Project Version** | `1.1.0-AUDITED` |
| **Document Status** | Verified baseline for academic submission |

---

## Table of Contents
1. [Introduction](#1-introduction)
   - 1.1 Purpose
   - 1.2 Scope
   - 1.3 Intended Audience
   - 1.4 Definitions, Acronyms, and Abbreviations
2. [Overall Description](#2-overall-description)
   - 2.1 Product Perspective
   - 2.2 Major Architectural Components
   - 2.3 User & Operator Classes
   - 2.4 Operating Environment
   - 2.5 Core Product Functions
3. [System Architecture & Dataflow](#3-system-architecture--dataflow)
   - 3.1 End-to-End Pipeline
   - 3.2 Layered System Decomposition
   - 3.3 Telemetry Ingestion Sequence Flow
4. [Functional Requirements](#4-functional-requirements)
   - 4.1 IoT Telemetry Streaming (MQTT)
   - 4.2 Data Ingestion & Time-Series Storage
   - 4.3 LSTM Prognostics & RUL Inference
   - 4.4 Early Maintenance Warning System
   - 4.5 Diagnostic Dashboard Workspaces
5. [Interface Requirements](#5-interface-requirements)
   - 5.1 MQTT Broker Protocol & Topic Schema
   - 5.2 Database Interface & Queries
   - 5.3 Web Graphical User Interface (Streamlit)
6. [Data Requirements & Schema](#6-data-requirements--schema)
   - 6.1 TimescaleDB Hypertable Definition
   - 6.2 Active Thermodynamic Sensor Mapping
   - 6.3 Entity-Relationship (ER) Architecture
7. [Non-Functional Requirements](#7-non-functional-requirements)
   - 7.1 Accuracy & Model Precision
   - 7.2 Latency & Performance
   - 7.3 Reliability & Data-Source Handling
   - 7.4 Maintainability & Modularity
   - 7.5 Security & Secret Isolation
8. [Machine Learning & Prognostics Specifications](#8-machine-learning--prognostics-specifications)
   - 8.1 Dataset Characterization (NASA C-MAPSS)
   - 8.2 Piecewise-Linear RUL Formulation
   - 8.3 Neural Network Topology
   - 8.4 Empirical Benchmark Results on Official Test Set
9. [Error Handling, Validation & Fallback](#9-error-handling-validation--fallback)
10. [Verification & Acceptance Criteria](#10-verification--acceptance-criteria)
11. [Appendices](#11-appendices)
    - Appendix A: Source Code & File Inventory
    - Appendix B: CLI Usage & Deployment Directives

---

## 1. Introduction

### 1.1 Purpose
This Software Requirements Specification (SRS) defines the functional, algorithmic, data-tier, and non-functional requirements for **Project P_215**: *Industrial Machine Remaining Useful Life (RUL) Prediction*. The system monitors high-bypass turbofan engines by ingesting high-frequency degradation telemetry over **MQTT**, persisting time-series sensor observations in **TimescaleDB**, processing 30-cycle temporal sliding windows through a **Bidirectional Long Short-Term Memory (LSTM)** neural network, and serving remaining operating life predictions and **multilevel early maintenance warnings** through an interactive **Streamlit** diagnostic web dashboard. The public deployment replays the NASA C-MAPSS FD001 dataset; the MQTT/TimescaleDB pipeline is a separately tested local deployment.

### 1.2 Scope
The scope of Project P_215 encompasses:
* **Simulated IoT Publisher:** Emulating turbofan sensor arrays streaming multivariate time-series readings over an MQTT message bus. No embedded hardware is involved.
* **Ingestion Gateway:** Consuming streaming telemetry, validating packet schema, and persisting sensor payloads into an indexed hypertable in TimescaleDB.
* **Deep Learning Prognostics Engine:** Applying a trained Bidirectional LSTM neural network on normalized 30-cycle sliding sequences to predict the Remaining Useful Life (cycles) before functional failure.
* **Early Warning Classification:** Categorizing machinery health into **Nominal**, **Level 2 Advisory**, and **Level 1 Critical Emergency Alarm** states based on prognostic thresholds.
* **Interactive Diagnostic Platform:** Providing a web UI with six diagnostic workspaces, cycle scrubbing, polar drift views, sensor smoothing, and model verification against official NASA test ground truth.
* **Data-Source Transparency:** Using TimescaleDB when a live database is reachable and otherwise replaying NASA C-MAPSS FD001 while clearly labelling the active source.

### 1.3 Intended Audience
* **Maintenance & Reliability Engineers:** For operational monitoring and overhaul scheduling.
* **System Reviewers & Academic Evaluators:** For auditing compliance against the P_215 industrial IoT predictive maintenance mandate.
* **Software Developers & ML Practitioners:** For maintenance, hyperparameter tuning, and containerized deployment.

### 1.4 Definitions, Acronyms, and Abbreviations
| Term | Definition |
|---|---|
| **C-MAPSS** | Commercial Modular Aero-Propulsion System Simulation (NASA dataset repository) |
| **RUL** | Remaining Useful Life (operational cycles remaining before threshold failure) |
| **LSTM** | Long Short-Term Memory (recurrent neural network architecture) |
| **BiLSTM** | Bidirectional Long Short-Term Memory |
| **MQTT** | Message Queuing Telemetry Transport (ISO/IEC 20922 lightweight messaging protocol) |
| **QoS** | Quality of Service (MQTT packet delivery guarantee) |
| **TimescaleDB** | PostgreSQL extension optimized for high-throughput time-series hypertable storage |
| **HPC / LPC** | High-Pressure Compressor / Low-Pressure Compressor |
| **HPT / LPT** | High-Pressure Turbine / Low-Pressure Turbine |
| **MAE** | Mean Absolute Error |
| **RMSE** | Root Mean Squared Error |
| **SRS** | Software Requirements Specification |

---

## 2. Overall Description

### 2.1 Product Perspective
Project P_215 functions as an autonomous Industry 4.0 predictive maintenance platform. Unlike reactive maintenance (repairing after failure) or preventative maintenance (rigid time-based servicing), P_215 implements condition-based prognostics: continuous telemetry ingestion feeds a temporal deep learning model to dynamically forecast degradation trajectories, minimizing unplanned downtime and preventing catastrophic in-flight engine failures.

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                       PROJECT P_215 SYSTEM TOPOLOGY                         │
├─────────────────┬─────────────────┬───────────────────┬─────────────────────┤
│ 1. EDGE SENSING │ 2. TRANSPORT    │ 3. PERSISTENCE    │ 4. PROGNOSTICS & UI │
│ C-MAPSS Sensor  │ HiveMQ Broker   │ TimescaleDB       │ Bidirectional LSTM  │
│ Telemetry       │ (MQTT v5.0)     │ Hypertable        │ Streamlit Dashboard │
│ [producer.py]   │ [Port 1883]     │ [consumer.py:5432]│ [dashboard.py:8501] │
└─────────────────┴─────────────────┴───────────────────┴─────────────────────┘
```

### 2.2 Major Architectural Components
| Component | Class / Script | Primary Responsibility |
|---|---|---|
| **IoT Sensor Producer** | `src/producer.py` | Simulates the sensor package; streams 21 sensor channels over MQTT topic `factory/engine/telemetry`. |
| **Message Broker** | HiveMQ CE Container | High-throughput MQTT v5.0 broker providing publish/subscribe decoupling. |
| **Ingestion Consumer** | `src/consumer.py` | Subscribes to telemetry, performs packet validation, and writes records to TimescaleDB. |
| **Database Tier** | TimescaleDB / `init.sql` | PostgreSQL 14 instance with Timescale hypertable partitioned on `time` and a unique `(engine_id, cycle, time)` index. |
| **Prognostics Engine** | `src/train_model.py` | Trains and packages the Bidirectional LSTM model with piecewise RUL cap (125 cycles). |
| **Predictive Dashboard**| `src/dashboard.py` | Streamlit analytical application presenting telemetry grids, radar fingerprints, RUL gauges, and alarms. |

### 2.3 User & Operator Classes
* **Flight Operations / Plant Manager:** Reviews fleet-wide health matrices, high-wear unit counts, and overhaul forecasts.
* **Maintenance Reliability Technician:** Inspects subsystem temperature/pressure drift, polar radar spikes, and individual sensor moving averages.
* **Prognostics Data Scientist:** Audits model accuracy, test RMSE/MAE, NASA scoring functions, and ground truth residual distributions.

### 2.4 Operating Environment
* **Language & Runtime:** Python 3.11+ / 3.13 on Linux (Ubuntu 22.04 LTS / Debian Slim) and Windows 11.
* **Container Environment:** Docker Engine 24+ & Docker Compose v2.
* **Cloud Platform:** Streamlit Community Cloud (Public Web URL).

---

## 3. System Architecture & Dataflow

### 3.1 End-to-End Pipeline Flow
```
┌──────────────────────────────────────────────────────────────┐
│                  NASA C-MAPSS FD001 SENSORS                  │
│       (100 Turbofan Engines, 20,631 Operational Cycles)      │
└──────────────────────────────┬───────────────────────────────┘
                               │
                               ▼
┌──────────────────────────────────────────────────────────────┐
│                    SIMULATED IOT PUBLISHER                   │
│   Converts sensor readings to JSON payloads with ISO stamps  │
│   Topic: "factory/engine/telemetry" | QoS: 1                 │
└──────────────────────────────┬───────────────────────────────┘
                               │ MQTT Publish (TCP 1883)
                               ▼
┌──────────────────────────────────────────────────────────────┐
│                 HIVEMQ CE MQTT MESSAGE BROKER                │
│    Decoupled publish/subscribe bus with client session mgmt  │
└──────────────────────────────┬───────────────────────────────┘
                               │ MQTT Delivery
                               ▼
┌──────────────────────────────────────────────────────────────┐
│                 INGESTION CONSUMER GATEWAY                   │
│  Schema validation, payload parsing, connection pool retries │
└──────────────────────────────┬───────────────────────────────┘
                               │ SQL Batch Insert
                               ▼
┌──────────────────────────────────────────────────────────────┐
│                TIMESCALE DATABASE (POSTGRESQL)               │
│  Hypertable: engine_telemetry | Chunk Interval: 7 days       │
│  Indexes: uq_engine_cycle_time (engine_id, cycle, time)      │
└──────────────────────────────┬───────────────────────────────┘
                               │ SQL SELECT (tail 30 cycles)
                               ▼
┌──────────────────────────────────────────────────────────────┐
│                BIDIRECTIONAL LSTM PROGNOSTICS                │
│  MinMaxScaler (15 active channels) -> Input (30, 15)         │
│  Forward/Backward Temporal Extraction -> Dense RUL Output    │
└──────────────────────────────┬───────────────────────────────┘
                               │ RUL + Normalised RUL + Alert State
                               ▼
┌──────────────────────────────────────────────────────────────┐
│                 STREAMLIT ENTERPRISE DASHBOARD               │
│  Subsystem Charts | Polar Radar | Early Warnings | Export    │
└──────────────────────────────────────────────────────────────┘
```

---

## 4. Functional Requirements

| ID | Requirement Description | Implementation Reference | Status |
|---|---|---|---|
| **FR-01** | The system shall simulate degradation telemetry from NASA C-MAPSS and stream JSON payloads via MQTT. | `src/producer.py` | **Implemented** |
| **FR-02** | The IoT producer shall support CLI selection of individual machine assets (`--engine`), streaming frequencies (`--speed`), and continuous loop execution (`--loop`). | `src/producer.py` | **Implemented** |
| **FR-03** | The ingestion consumer shall subscribe to `factory/engine/telemetry` with QoS 1 and persist records into TimescaleDB with deduplication (`ON CONFLICT (engine_id, cycle, time) DO NOTHING`). | `src/consumer.py` | **Implemented** |
| **FR-04** | The database tier shall store sensor readings in a JSONB document within a partitioned time-series hypertable. | `init.sql` | **Implemented** |
| **FR-05** | The machine learning pipeline shall train a Bidirectional LSTM network with a piecewise-linear RUL cap fixed at 125 cycles. | `src/train_model.py` | **Implemented** |
| **FR-06** | The prognostics engine shall evaluate a 30-cycle historical sliding window and output an integer RUL prediction and normalised RUL (RUL / 125). | `src/dashboard.py` | **Implemented** |
| **FR-07** | The system shall classify early maintenance status into **Nominal** (RUL > 60), **Level 2 Advisory** (25 < RUL ≤ 60), and **Level 1 Critical Alarm** (RUL ≤ 25). | `src/dashboard.py` | **Implemented** |
| **FR-08** | The dashboard shall query TimescaleDB when a live database is reachable and otherwise replay the NASA C-MAPSS FD001 dataset, stating the active source. | `src/dashboard.py` | **Implemented** |
| **FR-09** | The dashboard shall render 6 specialized workspaces: Subsystem Telemetry (configurable sensor grid), AI Prognostics, Radar Fingerprint, Fleet Health Matrix, NASA Ground Truth Benchmark, and Raw Hypertable. | `src/dashboard.py` | **Implemented** |
| **FR-10** | The system shall provide one-click CSV export of raw and engineered sensor records for auditing and downstream analytics. | `src/dashboard.py` | **Implemented** |

---

## 5. Interface Requirements

### 5.1 MQTT Ingestion Interface
* **Topic:** `factory/engine/telemetry`
* **Protocol:** MQTT v5.0 over TCP (paho-mqtt Callback API v2)
* **Port:** 1883 (Standard MQTT), 8883 (MQTTS in TLS cloud environments)
* **Sample Telemetry Packet:**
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

### 5.2 Database Interface
* **RDBMS Engine:** TimescaleDB 2.x (PostgreSQL 14)
* **Driver:** `psycopg2-binary` (Python DB-API 2.0)
* **Key Queries:**
  * Fleet Aggregation: `SELECT engine_id, MAX(cycle) as latest_cycle, COUNT(DISTINCT cycle) as data_points FROM engine_telemetry GROUP BY engine_id;`
  * Asset Window Query: `SELECT DISTINCT ON (cycle) time, cycle, setting_1, setting_2, setting_3, sensor_readings FROM engine_telemetry WHERE engine_id = %s ORDER BY cycle ASC, time DESC;`

---

## 6. Data Requirements & Schema

### 6.1 TimescaleDB Hypertable
```sql
CREATE EXTENSION IF NOT EXISTS timescaledb CASCADE;

CREATE TABLE engine_telemetry (
    time TIMESTAMPTZ NOT NULL,
    run_id TEXT NOT NULL DEFAULT 'default',
    engine_id INTEGER NOT NULL,
    cycle INTEGER NOT NULL,
    setting_1 DOUBLE PRECISION,
    setting_2 DOUBLE PRECISION,
    setting_3 DOUBLE PRECISION,
    sensor_readings JSONB NOT NULL
);

SELECT create_hypertable('engine_telemetry', 'time', if_not_exists => TRUE);
CREATE UNIQUE INDEX uq_engine_cycle_time ON engine_telemetry (engine_id, cycle, time);
CREATE INDEX idx_engine_cycle_time ON engine_telemetry (engine_id, cycle DESC, time DESC);
```

### 6.2 Active Thermodynamic Sensors (15 Selected Channels)
Flatline invariant sensors (`s1, s5, s10, s16, s18, s19`) exhibit zero variance across operating regimes and are pruned to prevent covariance matrix singularity and reduce neural input noise.

| Sensor ID | Thermodynamic Parameter Name | Units | Physical Interpretation |
|---|---|---|---|
| `s2` | Total Temperature at LPC Outlet | °R | Low-pressure compressor thermal load |
| `s3` | Total Temperature at HPC Outlet | °R | Core engine combustor inlet heat |
| `s4` | Total Temperature at LPT Outlet | °R | Low-pressure turbine exhaust heat |
| `s6` | Total Pressure in Bypass Duct | psia | Fan bypass channel aerodynamic efficiency |
| `s7` | Total Pressure at HPC Outlet | psia | High-pressure compression stage ratio |
| `s8` | Physical Fan Speed | rpm | Turbofan spool rotational speed |
| `s9` | Physical Core Speed | rpm | High-pressure compressor spool speed |
| `s11` | Static Pressure at HPC Outlet | psia | Thermodynamic pressure rise across stages |
| `s12` | Ratio of Fuel Flow to Static Pressure | pps/psi | Combustor fuel scheduling ratio |
| `s13` | Corrected Fan Speed | rpm | Temperature-corrected LP shaft speed |
| `s14` | Corrected Core Speed | rpm | Temperature-corrected HP shaft speed |
| `s15` | Bypass Ratio | — | Ratio of bypass airflow to core airflow |
| `s17` | Bleed Enthalpy | — | Parasitic bleed air thermodynamic enthalpy |
| `s20` | High-Pressure Turbine Coolant Bleed | lbm/s | HPT thermal barrier protection mass flow |
| `s21` | Low-Pressure Turbine Coolant Bleed | lbm/s | LPT cooling circuit mass flow rate |

---

## 7. Non-Functional Requirements

### 7.1 Accuracy & Model Precision
* **Test RMSE:** Must not exceed **15.0 cycles** on the official NASA C-MAPSS test set (`test_FD001.txt`). *Actual achieved (capped truth): 13.06 cycles; uncapped: 14.42 cycles.*
* **Coefficient of Determination ($R^2$):** Must exceed **0.85**. *Actual achieved: 0.8938 (capped truth).*

### 7.2 Latency & Performance
* **Inference Latency:** LSTM inference for a 30-cycle sequence must execute within **< 50 milliseconds** on commodity CPU.
* **UI Refresh Latency:** Streamlit dashboard reactive re-renders must complete in **< 500 milliseconds**.
* **Ingestion Throughput:** MQTT subscriber must comfortably ingest **> 200 telemetry points/second**.

### 7.3 Reliability & Data Source Handling
* If TimescaleDB is unavailable (the default on Streamlit Community Cloud), the dashboard replays NASA C-MAPSS FD001 and labels the active source. Model-load failures are surfaced with `st.error` rather than silently hidden; an unavailable model disables prediction views without crashing the app.

### 7.4 Security & Secret Isolation
* Database passwords and broker tokens must be managed exclusively through `.env` and `.streamlit/secrets.toml`.
* No sensitive credentials or virtual environment artifacts shall be committed to Git (strictly enforced via `.gitignore`).

---

## 8. Machine Learning & Prognostics Specifications

### 8.1 Piecewise-Linear RUL Formulation
In run-to-failure engines, healthy units during initial operational cycles show no observable physical degradation. Modeling RUL linearly from cycle 1 creates severe noise:
$$\text{RUL}_{\text{target}}(t) = \min\left(125, \text{Cycle}_{\max} - t\right)$$
Clipping at 125 cycles stabilizes gradient propagation during backpropagation and concentrates model capacity exclusively on the active wear curve.

### 8.2 Model Topology
```
Input Layer: Shape (30 cycles, 15 active sensors)
   │
   ▼
Bidirectional LSTM Layer: 64 hidden units (Output shape: 30 x 128)
   │
   ▼
Spatial Dropout Layer: Rate = 0.2
   │
   ▼
Standard LSTM Layer: 32 hidden units (return_sequences = False)
   │
   ▼
Dropout Layer: Rate = 0.2
   │
   ▼
Dense Feedforward Layer: 32 units, ReLU activation
   │
   ▼
Dense Layer: 16 units, ReLU activation
   │
   ▼
Output Prognostics Layer: 1 unit, Linear activation (Predicted RUL)
```

**Training procedure:** labels belong to the last row of each 30-cycle window; the validation set is an explicit engine-grouped 15 % split (`GroupShuffleSplit`); NumPy and TensorFlow seeds are fixed and deterministic ops enabled; loss/val_loss per epoch is saved to `training_history.json`; the final shipped model is refit on all training engines for the best-epoch count selected on that split; `--seeds N` reports mean ± std and `--analysis` adds baseline models and ablations. RUL is reported in cycles only: C-MAPSS defines no cycle-to-hour conversion.

### 8.3 Official NASA Test Set Verification
Evaluated against 100 blind test turbofan engines in `test_FD001.txt` against `RUL_FD001.txt`:
* **Test Root Mean Squared Error (RMSE):** `13.06 cycles` capped / `14.42 cycles` uncapped
* **Test Mean Absolute Error (MAE):** `9.09 cycles` capped / `10.16 cycles` uncapped
* **Coefficient of Determination ($R^2$):** `0.8938` capped / `0.8796` uncapped
* **NASA Asymmetric Penalty Score (corrected):** `269.62` capped / `304.97` uncapped
* **Early / late predictions (capped truth):** `52` early / `48` late

The reported score uses `d = predicted − actual`, with early predictions (`d < 0`) penalised by `exp(−d/13) − 1` and late predictions (`d > 0`) by `exp(d/10) − 1`. Reproducibility: 5 seeds (42–46): RMSE 15.07 ± 2.06 cycles, MAE 10.53 ± 1.32 cycles, R² 0.86 ± 0.04, NASA 488.77 ± 261.42 (capped truth)

The plain-LSTM, 1D-CNN and Random-Forest baselines and the window-length / RUL-cap ablations are single runs (seed 0, 40-epoch budget, no all-engine refit). Seed variance (~2.1 RMSE cycles standard deviation) is as large as most of the gaps between arms, so those comparisons are indicative, not statistically separated. The dashboard reports ablation results on uncapped truth only.

---

## 9. Error Handling, Validation & Fallback

| Failure Scenario | System Reaction | User / Operational Indicator |
|---|---|---|
| TimescaleDB Container Unreachable | Cached connection probe fails and returns `None`. | Sidebar badge displays the active replay source; app functions with full interactive capabilities. |
| Model File Missing / Corrupt | Loader exception is caught and shown with `st.error`. | Hero badge reads `MODEL: UNAVAILABLE`; prediction views show guidance to retrain. |
| HiveMQ Broker Not Ready | Producer attempts 10 exponential backoff retries with 3-second delays. | Terminal log prints connection attempts; clean error exit on persistent failure. |
| Malformed Telemetry JSON | Consumer catches `json.JSONDecodeError`, discards payload, increments error counter. | Error count tracked; DB transaction rolled back without dropping connection. |
| Insufficient Data Buffer (< 30 cycles) | Inference engine sets `rul_val = None`. | Metric card displays `BUFFERING`; badge informs `INSUFFICIENT BUFFER (< 30 CYCLES)`. |

---

## 10. Verification & Acceptance Criteria

| ID | Acceptance Criterion | Verification Method | Status |
|---|---|---|---|
| **AC-01** | System must stream degradation telemetry over MQTT without dropped sockets. | Execute `producer.py` and verify packet reception in `consumer.py`. | **VERIFIED** |
| **AC-02** | Time-series observations must persist into TimescaleDB with hypertable partitioning. | Inspect `SELECT count(*) FROM engine_telemetry;` in PostgreSQL. | **VERIFIED** |
| **AC-03** | Bidirectional LSTM must evaluate 30-cycle sequences and output RUL within 15 cycles RMSE. | Evaluated against `RUL_FD001.txt`: **13.06 cycles RMSE (capped truth)**. | **VERIFIED** |
| **AC-04** | Streamlit UI must trigger Level 2 Advisory and Level 1 Critical Alarm banners when RUL crosses thresholds. | Verified across turbine cycles in UI with cycle scrubber. | **VERIFIED** |
| **AC-05** | Repository must be cleanly deployable to Streamlit Community Cloud without Docker requirements. | Deployed (replay front-end) and operational at `https://industrial-iot-rul.streamlit.app`. | **VERIFIED** |

---

## 11. Appendices

### Appendix A: Source Inventory
```
project_215_hcl/
├── .streamlit/config.toml          # Streamlit enterprise dark styling & server configuration
├── CMaps/                         # NASA C-MAPSS FD001-FD004 datasets & ground truth
├── src/dashboard.py               # Streamlit predictive maintenance dashboard
├── src/producer.py                # Simulated MQTT degradation telemetry publisher
├── src/consumer.py                # Resilient MQTT -> TimescaleDB ingestion gateway
├── src/train_model.py             # LSTM training, evaluation, baselines & ablations
├── tests/test_dashboard_smoke.py  # Streamlit AppTest acceptance tests
├── docker-compose.yml             # Container orchestrator (TimescaleDB, HiveMQ, workers, Streamlit)
├── Dockerfile                     # Production container image for dashboard service
├── Dockerfile.worker              # Producer/consumer container image
├── init.sql                       # Database hypertable schema & index definitions
├── lstm_rul_model.keras           # Trained Bidirectional LSTM neural network weights
├── scaler.gz                      # Fitted MinMaxScaler for inference
├── model_metrics.json             # Capped + uncapped metrics & 100 per-engine predictions
├── training_history.json          # Loss / validation loss per epoch
├── model_analysis.json            # Baselines and ablations (when --analysis is run)
├── requirements.txt               # Exact pinned Python dependencies
├── .env.example                   # Committed environment variable template
├── .gitignore                     # Strict exclusion of virtual environments and secrets
└── README.md                      # User documentation & live URLs
```

### Appendix B: Execution Directives
* **Local Simulation:** `pip install -r requirements.txt` then `streamlit run src/dashboard.py`
* **Full Live IoT Pipeline:**
  1. `docker compose up -d timescaledb hivemq`
  2. `python src/consumer.py`
  3. `python src/producer.py --engine 1 --speed 0.2`
  4. `streamlit run src/dashboard.py`
* **Live Cloud Deployment:** Open [https://industrial-iot-rul.streamlit.app](https://industrial-iot-rul.streamlit.app)
