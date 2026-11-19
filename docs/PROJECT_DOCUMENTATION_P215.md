# Project Documentation: Project P_215
## Industrial Machine Remaining Useful Life (RUL) Prediction
### Embedded IoT Telemetry, TimescaleDB Persistence, Bidirectional LSTM Prognostics & Streamlit Dashboard

---

## Project Overview

**Project P_215** is an industrial-grade predictive maintenance platform designed for high-bypass turbofan engines. The system streams simulated multi-sensor degradation telemetry from the **NASA C-MAPSS dataset** over an **MQTT message broker**, persists time-series observations into a **TimescaleDB hypertable**, performs real-time Remaining Useful Life (RUL) estimation using a **Bidirectional LSTM neural network**, and delivers **multilevel early maintenance warnings** through an interactive **Streamlit** dashboard.

| Area | Current Implementation Details |
|---|---|
| **Project Code / ID** | `P_215` |
| **System Category** | Embedded IoT / Predictive Maintenance / Industry 4.0 |
| **Core Essential Stack** | **MQTT + Python + LSTM + Streamlit** |
| **Message Broker** | HiveMQ CE (MQTT v5.0, Port 1883) |
| **Time-Series Database** | TimescaleDB 2.x (PostgreSQL 14, Port 5432) |
| **Machine Learning Model** | Deep Bidirectional LSTM with Piecewise-Linear RUL (Cap: 125 cycles) |
| **Test Set Accuracy** | **RMSE: 13.67 cycles** \| **MAE: 10.02 cycles** \| **$R^2$: 0.8836** |
| **Live Web Application** | **[https://p215-industrial-rul.streamlit.app](https://p215-industrial-rul.streamlit.app)** |
| **GitHub Repository** | **[https://github.com/dhairyaya/Industrial-Iot-predictive-maintenance](https://github.com/dhairyaya/Industrial-Iot-predictive-maintenance)** |
| **Deployment Modes** | Multi-container Docker Compose + Streamlit Community Cloud (Hybrid Fallback) |

---

## How a Telemetry Packet is Handled

```
┌─────────────────┐       ┌─────────────────┐       ┌──────────────────┐       ┌──────────────────┐       ┌─────────────────┐
│   PHYSICAL /    │       │     HIVEMQ      │       │    INGESTION     │       │   TIMESCALEDB    │       │  STREAMLIT UI   │
│ IOT SIMULATION  │ ────▶ │   MQTT BROKER   │ ────▶ │     CONSUMER     │ ────▶ │    HYPERTABLE    │ ────▶ │ + BI-LSTM INFER │
│  [producer.py]  │       │   [Port 1883]   │       │  [consumer.py]   │       │   [Port 5432]    │       │  [dashboard.py] │
└─────────────────┘       └─────────────────┘       └──────────────────┘       └──────────────────┘       └─────────────────┘
  Reads C-MAPSS             Publishes topic:          Validates packet           Chunks on 'time'           Evaluates 30-cyc
  21 sensor readings        factory/engine/           JSON schema;               Index: engine_id           sliding window;
  at configurable           telemetry with            deduplicates via           and time DESC;             outputs RUL and
  speed (0.1s - 0.5s)       QoS 1                     ON CONFLICT                stores raw JSONB           early warnings
```

---

## 1. Architecture and Pipeline Layers

The application follows an asynchronous, decoupled, layered microservice architecture designed for high-throughput streaming and millisecond inference.

| Layer | Implementation Class / File | Primary Technical Role |
|---|---|---|
| **IoT Sensing & Simulation** | `src/producer.py` | Emulates physical sensor arrays; reads C-MAPSS dataset and publishes structured JSON telemetry packets over MQTT. |
| **Message Transport Bus** | HiveMQ CE Container | Enterprise MQTT v5.0 broker decoupling ingestion from persistence. |
| **Data Ingestion Gateway** | `src/consumer.py` | Subscribes to telemetry stream, validates schemas, and executes batch inserts into the database. |
| **Time-Series Storage** | TimescaleDB / `init.sql` | Partitioned hypertable optimized for high-write time-series workloads and windowed lookups. |
| **Deep Prognostics Engine** | `src/train_model.py` / Keras | Bidirectional LSTM network that extracts bidirectional temporal degradation patterns. |
| **Diagnostic Dashboard** | `src/dashboard.py` | Enterprise Streamlit frontend featuring Plotly telemetry charts, polar radar fingerprints, and alarm banners. |

---

## 2. Embedded IoT Simulation & MQTT Protocol

The IoT producer (`src/producer.py`) simulates the avionics sensor package on commercial turbofan aircraft.

### MQTT Specifications:
* **Topic:** `factory/engine/telemetry`
* **Quality of Service (QoS):** `1` (At least once delivery)
* **Sampling Rate:** Configurable from 0.1s (fast replay) to 0.5s (real-time simulation)

### Telemetry Packet Payload:
```json
{
  "time": "2026-11-19T11:45:00.123456+00:00",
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

### CLI Options:
* `python src/producer.py --engine 1 --speed 0.1` — Streams a specific engine to observe run-to-failure degradation.
* `python src/producer.py --loop` — Continuously loops the simulation for exhibition and testing.

---

## 3. Ingestion Gateway & TimescaleDB Persistence

The consumer (`src/consumer.py`) acts as the edge-to-cloud ingestion gateway:
1. Maintains resilient connection retry loops to both HiveMQ and TimescaleDB.
2. Performs JSON payload parsing and data type coercion.
3. Inserts records into the `engine_telemetry` hypertable using parameter substitution:
```sql
INSERT INTO engine_telemetry 
(time, engine_id, cycle, setting_1, setting_2, setting_3, sensor_readings)
VALUES (%s, %s, %s, %s, %s, %s, %s)
ON CONFLICT DO NOTHING;
```
4. Provides continuous terminal logging and periodic throughput summaries.

---

## 4. Bidirectional LSTM Neural Network & Prognostics

### Why Bidirectional LSTM?
Turbofan degradation exhibits both short-term thermodynamic fluctuation and long-term mechanical wear. A Bidirectional LSTM processes the 30-cycle sliding window in both forward and backward temporal directions, capturing subtle early degradation indicators that unidirectional LSTMs miss.

### Model Architecture Topology:
```
Input: (30 cycles, 15 active sensors)
   │
Bidirectional LSTM (64 units) → Output: (30, 128)
   │
Spatial Dropout (0.2)
   │
LSTM (32 units) → Output: (32)
   │
Dropout (0.2)
   │
Dense (32 units, ReLU)
   │
Dense (16 units, ReLU)
   │
Dense (1 unit, Linear) → Predicted Remaining Useful Life (Cycles)
```

### Piecewise-Linear RUL Formulation:
Healthy turbofans during initial operation do not exhibit physical wear. RUL is capped at **125 cycles** per NASA standard practice:
$$\text{RUL}_{\text{target}} = \min(125, \text{Max Cycle} - \text{Current Cycle})$$

### Official Test Set Benchmark (`test_FD001.txt` + `RUL_FD001.txt`):
* **Root Mean Squared Error (RMSE):** `13.67 cycles`
* **Mean Absolute Error (MAE):** `10.02 cycles`
* **Coefficient of Determination ($R^2$):** `0.8836`
* **NASA Asymmetric Score:** `281.06`

---

## 5. Diagnostic Workspaces & Early Maintenance Warnings

The dashboard (`src/dashboard.py`) provides an enterprise dark theme and six dedicated workspaces:

### 🚨 Early Maintenance Warning System
* 🟢 **NOMINAL OPERATION (`RUL > 60` cycles):** Machine in healthy state; standard monitoring.
* 🟡 **EARLY WARNING ADVISORY (`25 < RUL ≤ 60` cycles):** Level 2 Amber Advisory Banner triggers; degradation accelerated; prompts planned inspection and ordering of replacement blades.
* 🔴 **CRITICAL ALARM (`RUL ≤ 25` cycles):** Level 1 Red Emergency Alarm Banner triggers; imminent failure predicted; prompts emergency shutdown and overhaul protocol.

### 🧭 Six Diagnostic Workspaces
1. **📈 Subsystem Telemetry:** 2×2 live sensor grid (Temperatures, Pressures, Rotor Speeds) with 5-cycle moving average smoothing and raw envelope overlays.
2. **🎯 AI Prognostics & Degradation Curve:** Neural RUL gauge, Health Index percentage, and observed vs predicted run-to-failure trajectory curve.
3. **🕸️ Multi-Sensor Fingerprint:** Polar radar chart comparing healthy baseline envelope against current operational wear state across all 15 active channels.
4. **🏭 Fleet-Wide Health Matrix:** Overview of all 100 monitored turbofans with color-coded status badges and cycle counts.
5. **🧪 Model Benchmark & NASA Ground Truth:** Empirical accuracy report showing test RMSE, MAE, $R^2$, and side-by-side actual vs predicted bar chart.
6. **📋 Raw Telemetry Hypertable:** Ingested time-series data table with instant CSV telemetry download.

---

## 6. Running, Testing, and Deployment

### Mode A: Local Quickstart (Zero Docker Required)
The dashboard features an automatic **Hybrid Ingestion Engine**: if Docker is offline, it automatically loads the C-MAPSS dataset and lets you scrub cycles interactively!
```powershell
cd c:\Users\acer\OneDrive\Desktop\project_215_hcl
.\venv\Scripts\streamlit.exe run src/dashboard.py
```
Open **`http://localhost:8501`**.

---

### Mode B: Full Multi-Container Docker Pipeline
```powershell
# 1. Start TimescaleDB and HiveMQ
docker compose up -d timescaledb hivemq

# 2. In Terminal A — Start Consumer Gateway
python src/consumer.py

# 3. In Terminal B — Start IoT Producer
python src/producer.py --engine 1 --speed 0.2

# 4. In Terminal C — Launch Dashboard
streamlit run src/dashboard.py
```

---

### Mode C: 24/7 Live Cloud Deployment (No Docker Needed)
* **Live Website URL:** **[https://p215-industrial-rul.streamlit.app](https://p215-industrial-rul.streamlit.app)**
* **GitHub Repository:** **[https://github.com/dhairyaya/Industrial-Iot-predictive-maintenance](https://github.com/dhairyaya/Industrial-Iot-predictive-maintenance)**
* Hosted on **Streamlit Community Cloud**, running independently 24/7 without requiring Docker or a local machine to be powered on.
