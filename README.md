# 🏭 Project P_215: Industrial Machine Remaining Useful Life (RUL) Prediction

[![Live Website](https://img.shields.io/badge/Live%20Website-Streamlit%20Cloud-brightgreen?style=for-the-badge&logo=streamlit)](https://p215-industrial-rul.streamlit.app)
[![GitHub Repository](https://img.shields.io/badge/GitHub-Repository-blue?style=for-the-badge&logo=github)](https://github.com/dhairyaya/Industrial-Iot-predictive-maintenance)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-blue.svg)](https://www.python.org/)
[![MQTT](https://img.shields.io/badge/Protocol-MQTT%20v5.0-orange.svg)](https://hivemq.com/)
[![LSTM](https://img.shields.io/badge/Model-Bidirectional%20LSTM-brightgreen.svg)](https://keras.io/)
[![Streamlit](https://img.shields.io/badge/UI-Streamlit%201.64-red.svg)](https://streamlit.io/)
[![TimescaleDB](https://img.shields.io/badge/Database-TimescaleDB%202.x-yellow.svg)](https://www.timescale.com/)

> 🌐 **Live Web Application:** **[https://p215-industrial-rul.streamlit.app](https://p215-industrial-rul.streamlit.app)**  
> 📁 **GitHub Repository:** **[https://github.com/dhairyaya/Industrial-Iot-predictive-maintenance](https://github.com/dhairyaya/Industrial-Iot-predictive-maintenance)**

An end-to-end industrial predictive maintenance platform built for **Project P_215**. It streams simulated degradation telemetry from the **NASA C-MAPSS dataset** via **MQTT**, persists time-series readings in **TimescaleDB**, trains a **Bidirectional LSTM** neural network to estimate remaining operating life (RUL), and delivers real-time **early maintenance warnings** through an interactive **Streamlit** dashboard.

---

## 📚 Project Documentation & Specifications

| Document | File Link | Description |
|---|---|---|
| **Software Requirements Specification (SRS)** | [docs/SRS_P215_Industrial_Machine_RUL.md](file:///c:/Users/acer/OneDrive/Desktop/project_215_hcl/docs/SRS_P215_Industrial_Machine_RUL.md) | Complete IEEE 830 compliant requirements specification matching industrial review standards. |
| **Comprehensive Technical Documentation** | [docs/PROJECT_DOCUMENTATION_P215.md](file:///c:/Users/acer/OneDrive/Desktop/project_215_hcl/docs/PROJECT_DOCUMENTATION_P215.md) | 6-page comprehensive architecture, telemetry schemas, and prognostics review. |
| **Entity-Relationship (ER) Architecture** | [docs/ER_DIAGRAM.md](file:///c:/Users/acer/OneDrive/Desktop/project_215_hcl/docs/ER_DIAGRAM.md) | TimescaleDB hypertable schema, relational entities, Mermaid diagram, and indexing strategy. |

---

## 📌 Project Specifications (P_215)

| Specification | Detail |
|---|---|
| **Project ID** | `P_215` |
| **Title** | Industrial Machine Remaining Useful Life Prediction |
| **Domain** | Embedded IoT / Predictive Maintenance |
| **Essential Tech Stack** | **MQTT + Python + LSTM + Streamlit** |
| **Objective** | Estimate remaining useful life of industrial machines and trigger early maintenance warnings before functional failure. |
| **Dataset** | NASA C-MAPSS Turbofan Run-to-Failure Simulation (FD001: 100 engines, 20,631 cycles) |

---

## 🏗️ System Architecture

```
NASA C-MAPSS Dataset
      │
      ▼
┌──────────────┐   MQTT (port 1883)   ┌──────────────┐   SQL INSERT   ┌───────────────────┐
│ producer.py  │ ───────────────────▶ │ HiveMQ Broker│ ─────────────▶ │ TimescaleDB       │
│ (IoT Sensor) │                      │ (Docker)     │                │ Hypertable        │
└──────────────┘                      └──────────────┘                └───────────────────┘
                                             ▲                                  │
                                       consumer.py                              │ psycopg2
                                       (Subscriber)                             ▼
                                                                      ┌───────────────────┐
                                                                      │ Streamlit UI      │
                                                                      │ + LSTM Inference  │
                                                                      │ + Early Warnings  │
                                                                      └───────────────────┘
```

---

## 🚨 Early Maintenance Warning Classification

The system continuously evaluates predicted RUL against maintenance safety boundaries:

| Status | RUL Range | Operational Action | Visual Alert |
|---|---|---|---|
| 🟢 **NOMINAL** | `RUL > 60 cycles` | Normal machine health; routine monitoring | Green Badge |
| 🟡 **EARLY WARNING** | `25 < RUL ≤ 60 cycles` | Accelerated degradation; schedule planned inspection & order spares | Level 2 Amber Advisory Banner |
| 🔴 **CRITICAL ALARM** | `RUL ≤ 25 cycles` | Imminent failure risk; trigger urgent turbine overhaul protocol | Level 1 Red Alarm Banner |

---

## 🧪 Model Performance on NASA Test Set

The LSTM model employs a **Piecewise-Linear RUL formulation (cap = 125 cycles)** per NASA benchmark standards, trained with Early Stopping and evaluated on the official test set (`test_FD001.txt` + `RUL_FD001.txt`):

| Evaluation Metric | Benchmark Value |
|---|---|
| **Test Set Root Mean Squared Error (RMSE)** | **13.67 cycles** |
| **Mean Absolute Error (MAE)** | **10.02 cycles** |
| **Coefficient of Determination ($R^2$)** | **0.8836** |
| **NASA Asymmetric Penalty Score** | **281.06** |
| **Sequence Window** | 30 cycles sliding buffer |
| **Active Degradation Channels** | 15 thermodynamic sensors |

---

## 📁 Repository Structure

```
project_215_hcl/
├── docs/                            # Formal specifications and technical documentation
│   ├── SRS_P215_Industrial_Machine_RUL.md
│   ├── PROJECT_DOCUMENTATION_P215.md
│   └── ER_DIAGRAM.md
├── .streamlit/
│   ├── config.toml                  # Streamlit server & custom theme
│   └── secrets.toml                 # Local secrets (gitignored)
├── CMaps/                           # NASA C-MAPSS FD001–FD004 datasets
│   ├── train_FD001.txt              # 20,631 training cycles
│   ├── test_FD001.txt               # 13,096 verification cycles
│   └── RUL_FD001.txt                # Ground truth RUL for 100 test engines
├── src/
│   ├── dashboard.py                 # Full-featured Streamlit predictive maintenance dashboard
│   ├── producer.py                  # Embedded IoT MQTT degradation streamer
│   ├── consumer.py                  # Resilient MQTT subscriber & TimescaleDB gateway
│   └── train_model.py               # Bidirectional LSTM training & NASA evaluation script
├── docker-compose.yml               # Docker orchestrator for TimescaleDB, HiveMQ & Streamlit
├── Dockerfile                       # Production container image for Streamlit app
├── init.sql                         # TimescaleDB hypertable schema & index definitions
├── lstm_rul_model.keras             # Trained Bidirectional LSTM neural network
├── scaler.gz                        # Fitted MinMaxScaler for real-time inference
├── model_metrics.json               # Quantitative evaluation metrics on test engines
├── requirements.txt                 # Pinned Python package dependencies
├── .env.example                     # Safe template for environment variables
├── .gitignore                       # Strict exclusion of secrets and virtual environments
└── README.md                        # Comprehensive documentation & quickstart
```

---

## 🚀 Quick Start Guide

### Mode 1: Local Development (Instant Demonstration)

The Streamlit dashboard includes a **Hybrid Ingestion Engine**: if Docker containers are not running yet, it seamlessly falls back to local C-MAPSS simulation mode so you can interact with the app immediately!

```bash
# 1. Activate virtual environment
.\venv\Scripts\Activate.ps1       # Windows PowerShell
# source venv/bin/activate        # macOS/Linux

# 2. Launch the dashboard
streamlit run src/dashboard.py
```
Open **http://localhost:8501** in your browser.

---

### Mode 2: Full IoT MQTT + TimescaleDB Pipeline

To run the complete live telemetry pipeline:

```bash
# Terminal 1 — Start TimescaleDB and HiveMQ containers
docker compose up -d timescaledb hivemq

# Terminal 2 — Start the MQTT Ingestion Consumer
python src/consumer.py

# Terminal 3 — Stream simulated IoT sensor telemetry
python src/producer.py --engine 1 --speed 0.2

# Terminal 4 — Launch the Streamlit Dashboard
streamlit run src/dashboard.py
```

### Useful CLI Options for the Producer:
```bash
# Stream a specific turbine to observe complete run-to-failure degradation
python src/producer.py --engine 1 --speed 0.1

# Stream with infinite loop for continuous exhibition
python src/producer.py --engine 1 --speed 0.2 --loop
```

---

## 📊 Dashboard Workspaces

1. **📈 Subsystem Telemetry**: 2×2 live sensor grid (Temperatures, Pressures, Rotor Speeds) with 5-cycle moving average smoothing and raw signal envelopes.
2. **🎯 AI Prognostics & Degradation Curve**: Real-time RUL gauge, health index percentage, and projected run-to-failure trajectory curve.
3. **🕸️ Multi-Sensor Fingerprint**: Polar radar chart contrasting healthy baseline envelope against current degradation state.
4. **🏭 Fleet-Wide Health Matrix**: Status, active cycles, and wear level for all 100 monitored turbofans.
5. **🧪 Model Benchmark & NASA Ground Truth**: Live verification showing test RMSE, MAE, $R^2$, and side-by-side comparison of Actual vs Predicted RUL across NASA test engines.
6. **📋 Raw Telemetry Hypertable**: Tabular view with instant CSV telemetry export.

---

## ⚙️ Environment Configuration

Copy `.env.example` to `.env` to customize hostnames and ports:

| Variable | Default (Local) | Docker Service Name | Description |
|---|---|---|---|
| `DB_HOST` | `localhost` | `timescaledb` | TimescaleDB host |
| `DB_PORT` | `5432` | `5432` | PostgreSQL port |
| `DB_NAME` | `predictive_maintenance` | `predictive_maintenance` | Database name |
| `DB_USER` | `admin` | `admin` | Database username |
| `DB_PASSWORD` | `adminpassword` | `adminpassword` | Database password |
| `MQTT_HOST` | `localhost` | `hivemq` | HiveMQ MQTT broker host |
| `MQTT_PORT` | `1883` | `1883` | MQTT communication port |

---

## 🐙 Push to GitHub

```bash
git add .
git commit -m "docs: add comprehensive SRS, Project Documentation and ER diagrams"
git push origin main
```
