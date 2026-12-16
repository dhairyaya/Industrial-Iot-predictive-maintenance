# 🏭 Project P_215: Industrial Machine Remaining Useful Life (RUL) Prediction

[![Live Website](https://img.shields.io/badge/Live%20Website-Streamlit%20Cloud-brightgreen?style=for-the-badge&logo=streamlit)](https://industrial-iot-rul.streamlit.app)
[![GitHub Repository](https://img.shields.io/badge/GitHub-Repository-blue?style=for-the-badge&logo=github)](https://github.com/dhairyaya/Industrial-Iot-predictive-maintenance)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-blue.svg)](https://www.python.org/)
[![MQTT](https://img.shields.io/badge/Protocol-MQTT%20v5.0-orange.svg)](https://mqtt.org/)
[![LSTM](https://img.shields.io/badge/Model-Bidirectional%20LSTM-brightgreen.svg)](https://keras.io/)
[![Streamlit](https://img.shields.io/badge/UI-Streamlit%201.64-red.svg)](https://streamlit.io/)
[![TimescaleDB](https://img.shields.io/badge/Database-TimescaleDB%202.x-yellow.svg)](https://www.timescale.com/)

> 🌐 **Live Web Application (replay front-end):** **[https://industrial-iot-rul.streamlit.app](https://industrial-iot-rul.streamlit.app)**  
> 📁 **GitHub Repository:** **[https://github.com/dhairyaya/Industrial-Iot-predictive-maintenance](https://github.com/dhairyaya/Industrial-Iot-predictive-maintenance)**

An end-to-end industrial predictive-maintenance project built for **Project P_215**. A simulated sensor publisher reads the **NASA C-MAPSS FD001** run-to-failure dataset and can stream it over **MQTT** into a **TimescaleDB** hypertable. A **Bidirectional LSTM** estimates Remaining Useful Life (RUL), and an interactive **Streamlit** dashboard presents prognostics, early-maintenance warnings, fleet status and held-out NASA test benchmarks.

**Deployment reality:** the public Streamlit app **replays NASA C-MAPSS FD001**; no broker or database is attached there. The MQTT → TimescaleDB pipeline is a separately tested local deployment driven by a simulated publisher — no embedded hardware is involved.

---

## 📚 Project Documentation & Specifications

| Document | File Link | Description |
|---|---|---|
| **Software Requirements Specification (SRS)** | [docs/SRS_P215_Industrial_Machine_RUL.md](docs/SRS_P215_Industrial_Machine_RUL.md) | IEEE 830-style requirements specification. |
| **Comprehensive Technical Documentation** | [docs/PROJECT_DOCUMENTATION_P215.md](docs/PROJECT_DOCUMENTATION_P215.md) | Architecture, telemetry schema and prognostics review. |
| **Entity-Relationship (ER) Architecture** | [docs/ER_DIAGRAM.md](docs/ER_DIAGRAM.md) | TimescaleDB hypertable schema, entities, Mermaid diagram and indexing strategy. |

---

## 📌 Project Specifications (P_215)

| Specification | Detail |
|---|---|
| **Project ID** | `P_215` |
| **Title** | Industrial Machine Remaining Useful Life Prediction |
| **Domain** | Industrial IoT / Predictive Maintenance |
| **Essential Tech Stack** | **MQTT + Python + LSTM + Streamlit** |
| **Objective** | Estimate remaining useful life of industrial machines and trigger early maintenance warnings before functional failure. |
| **Dataset** | NASA C-MAPSS Turbofan Run-to-Failure Simulation (FD001: 100 train + 100 test engines, 20,631 training cycles) |
| **Scope limitation** | FD001 only. FD002/FD004 have six operating conditions and are not supported by the shipped model/scaler. |

---

## 🏗️ System Architecture

```
NASA C-MAPSS FD001
      │
      ▼
┌──────────────┐   MQTT v5 (port 1883)  ┌──────────────┐   SQL INSERT   ┌───────────────────┐
│ producer.py  │ ─────────────────────▶ │ HiveMQ Broker│ ─────────────▶ │ TimescaleDB       │
│ (simulated   │                        │ (Docker)     │                │ hypertable        │
│  publisher)  │                        └──────────────┘                └───────────────────┘
└──────────────┘                               ▲                                  │
                                         consumer.py                            │ psycopg2
                                         (subscriber)                           ▼
                                                                       ┌───────────────────┐
                                                                       │ Streamlit UI      │
                                                                       │ + LSTM inference  │
                                                                       │ + early warnings  │
                                                                       └───────────────────┘
```

The deployed app skips the left half of this diagram and replays the dataset directly.

---

## 🚨 Early Maintenance Warning Classification

Thresholds are defined once in `src/dashboard.py` (`THRESHOLDS`) and drive the banners, gauge, fleet matrix and RUL chart.

| Status | RUL Range | Operational Action | Visual Alert |
|---|---|---|---|
| 🟢 **NOMINAL** | `RUL > 60 cycles` | Normal machine health; routine monitoring | Green badge + text |
| 🟡 **EARLY WARNING** | `25 < RUL ≤ 60 cycles` | Accelerated degradation; schedule inspection and order spares | Level 2 amber advisory |
| 🔴 **CRITICAL ALARM** | `RUL ≤ 25 cycles` | Imminent failure risk; trigger urgent overhaul protocol | Level 1 red alarm |

---

## 🧪 Model Performance on NASA Test Set

The Bidirectional LSTM uses a **Piecewise-Linear RUL formulation (cap = 125 cycles)**, trained on 30-cycle windows. Metrics are reported against **both** the capped training label and the original uncapped labels, because clipping the ground truth changes the numbers. The NASA score uses the **corrected Saxena et al. (2008)** asymmetric formula (`d = predicted − actual`; early `exp(−d/13) − 1`, late `exp(d/10) − 1`).

| Evaluation Metric | Capped truth (RUL ≤ 125) | Uncapped truth |
|---|---|---|
| **RMSE** | **13.06 cycles** | **14.42 cycles** |
| **MAE** | **9.09 cycles** | **10.16 cycles** |
| **R²** | **0.8938** | **0.8796** |
| **NASA asymmetric score** | **269.62** | **304.97** |
| **Early / late predictions (capped)** | 52 early / 48 late | — |

**Reproducibility:** 5 seeds (42–46): RMSE 15.07 ± 2.06 cycles, MAE 10.53 ± 1.32 cycles, R² 0.86 ± 0.04, NASA 488.77 ± 261.42 (capped truth)

Full per-engine predictions for all 100 test engines, the seed spread, training history and baselines/ablations are in `model_metrics.json`, `training_history.json` and `model_analysis.json`, all generated by `src/train_model.py`.

**Baselines & ablations limitation:** the plain-LSTM, 1D-CNN and Random-Forest baselines and the window-length / RUL-cap ablations are **single runs** (seed 0, 40-epoch budget, no all-engine refit), scored on uncapped truth in the dashboard. Their differences are mostly within seed noise: the 5-seed RMSE standard deviation is about ±2 cycles, as large as most of the gaps between arms. The deployed BiLSTM is separate: seed 42, refit on all 100 training engines.

---

## 🧭 Dashboard Workspaces

1. **📈 Subsystem Telemetry** — configurable sensor grid with 5-cycle smoothing and raw envelopes; latest readings vs baseline table.
2. **🎯 AI Prognostics & RUL Trajectory** — RUL gauge, normalised RUL (RUL / 125), and **predicted vs true RUL** for every cycle ≥ 30 (batched model predictions).
3. **🕸️ Multi-Sensor Fingerprint** — sensor drift vs a baseline, normalised by the fixed training-set min–max range.
4. **🏭 Fleet-Wide Health Matrix** — predicted RUL and status for every asset at the scrubbed cycle; uses the same 25/60 thresholds.
5. **🧪 Model Benchmark & NASA Ground Truth** — capped/uncapped metrics, all 100 test engines (predicted-vs-true scatter, residual histogram, early/late counts), training history, baselines and ablations.
6. **📋 Raw Telemetry Hypertable** — table of the latest 100 records with CSV export; timestamps are hidden in replay mode.

Sidebar options let you replay **held-out test engines** (default) or **training engines (in-sample)**.

---

## 📁 Repository Structure

```
project_215_hcl/
├── docs/                            # Formal specifications and technical documentation
│   ├── SRS_P215_Industrial_Machine_RUL.md
│   ├── PROJECT_DOCUMENTATION_P215.md
│   └── ER_DIAGRAM.md
├── .streamlit/
│   └── config.toml                  # Streamlit server & custom theme
├── CMaps/                           # NASA C-MAPSS datasets (FD001–FD004)
│   ├── train_FD001.txt
│   ├── test_FD001.txt
│   └── RUL_FD001.txt
├── src/
│   ├── dashboard.py                 # Streamlit predictive-maintenance dashboard
│   ├── producer.py                  # Simulated MQTT degradation publisher
│   ├── consumer.py                  # MQTT subscriber & TimescaleDB gateway
│   └── train_model.py               # LSTM training, evaluation, baselines, ablations
├── tests/
│   └── test_dashboard_smoke.py      # Streamlit AppTest smoke tests
├── docker-compose.yml               # TimescaleDB, HiveMQ, consumer, producer, Streamlit
├── Dockerfile                       # Dashboard container image
├── Dockerfile.worker                # Producer/consumer container image
├── init.sql                         # TimescaleDB hypertable schema & indexes
├── lstm_rul_model.keras             # Trained Bidirectional LSTM
├── scaler.gz                        # Fitted MinMaxScaler
├── model_metrics.json               # Capped + uncapped metrics, per-engine predictions
├── training_history.json            # Loss / val_loss per epoch
├── requirements.txt                 # Exact pinned Python dependencies
├── .env.example                     # Safe template for environment variables
└── README.md
```

---

## 🚀 Quick Start Guide

### Mode 1: Local Development (Instant Demonstration)

```bash
# 1. Create and activate a virtual environment
python -m venv venv
.\venv\Scripts\Activate.ps1       # Windows PowerShell
# source venv/bin/activate        # macOS/Linux

# 2. Install pinned dependencies
pip install -r requirements.txt

# 3. Launch the dashboard
streamlit run src/dashboard.py
```

Open **http://localhost:8501**. If TimescaleDB is not reachable the dashboard replays NASA C-MAPSS FD001 automatically and says so.

### Retraining

```bash
python src/train_model.py              # one seed, writes model + metrics
python src/train_model.py --seeds 5    # mean ± std over 5 seeds
python src/train_model.py --analysis   # also baselines and window/cap ablations
```

Early stopping uses an engine-grouped validation split; the shipped model is then refit on all training engines for the selected epoch count.

### Tests

```bash
pytest tests -q
```

---

### Mode 2: Full IoT MQTT + TimescaleDB Pipeline

```bash
# Terminal 1 — Start TimescaleDB and HiveMQ containers
docker compose up -d timescaledb hivemq

# Terminal 2 — Start the MQTT ingestion consumer
python src/consumer.py

# Terminal 3 — Stream simulated IoT sensor telemetry
python src/producer.py --engine 1 --speed 0.2

# Terminal 4 — Launch the Streamlit dashboard
streamlit run src/dashboard.py
```

Or run the whole stack (consumer, producer and dashboard included) with:

```bash
docker compose up --build
```

### Useful CLI Options for the Producer

```bash
python src/producer.py --engine 1 --speed 0.1    # single turbine run-to-failure
python src/producer.py --engine 1 --speed 0.2 --loop  # continuous demo
```

Only `train_FD001.txt` is accepted by `--dataset`: the model, scaler and sensor list are FD001-specific.

---

## ⚙️ Environment Configuration

Copy `.env.example` to `.env` to customize hostnames and ports:

| Variable | Default (Local) | Docker Service Name | Description |
|---|---|---|---|
| `APP_ENV` | `local` | `demo` (`${APP_ENV:-demo}`) | Outside local/dev/demo, the consumer refuses demo-default credentials |
| `DB_HOST` | `localhost` | `timescaledb` | TimescaleDB host |
| `DB_PORT` | `5432` | `5432` | PostgreSQL port |
| `DB_NAME` | `predictive_maintenance` | `predictive_maintenance` | Database name |
| `DB_USER` | `admin` | `admin` | Database username |
| `DB_PASSWORD` | `adminpassword` | `adminpassword` | Database password (demo default) |
| `MQTT_HOST` | `localhost` | `hivemq` | HiveMQ MQTT broker host |
| `MQTT_PORT` | `1883` | `1883` | MQTT communication port |

---

## ⚠️ Limitations

* **FD001 only.** FD002/FD004 require operating-condition normalisation and are not supported by the shipped artefacts.
* **Replay, not live hardware.** The public app is a simulation front-end; the MQTT/TimescaleDB chain was tested locally with a simulated publisher.
* **Cycle ≠ flight hours.** C-MAPSS has no cycle-to-hour mapping, so the dashboard reports cycles only.
* **Fixed thresholds.** The 25/60-cycle alert boundaries are configurable constants, not maintenance-schedule outputs.
* **Demo credentials.** Default broker/database credentials are unauthenticated and intended for local use only.
* **Retraining variance.** TensorFlow training is seeded, but small run-to-run differences can remain on different hardware.

---

## 🐙 Push to GitHub

```bash
git add .
git commit -m "fix(P_215): apply audit fixes across training, dashboard and pipeline"
git push origin main
```
