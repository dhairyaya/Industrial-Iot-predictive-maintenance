"""Project P_215 — Industrial Machine RUL prediction dashboard.

The public deployment replays NASA C-MAPSS FD001.  A separate MQTT ->
TimescaleDB pipeline can be attached locally; when it is reachable the
dashboard switches to the live hypertable automatically.
"""

import json
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import psycopg2
import streamlit as st
import tensorflow as tf
from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).parent.parent

# ---------------------------------------------------------
# 1. STREAMLIT CONFIGURATION & CUSTOM DARK THEME
# ---------------------------------------------------------
st.set_page_config(
    page_title="Project P_215: Industrial Machine RUL Prediction",
    page_icon="🏭",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom Enterprise CSS Theme
st.markdown(
    """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
        background-color: #0b0f19;
        color: #f8fafc;
    }

    [data-testid="stMainBlockContainer"] {
        padding-top: 1.2rem;
        padding-bottom: 2rem;
        padding-left: 2rem;
        padding-right: 2rem;
        max-width: 100% !important;
    }

    [data-testid="stSidebar"] {
        background-color: #0f172a !important;
        border-right: 1px solid rgba(255, 255, 255, 0.08);
    }

    .hero-banner {
        background: linear-gradient(135deg, rgba(15, 23, 42, 0.95) 0%, rgba(30, 41, 59, 0.85) 100%);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 12px;
        padding: 16px 24px;
        margin-bottom: 16px;
        display: flex;
        flex-wrap: wrap;
        gap: 12px;
        justify-content: space-between;
        align-items: center;
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.35);
    }

    .hero-title {
        font-size: 20px;
        font-weight: 800;
        color: #f8fafc;
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        gap: 12px;
    }

    .hero-subtitle {
        font-size: 12.5px;
        color: #94a3b8;
        margin-top: 4px;
    }

    .badge {
        font-size: 11px;
        font-weight: 700;
        text-transform: uppercase;
        padding: 4px 10px;
        border-radius: 6px;
        letter-spacing: 0.5px;
    }

    .badge-live {
        background: rgba(16, 185, 129, 0.15);
        color: #10b981;
        border: 1px solid rgba(16, 185, 129, 0.3);
    }

    .badge-sim {
        background: rgba(245, 158, 11, 0.15);
        color: #f59e0b;
        border: 1px solid rgba(245, 158, 11, 0.3);
    }

    .badge-ai {
        background: rgba(56, 189, 248, 0.15);
        color: #38bdf8;
        border: 1px solid rgba(56, 189, 248, 0.3);
    }

    .badge-off {
        background: rgba(148, 163, 184, 0.15);
        color: #94a3b8;
        border: 1px solid rgba(148, 163, 184, 0.3);
    }

    .pulse-dot {
        display: inline-block;
        width: 8px;
        height: 8px;
        border-radius: 50%;
        background-color: #10b981;
        margin-right: 6px;
        box-shadow: 0 0 10px #10b981;
    }

    .alert-banner {
        border-radius: 10px;
        padding: 14px 18px;
        margin-bottom: 16px;
        display: flex;
        flex-wrap: wrap;
        gap: 10px;
        justify-content: space-between;
        align-items: center;
        animation: fadeIn 0.4s ease-in-out;
    }

    .alert-critical {
        background: rgba(239, 68, 68, 0.15);
        border: 1px solid #ef4444;
        box-shadow: 0 0 25px rgba(239, 68, 68, 0.2);
    }

    .alert-warning {
        background: rgba(245, 158, 11, 0.15);
        border: 1px solid #f59e0b;
        box-shadow: 0 0 20px rgba(245, 158, 11, 0.15);
    }

    .alert-nominal {
        background: rgba(16, 185, 129, 0.12);
        border: 1px solid #10b981;
    }

    .kpi-grid {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(185px, 1fr));
        gap: 12px;
        margin-bottom: 12px;
    }

    .metric-card {
        background: rgba(15, 23, 42, 0.85);
        border: 1px solid rgba(255, 255, 255, 0.06);
        border-radius: 10px;
        padding: 14px 18px;
        position: relative;
        overflow: hidden;
        border-top: 3px solid var(--card-accent, #38bdf8);
        box-shadow: 0 4px 14px rgba(0, 0, 0, 0.25);
    }

    .metric-title {
        font-size: 12px;
        font-weight: 700;
        text-transform: uppercase;
        color: #94a3b8;
        letter-spacing: 0.5px;
    }

    .metric-value {
        font-family: 'JetBrains Mono', monospace;
        font-size: 26px;
        font-weight: 800;
        color: #f8fafc;
        margin: 4px 0;
    }

    .metric-sub {
        font-size: 12px;
        color: #94a3b8;
        display: flex;
        flex-wrap: wrap;
        gap: 6px;
        justify-content: space-between;
    }

    .chart-card-header {
        display: flex;
        flex-wrap: wrap;
        gap: 8px;
        justify-content: space-between;
        align-items: center;
        margin-bottom: 6px;
    }

    .chart-card-title {
        font-size: 14px;
        font-weight: 700;
        color: #f8fafc;
    }

    .chart-card-pill {
        font-family: 'JetBrains Mono', monospace;
        font-size: 12px;
        font-weight: 700;
        padding: 3px 8px;
        border-radius: 5px;
        border: 1px solid rgba(255, 255, 255, 0.12);
        background: rgba(255, 255, 255, 0.05);
    }

    [data-testid="stVerticalBlockBorderWrapper"] {
        background: rgba(15, 23, 42, 0.55);
        border-radius: 10px;
    }
</style>
""",
    unsafe_allow_html=True,
)

# ---------------------------------------------------------
# 2. CONSTANTS
# ---------------------------------------------------------
RUL_CAP = 125
SEQUENCE_LENGTH = 30
BASELINE_CYCLES = 15
THRESHOLDS = {"critical": 25, "warning": 60}

ACTIVE_SENSORS = ["s2", "s3", "s4", "s6", "s7", "s8", "s9", "s11", "s12", "s13", "s14", "s15", "s17", "s20", "s21"]

SENSOR_MAPPING = {
    "s2": "LPC Outlet Temp (°R)",
    "s3": "HPC Outlet Temp (°R)",
    "s4": "LPT Outlet Temp (°R)",
    "s6": "Bypass-Duct Pressure (psia)",
    "s7": "HPC Outlet Pressure (psia)",
    "s8": "Physical Fan Speed (rpm)",
    "s9": "Physical Core Speed (rpm)",
    "s11": "HPC Static Pressure (psia)",
    "s12": "Fuel Flow Ratio",
    "s13": "Corrected Fan Speed (rpm)",
    "s14": "Corrected Core Speed (rpm)",
    "s15": "Bypass Ratio",
    "s17": "Bleed Enthalpy",
    "s20": "HPT Coolant Bleed (lbm/s)",
    "s21": "LPT Coolant Bleed (lbm/s)",
}

# ---------------------------------------------------------
# 3. LOAD MACHINE LEARNING ASSETS
# ---------------------------------------------------------
@st.cache_resource(show_spinner=False)
def load_ml_assets():
    model = tf.keras.models.load_model(BASE_DIR / "lstm_rul_model.keras")
    scaler = joblib.load(BASE_DIR / "scaler.gz")
    return model, scaler


try:
    with st.spinner("Loading prognostics model — first load imports TensorFlow and can take a minute..."):
        model, scaler = load_ml_assets()
    ml_error = None
except Exception as exc:  # surface instead of silently degrading (P2-6)
    model, scaler = None, None
    ml_error = f"{type(exc).__name__}: {exc}"

if ml_error:
    st.error(
        "The RUL model could not be loaded. Predictions and model-driven views are disabled.\n\n"
        f"`{ml_error}`\n\nRun `python src/train_model.py` to regenerate the model."
    )


def scale_features(values):
    """Scale with a DataFrame so sklearn sees the fitted feature names (P2-4)."""
    if len(values) == 0:
        return values
    frame = pd.DataFrame(values, columns=ACTIVE_SENSORS)
    return scaler.transform(frame).astype(np.float32)


# ---------------------------------------------------------
# 4. DATASET LOADERS (REPLAY) + TIMESCALEDB (LIVE)
# ---------------------------------------------------------
@st.cache_data(show_spinner=False)
def load_training_dataset():
    csv_path = BASE_DIR / "CMaps" / "train_FD001.txt"
    cols = ["engine_id", "cycle", "setting_1", "setting_2", "setting_3"] + [f"s{i}" for i in range(1, 22)]
    df = pd.read_csv(csv_path, sep=r"\s+", header=None, names=cols)
    max_cycles = df.groupby("engine_id")["cycle"].max()
    df["max_cycle"] = df["engine_id"].map(max_cycles)
    df["true_rul"] = df["max_cycle"] - df["cycle"]
    return df.drop(columns=["max_cycle"])


@st.cache_data(show_spinner=False)
def load_test_dataset():
    cols = ["engine_id", "cycle", "setting_1", "setting_2", "setting_3"] + [f"s{i}" for i in range(1, 22)]
    df = pd.read_csv(BASE_DIR / "CMaps" / "test_FD001.txt", sep=r"\s+", header=None, names=cols)
    rul = pd.read_csv(BASE_DIR / "CMaps" / "RUL_FD001.txt", header=None, names=["true_rul"])["true_rul"].values
    max_cycles = df.groupby("engine_id")["cycle"].max()
    df["max_cycle"] = df["engine_id"].map(max_cycles)
    df["true_rul"] = df.apply(lambda r: int(rul[int(r["engine_id"]) - 1]) + (r["max_cycle"] - r["cycle"]), axis=1)
    return df.drop(columns=["max_cycle"])


def dataset_for(replay_set):
    return load_test_dataset() if replay_set == "test" else load_training_dataset()


def replay_fleet(replay_set):
    df = dataset_for(replay_set)
    return (
        df.groupby("engine_id")
        .agg(latest_cycle=("cycle", "max"), data_points=("cycle", "count"))
        .reset_index()
    )


@st.cache_resource(show_spinner=False)
def _cached_db_connection(_cache_buster=0):
    try:
        conn = psycopg2.connect(
            host=os.getenv("DB_HOST", "localhost"),
            database=os.getenv("DB_NAME", "predictive_maintenance"),
            user=os.getenv("DB_USER", "admin"),
            password=os.getenv("DB_PASSWORD", "adminpassword"),
            port=os.getenv("DB_PORT", "5432"),
            connect_timeout=2,
        )
        conn.autocommit = True
        return conn
    except Exception:
        return None


def get_db_connection():
    """Cached connection with a validity probe (P2-1)."""
    conn = _cached_db_connection()
    if conn is None:
        return None
    try:
        if conn.closed:
            raise psycopg2.InterfaceError("connection closed")
        with conn.cursor() as cur:
            cur.execute("SELECT 1")
        return conn
    except Exception:
        try:
            _cached_db_connection.clear()
        except Exception:
            pass
        return None


def query_frame(conn, sql, params=None):
    """Run SQL and build a DataFrame without pandas' raw-connection warning (P2-2)."""
    with conn.cursor() as cur:
        cur.execute(sql, params)
        columns = [d[0] for d in cur.description]
        rows = cur.fetchall()
    return pd.DataFrame(rows, columns=columns)


@st.cache_data(show_spinner=False, ttl=10)
def get_live_fleet(_data_epoch):
    conn = get_db_connection()
    if conn is None:
        return pd.DataFrame()
    try:
        df = query_frame(
            conn,
            """
            SELECT engine_id, MAX(cycle) AS latest_cycle, COUNT(DISTINCT cycle) AS data_points
            FROM engine_telemetry
            GROUP BY engine_id
            ORDER BY engine_id ASC;
            """,
        )
        return df
    except Exception:
        return pd.DataFrame()


@st.cache_data(show_spinner=False, ttl=5)
def get_live_engine_frame(engine_id, _data_epoch):
    conn = get_db_connection()
    if conn is None:
        return pd.DataFrame()
    try:
        df = query_frame(
            conn,
            """
            SELECT DISTINCT ON (cycle)
                time, cycle, setting_1, setting_2, setting_3, sensor_readings
            FROM engine_telemetry
            WHERE engine_id = %s
            ORDER BY cycle ASC, time DESC;
            """,
            (int(engine_id),),
        )
        if df.empty:
            return df
        sensors = pd.json_normalize(
            df["sensor_readings"].apply(lambda x: x if isinstance(x, dict) else json.loads(x))
        ).astype(float)
        return pd.concat([df[["time", "cycle", "setting_1", "setting_2", "setting_3"]], sensors], axis=1)
    except Exception:
        return pd.DataFrame()


def get_engine_frame(replay_set, engine_id, data_epoch=0):
    if replay_set == "live":
        return get_live_engine_frame(engine_id, data_epoch)
    df = dataset_for(replay_set)
    return df[df["engine_id"] == int(engine_id)].reset_index(drop=True)


# ---------------------------------------------------------
# 5. PREDICTION ENGINE (BATCHED + CACHED)
# ---------------------------------------------------------
def _predict_series(df):
    """Batch-predict RUL for every valid window in one engine's history."""
    if model is None or scaler is None or len(df) < SEQUENCE_LENGTH:
        return np.array([]), np.array([])
    values = df[ACTIVE_SENSORS].astype(float).values
    windows = np.stack([values[i - SEQUENCE_LENGTH : i] for i in range(SEQUENCE_LENGTH, len(values) + 1)])
    flat = scale_features(windows.reshape(-1, len(ACTIVE_SENSORS)))
    preds = model.predict(flat.reshape(windows.shape), batch_size=512, verbose=0).ravel()
    cycles = df["cycle"].values[SEQUENCE_LENGTH - 1 :]
    return cycles, np.clip(preds, 0, None)


@st.cache_data(show_spinner=False)
def predict_series(replay_set, engine_id, _data_epoch=0):
    df = get_engine_frame(replay_set, engine_id, _data_epoch)
    return _predict_series(df)


def rul_at_cycle(replay_set, engine_id, at_cycle=None, data_epoch=0):
    cycles, preds = predict_series(replay_set, engine_id, data_epoch)
    if len(cycles) == 0:
        return None
    if at_cycle is None:
        return float(preds[-1])
    idx = np.searchsorted(cycles, int(at_cycle), side="right") - 1
    if idx < 0:
        return None
    return float(preds[idx])


def classify(rul):
    """Single source of truth for the 25/60-cycle thresholds (P3-11)."""
    if rul is None:
        return "GATHERING", "#38bdf8", "⏳", "Insufficient 30-cycle buffer"
    if rul <= THRESHOLDS["critical"]:
        return "CRITICAL", "#ef4444", "🔴", "Critical alarm — imminent overhaul"
    if rul <= THRESHOLDS["warning"]:
        return "WARNING", "#f59e0b", "🟡", "Early warning — schedule inspection"
    return "NOMINAL", "#10b981", "🟢", "Nominal — no service required"


# ---------------------------------------------------------
# 6. SIDEBAR
# ---------------------------------------------------------
try:
    from streamlit_autorefresh import st_autorefresh

    has_autorefresh = True
except ImportError:
    has_autorefresh = False

if "data_epoch" not in st.session_state:
    st.session_state.data_epoch = 0

db_conn = get_db_connection()
live_fleet = get_live_fleet(st.session_state.data_epoch) if db_conn is not None else pd.DataFrame()
is_live_db = not live_fleet.empty

with st.sidebar:
    st.markdown(
        """
    <div style="display: flex; align-items: center; gap: 10px; margin-bottom: 12px; padding-top: 5px;">
        <div style="width: 38px; height: 38px; background: linear-gradient(135deg, #0284c7, #6366f1); border-radius: 8px; display: flex; align-items: center; justify-content: center; font-size: 20px; box-shadow: 0 4px 12px rgba(99, 102, 241, 0.4);">
            🏭
        </div>
        <div>
            <div style="font-weight: 800; font-size: 13.5px; color: #f8fafc; letter-spacing: 0.2px; line-height: 1.2;">PROJECT P_215</div>
            <div style="font-size: 11px; color: #38bdf8; text-transform: uppercase; font-weight: 600;">IoT Predictive Maintenance</div>
        </div>
    </div>
    """,
        unsafe_allow_html=True,
    )
    st.markdown("---")

    st.markdown("##### 🧭 Diagnostic Workspace")
    nav_view = st.radio(
        "Select Diagnostic View",
        options=[
            "📈 Subsystem Telemetry",
            "🎯 AI Prognostics & RUL Trajectory",
            "🕸️ Multi-Sensor Fingerprint",
            "🏭 Fleet-Wide Health Matrix",
            "🧪 Model Benchmark & NASA Ground Truth",
            "📋 Raw Telemetry Hypertable",
        ],
        key="nav_view_selector",
        label_visibility="collapsed",
    )
    st.markdown("---")

    st.markdown("##### ⚙️ Data Source")
    if is_live_db:
        replay_set = "live"
        st.caption("TimescaleDB live hypertable is reachable.")
    else:
        replay_label = st.radio(
            "Replay set",
            options=["Test engines (held out)", "Training engines (in-sample)"],
            index=0,
            key="replay_set_selector",
            help="Default is the official held-out NASA test set. Training engines were seen during fitting.",
        )
        replay_set = "test" if replay_label.startswith("Test") else "train"

    if is_live_db:
        fleet_df = live_fleet
        data_source_label = "TimescaleDB (Live Hypertable)"
    else:
        fleet_df = replay_fleet(replay_set)
        data_source_label = (
            "NASA C-MAPSS FD001 — held-out test engines"
            if replay_set == "test"
            else "NASA C-MAPSS FD001 — training engines (in-sample)"
        )

    if fleet_df.empty:
        st.error("⚠️ Neither TimescaleDB nor the C-MAPSS dataset was found. Check your CMaps directory.")
        st.stop()

    engine_list = sorted(int(e) for e in fleet_df["engine_id"].tolist())
    if "selected_engine_id" not in st.session_state or st.session_state.selected_engine_id not in engine_list:
        st.session_state.selected_engine_id = engine_list[0]

    st.markdown("##### ⚙️ Monitored Machinery Asset")

    def on_engine_selection_change():
        st.session_state.selected_engine_id = st.session_state.machinery_selector_widget

    current_idx = engine_list.index(st.session_state.selected_engine_id)
    st.selectbox(
        "Select Machinery Asset",
        options=engine_list,
        index=current_idx,
        format_func=lambda x: f"Turbine Unit #{x:02d}",
        key="machinery_selector_widget",
        on_change=on_engine_selection_change,
        label_visibility="collapsed",
    )
    selected_engine = st.session_state.selected_engine_id

    # Scrubber only makes sense for replay
    simulated_max_cycle = None
    engine_row = fleet_df[fleet_df["engine_id"] == selected_engine]
    engine_max_c = int(engine_row["latest_cycle"].iloc[0]) if not engine_row.empty else 150
    if not is_live_db:
        st.markdown("##### 🕹️ Simulated Cycle Replay")
        simulated_max_cycle = st.slider(
            "Scrub Operational Cycle:",
            min_value=SEQUENCE_LENGTH,
            max_value=engine_max_c,
            value=engine_max_c,
            step=1,
            help="Replay the engine's recorded history from cycle 30 to its final recorded cycle.",
        )

    st.markdown("---")

    # Live-only polling controls (P0-6)
    if is_live_db:
        st.markdown("##### ⏱️ Telemetry Live Sync")
        auto_refresh = st.toggle("Real-Time Polling", value=True, key="live_sync_toggle")
        refresh_rate = st.select_slider("Polling Rate (sec)", options=[1, 2, 3, 5, 10], value=2, key="poll_rate_slider")
        if auto_refresh and has_autorefresh:
            st_autorefresh(interval=refresh_rate * 1000, key="telemetry_stream_heartbeat")

    if st.button("🔄 Refresh data & cache", width="stretch"):
        st.cache_data.clear()
        st.session_state.data_epoch += 1
        st.toast("Data and prediction caches cleared.")

    st.markdown("---")

    broker_line = (
        "<div>• <b>Broker:</b> HiveMQ MQTT (port 1883)</div><div>• <b>Storage:</b> TimescaleDB (port 5432)</div>"
        if is_live_db
        else "<div>• <b>Transport:</b> none — no broker or database attached</div>"
    )
    st.markdown(
        f"""
    <div style="background: rgba(15, 23, 42, 0.6); padding: 12px; border-radius: 8px; border: 1px solid rgba(255,255,255,0.06); font-size: 12px; color: #94a3b8; line-height: 1.6;">
        <div style="color: #38bdf8; font-weight: 700; margin-bottom: 6px;">PROJECT P_215 ARCHITECTURE</div>
        <div>• <b>Source:</b> NASA C-MAPSS FD001</div>
        {broker_line}
        <div>• <b>Model:</b> Bidirectional LSTM (RUL cap 125)</div>
        <div>• <b>Pipeline Status:</b> <span style="color: {'#10b981' if is_live_db else '#f59e0b'}; font-weight: 700;">{data_source_label}</span></div>
    </div>
    """,
        unsafe_allow_html=True,
    )

    with st.expander("ℹ️ About this demo"):
        st.markdown(
            f"""
**Data provenance.** NASA C-MAPSS FD001 turbofan run-to-failure simulation
(100 training engines, 100 held-out test engines). Sensor labels follow the
C-MAPSS documentation.

**What you are seeing.** The public app replays recorded NASA cycles. In this
session the source is **{data_source_label}**. No live hardware, broker or
database is required for the replay.

**Model.** Bidirectional LSTM trained on 30-cycle windows, RUL capped at
{RUL_CAP} cycles. Predictions are the model's estimate, not measurements.

**Pipeline.** The MQTT → TimescaleDB stack (`producer.py`, `consumer.py`,
`docker-compose.yml`) was tested separately with a simulated publisher.

**Limitations.** Only the FD001 subset is supported. Alerts use fixed
{THRESHOLDS['critical']}/{THRESHOLDS['warning']}-cycle thresholds, cycle
counts are not flight hours, and the test-set replay is an offline
simulation, not a real-time feed.
"""
        )

# ---------------------------------------------------------
# 7. DATA FOR SELECTED ENGINE
# ---------------------------------------------------------
full_df = get_engine_frame(replay_set, selected_engine, st.session_state.data_epoch)
if full_df.empty:
    st.warning(f"No telemetry points available for Unit #{selected_engine}.")
    st.stop()

df = full_df
if simulated_max_cycle is not None:
    df = df[df["cycle"] <= int(simulated_max_cycle)].reset_index(drop=True)

current_cycle = int(df["cycle"].max())
total_records = len(df)
has_truth = "true_rul" in df.columns
true_rul_raw = int(df["true_rul"].iloc[-1]) if has_truth and not df.empty else None
true_rul_now = min(true_rul_raw, RUL_CAP) if true_rul_raw is not None else None

rul_val = rul_at_cycle(replay_set, selected_engine, current_cycle, st.session_state.data_epoch)
rul_status, rul_color, rul_icon, rul_desc = classify(rul_val)
normalised_rul = None if rul_val is None else round(min(100.0, rul_val / RUL_CAP * 100.0), 1)

# ---------------------------------------------------------
# 8. HERO HEADER BANNER
# ---------------------------------------------------------
status_badge_class = "badge-live" if is_live_db else "badge-sim"
status_badge_label = "LIVE TIMESCALEDB STREAM" if is_live_db else "C-MAPSS FD001 REPLAY"
model_badge_class = "badge-ai" if model is not None else "badge-off"
model_badge_label = "BIDIRECTIONAL-LSTM: ACTIVE" if model is not None else "MODEL: UNAVAILABLE"
subtitle = (
    "MQTT telemetry → TimescaleDB ingestion → Bidirectional LSTM prognostics & early maintenance warnings"
    if is_live_db
    else "Replay of NASA C-MAPSS FD001 — no broker or database attached. Simulated sensor publisher; no embedded hardware."
)

st.markdown(
    f"""
<div class="hero-banner">
    <div>
        <div class="hero-title">
            <span>🏭 Industrial Machine Remaining Useful Life Prediction (P_215)</span>
            <span class="badge {status_badge_class}"><span class="pulse-dot" style="background-color: {'#10b981' if is_live_db else '#f59e0b'}; box-shadow: 0 0 10px {'#10b981' if is_live_db else '#f59e0b'};"></span> {status_badge_label}</span>
        </div>
        <div class="hero-subtitle">{subtitle}</div>
    </div>
    <div style="display: flex; flex-wrap: wrap; gap: 10px; align-items: center;">
        <span class="badge {model_badge_class}">{model_badge_label}</span>
        <span class="badge" style="background: rgba(192, 132, 252, 0.15); color: #c084fc; border: 1px solid rgba(192, 132, 252, 0.3);">RUL CAP: {RUL_CAP} CYC</span>
    </div>
</div>
""",
    unsafe_allow_html=True,
)

# ---------------------------------------------------------
# 9. EARLY MAINTENANCE WARNING & ALARM BANNERS
# ---------------------------------------------------------
if rul_val is not None and rul_status in ("CRITICAL", "WARNING"):
    if rul_status == "CRITICAL":
        banner_class, title_color, text_color, level_bg, level_text = (
            "alert-critical",
            "#f87171",
            "#fecaca",
            "#ef4444",
            "EMERGENCY LEVEL 1",
        )
        heading = f"🚨 CRITICAL MAINTENANCE ALARM: MACHINERY UNIT #{selected_engine:02d}"
        body = (
            f"Prognostics model predicts critical failure threshold breach within <b>{float(rul_val):.1f} operational cycles</b>. "
            "Trigger emergency overhaul protocol and schedule immediate component replacement."
        )
    else:
        banner_class, title_color, text_color, level_bg, level_text = (
            "alert-warning",
            "#fbbf24",
            "#fef3c7",
            "#f59e0b",
            "ADVISORY LEVEL 2",
        )
        heading = f"⚠️ EARLY MAINTENANCE ADVISORY: MACHINERY UNIT #{selected_engine:02d}"
        body = (
            f"Sensor degradation signatures accelerating. Remaining Useful Life estimated at <b>{float(rul_val):.1f} cycles</b>. "
            "Order spare assemblies and schedule planned maintenance downtime."
        )
    st.markdown(
        f"""
        <div class="alert-banner {banner_class}">
            <div style="display: flex; align-items: center; gap: 12px;">
                <div style="font-size: 26px;">{rul_icon}</div>
                <div>
                    <div style="font-weight: 800; color: {title_color}; font-size: 14px; text-transform: uppercase; letter-spacing: 0.5px;">{heading}</div>
                    <div style="color: {text_color}; font-size: 13px; margin-top: 3px;">{body}</div>
                </div>
            </div>
            <div><span style="background: {level_bg}; color: #000; padding: 6px 14px; border-radius: 6px; font-weight: 800; font-size: 11px; text-transform: uppercase;">{level_text}</span></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

# ---------------------------------------------------------
# 10. EXECUTIVE KPI ROW (responsive grid, P3-4)
# ---------------------------------------------------------
rul_display = f"{float(rul_val):.1f} CYC" if rul_val is not None else "BUFFERING"
norm_display = f"{normalised_rul:.1f}%" if normalised_rul is not None else "—"
true_display = f"{true_rul_now} CYC" if true_rul_now is not None else "—"
if true_rul_now is not None:
    true_sub = f"Dataset label, capped at {RUL_CAP}"
    if true_rul_raw is not None and true_rul_raw > RUL_CAP:
        true_sub += f" (uncapped {true_rul_raw})"
else:
    true_sub = "Not available from live DB"

st.markdown(
    f"""
<div class="kpi-grid">
    <div class="metric-card" style="--card-accent: #38bdf8;">
        <div class="metric-title">TARGET MACHINERY</div>
        <div class="metric-value">Unit #{selected_engine:02d}</div>
        <div class="metric-sub"><span>NASA C-MAPSS FD001</span><span style="color: #38bdf8;">ACTIVE</span></div>
    </div>
    <div class="metric-card" style="--card-accent: #0284c7;">
        <div class="metric-title">CURRENT CYCLE</div>
        <div class="metric-value">{current_cycle}</div>
        <div class="metric-sub"><span>Replayed points: {total_records}</span><span>Window: {SEQUENCE_LENGTH} cyc</span></div>
    </div>
    <div class="metric-card" style="--card-accent: {rul_color};">
        <div class="metric-title">PREDICTED RUL</div>
        <div class="metric-value" style="color: {rul_color};">{rul_display}</div>
        <div class="metric-sub"><span style="color: {rul_color}; font-weight: 700;">{rul_icon} {rul_status}</span><span>{SEQUENCE_LENGTH}-cycle window</span></div>
    </div>
    <div class="metric-card" style="--card-accent: {rul_color};">
        <div class="metric-title">NORMALISED RUL (RUL / {RUL_CAP})</div>
        <div class="metric-value" style="color: {rul_color};">{norm_display}</div>
        <div class="metric-sub"><span>Predicted RUL ÷ cap</span><span>No floor applied</span></div>
    </div>
    <div class="metric-card" style="--card-accent: #c084fc;">
        <div class="metric-title">TRUE RUL AT CYCLE (CAPPED)</div>
        <div class="metric-value">{true_display}</div>
        <div class="metric-sub"><span>{true_sub}</span></div>
    </div>
</div>
""",
    unsafe_allow_html=True,
)

# ---------------------------------------------------------
# 11. PLOTLY CHART THEME
# ---------------------------------------------------------
BASE_CHART_LAYOUT = dict(
    paper_bgcolor="rgba(0, 0, 0, 0)",
    plot_bgcolor="rgba(11, 15, 25, 0.7)",
    font=dict(family="Inter, sans-serif", color="#94a3b8", size=12),
    margin=dict(l=50, r=15, t=10, b=40),
    autosize=True,
    showlegend=False,
    xaxis=dict(
        gridcolor="rgba(255, 255, 255, 0.05)",
        zerolinecolor="rgba(255, 255, 255, 0.08)",
        showline=True,
        linecolor="rgba(255, 255, 255, 0.1)",
        tickfont=dict(color="#94a3b8", size=11),
        title=dict(text="Operating Cycle", font=dict(color="#94a3b8", size=12), standoff=8),
    ),
    yaxis=dict(
        gridcolor="rgba(255, 255, 255, 0.05)",
        zerolinecolor="rgba(255, 255, 255, 0.08)",
        showline=True,
        linecolor="rgba(255, 255, 255, 0.1)",
        tickfont=dict(color="#94a3b8", size=11),
        autorange=True,
    ),
    hoverlabel=dict(
        bgcolor="#1e293b",
        bordercolor="#38bdf8",
        font=dict(color="#f8fafc", family="JetBrains Mono", size=12),
    ),
    hovermode="x unified",
)

PLOT_CONFIG = {"displayModeBar": False, "responsive": True}


def chart_card_header(title, pill=None, pill_color=None):
    pill_html = ""
    if pill:
        color_style = f"color: {pill_color}; border-color: {pill_color};" if pill_color else ""
        pill_html = f'<div class="chart-card-pill" style="{color_style}">{pill}</div>'
    st.markdown(
        f'<div class="chart-card-header"><div class="chart-card-title">{title}</div>{pill_html}</div>',
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------
# 12. DIAGNOSTIC WORKSPACE VIEWS
# ---------------------------------------------------------

# --- VIEW 1: SUBSYSTEM TELEMETRY ---
if nav_view == "📈 Subsystem Telemetry":
    ctrl_col1, ctrl_col2, ctrl_col3 = st.columns([1.8, 1.1, 1.1])
    with ctrl_col1:
        telemetry_view = st.selectbox(
            "Perspective View",
            options=["Split Subsystems (2x2 Grid)", "Individual Sensor Focus", "Latest readings vs baseline"],
            index=0,
            label_visibility="collapsed",
        )
    with ctrl_col2:
        smooth_trend = st.checkbox("✨ 5-Cycle Smoothing", value=True)
    with ctrl_col3:
        show_raw_band = st.checkbox("Show Raw Envelope", value=True)

    st.markdown("<div style='height: 4px;'></div>", unsafe_allow_html=True)

    if telemetry_view == "Split Subsystems (2x2 Grid)":
        chosen_sensors = st.multiselect(
            "Sensor channels to display",
            options=ACTIVE_SENSORS,
            default=["s2", "s3", "s7", "s14"],
            format_func=lambda s: SENSOR_MAPPING[s],
            help="Pick the signals you want in the grid (P3-6).",
        )
        if not chosen_sensors:
            st.info("Select at least one sensor channel.")
        if not smooth_trend and not show_raw_band:
            st.info("Select at least one trace (smoothing or raw envelope).")
        for row_start in range(0, len(chosen_sensors), 2):
            cols = st.columns(2)
            for col, sensor in zip(cols, chosen_sensors[row_start : row_start + 2]):
                with col:
                    with st.container(border=True):
                        current_value = df[sensor].iloc[-1]
                        chart_card_header(
                            f"📊 {SENSOR_MAPPING[sensor]}",
                            pill=f"{current_value:.2f}",
                            pill_color="#38bdf8",
                        )
                        figure = go.Figure()
                        if show_raw_band:
                            figure.add_trace(
                                go.Scatter(
                                    x=df["cycle"],
                                    y=df[sensor],
                                    name="Raw",
                                    line=dict(color="rgba(56,189,248,0.3)", width=1),
                                )
                            )
                        if smooth_trend:
                            smooth = df[sensor].rolling(window=5, min_periods=1).mean()
                            figure.add_trace(
                                go.Scatter(
                                    x=df["cycle"],
                                    y=smooth,
                                    name="Smoothed",
                                    line=dict(color="#38bdf8", width=2.5),
                                )
                            )
                        if smooth_trend or show_raw_band:
                            figure.update_layout(
                                BASE_CHART_LAYOUT,
                                height=255,
                                showlegend=True,
                                legend=dict(orientation="h", x=0, y=1.1, xanchor="left", yanchor="bottom", font=dict(size=11)),
                                margin=dict(l=50, r=15, t=28, b=40),
                            )
                            st.plotly_chart(figure, width="stretch", config=PLOT_CONFIG, key=f"telemetry_{sensor}")

    elif telemetry_view == "Individual Sensor Focus":
        chosen_sensor = st.selectbox(
            "Select Diagnostic Sensor Channel",
            options=ACTIVE_SENSORS,
            format_func=lambda s: f"{SENSOR_MAPPING[s]}",
        )
        sensor_label = SENSOR_MAPPING[chosen_sensor]
        current_value = df[chosen_sensor].iloc[-1]

        if not smooth_trend and not show_raw_band:
            st.info("Select at least one trace (smoothing or raw envelope).")
        with st.container(border=True):
            chart_card_header(f"📊 Detailed Channel Analysis: {sensor_label}", pill=f"Current: {current_value:.3f}")
            figure_focus = go.Figure()
            if show_raw_band:
                figure_focus.add_trace(
                    go.Scatter(x=df["cycle"], y=df[chosen_sensor], name="Raw", line=dict(color="rgba(56,189,248,0.35)", width=1.2))
                )
            if smooth_trend:
                focus_smooth = df[chosen_sensor].rolling(window=5, min_periods=1).mean()
                figure_focus.add_trace(
                    go.Scatter(x=df["cycle"], y=focus_smooth, name="Smoothed", line=dict(color="#38bdf8", width=3))
                )
            if smooth_trend or show_raw_band:
                figure_focus.update_layout(
                    BASE_CHART_LAYOUT,
                    height=380,
                    showlegend=True,
                    legend=dict(orientation="h", x=0, y=1.08, xanchor="left", yanchor="bottom", font=dict(size=11)),
                    margin=dict(l=50, r=15, t=28, b=40),
                )
                st.plotly_chart(figure_focus, width="stretch", config=PLOT_CONFIG, key="telemetry_individual")

    else:
        st.markdown("##### 🔍 Latest readings vs baseline")
        baseline = df[ACTIVE_SENSORS].head(BASELINE_CYCLES).mean()
        latest_readings = df[ACTIVE_SENSORS].iloc[-1].to_frame().reset_index()
        latest_readings.columns = ["Sensor ID", "Current Value"]
        latest_readings["Parameter"] = latest_readings["Sensor ID"].apply(lambda x: SENSOR_MAPPING[x])
        latest_readings[f"Baseline (first {BASELINE_CYCLES})"] = latest_readings["Sensor ID"].apply(lambda x: baseline[x])
        latest_readings["Drift Delta"] = latest_readings["Current Value"] - latest_readings[f"Baseline (first {BASELINE_CYCLES})"]

        st.dataframe(
            latest_readings[["Parameter", "Current Value", f"Baseline (first {BASELINE_CYCLES})", "Drift Delta"]],
            width="stretch",
            hide_index=True,
        )

# --- VIEW 2: AI PROGNOSTICS & RUL TRAJECTORY ---
elif nav_view == "🎯 AI Prognostics & RUL Trajectory":
    prog_col1, prog_col2 = st.columns([1, 2])

    with prog_col1:
        with st.container(border=True):
            chart_card_header("🎯 Neural RUL Gauge", pill=f"{rul_icon} {rul_status}", pill_color=rul_color)
            gauge_val = rul_val if rul_val is not None else 0
            figure_gauge = go.Figure(
                go.Indicator(
                    mode="gauge+number",
                    value=round(float(gauge_val), 1),
                    domain={"x": [0, 1], "y": [0, 1]},
                    number={"valueformat": ".1f", "suffix": " CYC", "font": {"color": rul_color, "family": "JetBrains Mono", "size": 32}},
                    gauge={
                        "axis": {"range": [0, 130], "tickwidth": 1, "tickcolor": "#475569"},
                        "bar": {"color": rul_color, "thickness": 0.28},
                        "bgcolor": "rgba(15, 23, 42, 0.8)",
                        "steps": [
                            {"range": [0, THRESHOLDS["critical"]], "color": "rgba(239, 68, 68, 0.25)"},
                            {"range": [THRESHOLDS["critical"], THRESHOLDS["warning"]], "color": "rgba(245, 158, 11, 0.25)"},
                            {"range": [THRESHOLDS["warning"], 130], "color": "rgba(16, 185, 129, 0.25)"},
                        ],
                        "threshold": {
                            "line": {"color": "#ef4444", "width": 3},
                            "thickness": 0.8,
                            "value": THRESHOLDS["critical"],
                        },
                    },
                )
            )
            figure_gauge.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#94a3b8", size=12),
                height=280,
                margin=dict(l=20, r=20, t=10, b=10),
            )
            st.plotly_chart(figure_gauge, width="stretch", config=PLOT_CONFIG, key="rul_gauge")
            st.caption(f"{rul_desc}. Thresholds: ≤{THRESHOLDS['critical']} critical, ≤{THRESHOLDS['warning']} warning.")

    with prog_col2:
        with st.container(border=True):
            chart_card_header("📉 Predicted vs True RUL over the engine's life", pill=f"{rul_icon} {rul_status}", pill_color=rul_color)
            if model is None:
                st.info("Model unavailable — cannot compute the RUL trajectory.")
            else:
                cycles, series_preds = predict_series(replay_set, selected_engine, st.session_state.data_epoch)
                figure_curve = go.Figure()
                if len(cycles):
                    figure_curve.add_trace(
                        go.Scatter(
                            x=cycles,
                            y=series_preds,
                            mode="lines",
                            name="Predicted RUL",
                            line=dict(color="#38bdf8", width=3),
                        )
                    )
                if has_truth:
                    truth_series = full_df.set_index("cycle").loc[cycles, "true_rul"].clip(upper=RUL_CAP) if len(cycles) else []
                    figure_curve.add_trace(
                        go.Scatter(
                            x=cycles,
                            y=truth_series,
                            mode="lines",
                            name="True RUL (capped)",
                            line=dict(color="#10b981", width=2, dash="dash"),
                        )
                    )
                    truth_note = ""
                else:
                    truth_note = " Ground truth is only available for the NASA replay sets."
                figure_curve.add_vline(x=current_cycle, line_dash="dot", line_color="#f59e0b", annotation_text="Scrubbed cycle")
                for threshold, colour in ((THRESHOLDS["critical"], "#ef4444"), (THRESHOLDS["warning"], "#f59e0b")):
                    figure_curve.add_hline(
                        y=threshold,
                        line_dash="dot",
                        line_color=colour,
                        annotation_text=f"{threshold} cyc",
                        annotation_font_color=colour,
                    )
                figure_curve.update_layout(
                    BASE_CHART_LAYOUT,
                    height=300,
                    yaxis_title="Remaining Useful Life (cycles)",
                    yaxis_range=[0, 130],
                    showlegend=True,
                )
                st.plotly_chart(figure_curve, width="stretch", config=PLOT_CONFIG, key="rul_trajectory")
                st.caption(
                    "Predicted RUL is the model output at every cycle ≥ 30 (batched prediction)."
                    + truth_note
                )

# --- VIEW 3: MULTI-SENSOR DEGRADATION FINGERPRINT (RADAR) ---
elif nav_view == "🕸️ Multi-Sensor Fingerprint":
    rad_col1, rad_col2 = st.columns([1.5, 1])

    with rad_col1:
        with st.container(border=True):
            chart_card_header("🕸️ Sensor drift vs baseline")
            baseline_mean = df[ACTIVE_SENSORS].head(BASELINE_CYCLES).mean()
            current_vals = df[ACTIVE_SENSORS].iloc[-1]
            train_data = dataset_for(replay_set) if not is_live_db else df
            train_min = train_data[ACTIVE_SENSORS].min()
            train_max = train_data[ACTIVE_SENSORS].max()
            range_vals = (train_max - train_min).replace(0, np.nan)
            drift_pct = ((current_vals - baseline_mean) / range_vals * 100).fillna(0)
            norm_current = (drift_pct / 100).clip(-1, 1).values
            labels = [SENSOR_MAPPING[s].split("(")[0].strip() for s in ACTIVE_SENSORS]

            figure_radar = go.Figure()
            figure_radar.add_trace(
                go.Scatterpolar(
                    r=np.zeros(len(labels)),
                    theta=labels,
                    fill="toself",
                    name="Baseline healthy state (0%)",
                    line=dict(color="#10b981", width=1.5),
                    fillcolor="rgba(16, 185, 129, 0.1)",
                )
            )
            figure_radar.add_trace(
                go.Scatterpolar(
                    r=norm_current,
                    theta=labels,
                    fill="toself",
                    name="Current state",
                    line=dict(color="#f43f5e", width=2),
                    fillcolor="rgba(244, 63, 94, 0.2)",
                )
            )
            figure_radar.update_layout(
                polar=dict(
                    bgcolor="rgba(11, 15, 25, 0.7)",
                    radialaxis=dict(
                        visible=True,
                        range=[-1, 1],
                        tickvals=[-1, -0.5, 0, 0.5, 1],
                        ticktext=["−100%", "−50%", "0%", "50%", "100%"],
                        tickfont=dict(color="#cbd5e1", size=11),
                        tickangle=0,
                        gridcolor="rgba(255,255,255,0.12)",
                        linecolor="rgba(255,255,255,0.2)",
                    ),
                    angularaxis=dict(
                        tickfont=dict(color="#cbd5e1", size=12),
                        gridcolor="rgba(255,255,255,0.12)",
                        linecolor="rgba(255,255,255,0.2)",
                    ),
                ),
                paper_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#cbd5e1", size=11),
                height=420,
                showlegend=True,
                legend=dict(orientation="h", x=0.5, xanchor="center", y=-0.08, yanchor="top", font=dict(size=11)),
                margin=dict(l=110, r=80, t=30, b=60),
            )
            st.plotly_chart(figure_radar, width="stretch", config=PLOT_CONFIG, key="radar_drift")
            st.caption(
                f"Radius = (current − baseline) drift as % of the fixed training-set min–max range, clipped to ±100%. "
                f"Radial rings run from −100% at the centre to +100% at the rim, so the green baseline "
                f"(first {BASELINE_CYCLES} cycles) sits on the 0% ring and the red polygon shows current drift."
            )

    with rad_col2:
        st.markdown("##### 🔍 Top sensor drift channels")
        drift = drift_pct.abs().sort_values(ascending=False).head(5)
        for sensor_id, pct in drift.items():
            st.markdown(
                f"""
            <div style="background: rgba(15, 23, 42, 0.85); border: 1px solid rgba(255,255,255,0.06); border-radius: 6px; padding: 10px 14px; margin-bottom: 8px;">
                <div style="display: flex; justify-content: space-between; font-weight: 700; color: #38bdf8; font-size: 12px;">
                    <span>{SENSOR_MAPPING[sensor_id]}</span>
                    <span style="font-family: 'JetBrains Mono'; color: #f8fafc;">{current_vals[sensor_id]:.2f}</span>
                </div>
                <div style="font-size: 12px; color: #94a3b8; margin-top: 4px;">
                    Drift vs baseline: <b style="color: #f43f5e;">{pct:.1f}% of range</b>
                </div>
            </div>
            """,
                unsafe_allow_html=True,
            )

# --- VIEW 4: FLEET-WIDE HEALTH MATRIX ---
elif nav_view == "🏭 Fleet-Wide Health Matrix":
    st.markdown(f"##### 🌐 Fleet health status — {len(fleet_df)} turbofan assets")
    st.caption("Status is derived from the model's predicted RUL at the scrubbed cycle, using the same thresholds as the alarm banners.")

    desired_cycle = current_cycle if not is_live_db else None
    fleet_rows = []
    counts = {"NOMINAL": 0, "WARNING": 0, "CRITICAL": 0, "GATHERING": 0}
    with st.spinner("Scoring the fleet with the LSTM — batch predictions are cached..."):
        for engine_id in engine_list:
            row = fleet_df[fleet_df["engine_id"] == engine_id]
            max_cycle = int(row["latest_cycle"].iloc[0]) if not row.empty else None
            at_cycle = min(desired_cycle, max_cycle) if (desired_cycle is not None and max_cycle is not None) else None
            predicted = rul_at_cycle(replay_set, engine_id, at_cycle, st.session_state.data_epoch)
            status, _, icon, _ = classify(predicted)
            counts[status] += 1
            fleet_rows.append(
                {
                    "Machinery Unit ID": f"Unit #{engine_id:02d}",
                    "Cycles Run": max_cycle,
                    "Scored At Cycle": at_cycle if at_cycle is not None else max_cycle,
                    "Predicted RUL (cycles)": None if predicted is None else round(predicted, 1),
                    "Status": f"{icon} {status}",
                }
            )

    fleet_display = pd.DataFrame(fleet_rows)
    st.dataframe(
        fleet_display,
        width="stretch",
        hide_index=True,
        height=420,
        column_config={
            "Predicted RUL (cycles)": st.column_config.NumberColumn(format="%.1f"),
        },
    )

    fcol1, fcol2, fcol3, fcol4 = st.columns(4)
    fcol1.metric("Monitored assets", len(fleet_df))
    fcol2.metric("🟢 NOMINAL", counts["NOMINAL"])
    fcol3.metric("🟡 WARNING", counts["WARNING"])
    fcol4.metric("🔴 CRITICAL", counts["CRITICAL"])

# --- VIEW 5: MODEL BENCHMARK & NASA GROUND TRUTH ---
elif nav_view == "🧪 Model Benchmark & NASA Ground Truth":
    st.markdown("##### 🧪 NASA C-MAPSS FD001 ground-truth verification")
    st.markdown(
        """
    <div style="font-size: 13px; color: #94a3b8; margin-bottom: 14px;">
        Quantitative verification against the official NASA test engines (<code>test_FD001.txt</code>) and
        ground-truth remaining life labels (<code>RUL_FD001.txt</code>). Metrics are reported against both
        capped (≤125 cycles, the training label) and uncapped ground truth.
    </div>
    """,
        unsafe_allow_html=True,
    )

    metrics_file = BASE_DIR / "model_metrics.json"
    if not metrics_file.exists():
        st.info("Run `python src/train_model.py` to evaluate the model on the test set.")
    else:
        with open(metrics_file, "r") as handle:
            metrics = json.load(handle)

        capped = metrics.get("metrics_capped") or {
            "rmse": metrics.get("rmse"),
            "mae": metrics.get("mae"),
            "r2_score": metrics.get("r2_score"),
            "nasa_score": metrics.get("nasa_score"),
        }
        uncapped = metrics.get("metrics_uncapped")

        primary_seed = metrics.get("primary_seed", 42)
        deployed_label = f"Deployed model (seed {primary_seed})"

        st.markdown(f"###### {deployed_label} — capped ground truth (RUL ≤ {RUL_CAP}, training label)")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Test RMSE", f"{capped['rmse']} cycles", help="Root mean squared error on 100 test engines.")
        m2.metric("Mean Absolute Error", f"{capped['mae']} cycles")
        m3.metric("R² Score", f"{capped['r2_score']}")
        m4.metric("NASA Asymmetric Score", f"{capped['nasa_score']}", help="Corrected Saxena et al. (2008) score; late predictions penalised harder.")

        if uncapped:
            st.markdown(f"###### {deployed_label} — uncapped ground truth (original RUL labels)")
            u1, u2, u3, u4 = st.columns(4)
            u1.metric("Test RMSE", f"{uncapped['rmse']} cycles")
            u2.metric("Mean Absolute Error", f"{uncapped['mae']} cycles")
            u3.metric("R² Score", f"{uncapped['r2_score']}")
            u4.metric("NASA Asymmetric Score", f"{uncapped['nasa_score']}")

        seed_summary = metrics.get("seed_summary", {})
        if seed_summary and seed_summary.get("n_seeds", 1) > 1:
            n_seeds = seed_summary["n_seeds"]
            st.markdown(f"###### {n_seeds}-seed check — capped ground truth (mean ± std)")
            sc = seed_summary["metrics_capped"]
            s1, s2, s3, s4 = st.columns(4)
            s1.metric("Test RMSE (cycles)", f"{sc['rmse']['mean']} ± {sc['rmse']['std']}", help="Across all training seeds.")
            s2.metric("Mean Absolute Error (cycles)", f"{sc['mae']['mean']} ± {sc['mae']['std']}")
            s3.metric("R² Score", f"{sc['r2_score']['mean']} ± {sc['r2_score']['std']}")
            s4.metric("NASA Asymmetric Score", f"{sc['nasa_score']['mean']} ± {sc['nasa_score']['std']}")

        st.markdown("<div style='height: 10px;'></div>", unsafe_allow_html=True)

        per_engine = metrics.get("per_engine", [])
        if per_engine:
            engine_df = pd.DataFrame(per_engine)
            benchmark_col1, benchmark_col2 = st.columns([1.4, 1])
            with benchmark_col1:
                with st.container(border=True):
                    chart_card_header(f"Predicted vs true RUL — all {len(engine_df)} test engines")
                    figure_scatter = go.Figure()
                    figure_scatter.add_trace(
                        go.Scatter(
                            x=engine_df["actual_rul_capped"],
                            y=engine_df["predicted_rul"],
                            mode="markers",
                            name="Engines",
                            marker=dict(color="#38bdf8", size=7, opacity=0.75),
                        )
                    )
                    axis_max = max(float(engine_df["actual_rul_capped"].max()), float(engine_df["predicted_rul"].max())) + 5
                    figure_scatter.add_trace(
                        go.Scatter(
                            x=[0, axis_max],
                            y=[0, axis_max],
                            mode="lines",
                            name="y = x",
                            line=dict(color="#f59e0b", dash="dash", width=1.5),
                        )
                    )
                    figure_scatter.update_layout(
                        BASE_CHART_LAYOUT,
                        height=340,
                        xaxis_title="True RUL (capped)",
                        yaxis_title="Predicted RUL",
                        showlegend=True,
                    )
                    st.plotly_chart(figure_scatter, width="stretch", config=PLOT_CONFIG, key="bench_scatter")
            with benchmark_col2:
                with st.container(border=True):
                    chart_card_header("Residual distribution")
                    figure_residual = go.Figure(
                        go.Histogram(x=engine_df["error"], nbinsx=24, marker_color="#c084fc", opacity=0.8)
                    )
                    figure_residual.update_layout(
                        BASE_CHART_LAYOUT,
                        height=340,
                        xaxis_title="Predicted − actual RUL (cycles)",
                        yaxis_title="Engines",
                    )
                    st.plotly_chart(figure_residual, width="stretch", config=PLOT_CONFIG, key="bench_residual")

            early_late = metrics.get("early_late") or {}
            late = early_late.get("late", int((engine_df["error"] > 0).sum()))
            early = early_late.get("early", int((engine_df["error"] < 0).sum()))
            bias = early_late.get("mean_bias", round(float(engine_df["error"].mean()), 2))
            b1, b2, b3 = st.columns(3)
            b1.metric("Late predictions (d > 0)", late, help="Late predictions are the dangerous side and carry the larger NASA penalty.")
            b2.metric("Early predictions (d < 0)", early)
            b3.metric("Mean bias (cycles)", f"{bias:+.2f}")

            st.dataframe(
                engine_df.rename(
                    columns={
                        "engine_id": "Engine ID",
                        "actual_rul": "True RUL (uncapped)",
                        "actual_rul_capped": "True RUL (capped)",
                        "predicted_rul": "Predicted RUL",
                        "error": "Residual",
                        "early_late": "Early / late",
                    }
                ),
                width="stretch",
                hide_index=True,
                height=320,
            )

        history_file = BASE_DIR / "training_history.json"
        if history_file.exists():
            with open(history_file, "r") as handle:
                history = json.load(handle)
            if "loss" in history and "val_loss" in history:
                with st.container(border=True):
                    chart_card_header("Training history (Huber loss)")
                    epochs = list(range(1, len(history["loss"]) + 1))
                    figure_history = go.Figure()
                    figure_history.add_trace(
                        go.Scatter(x=epochs, y=history["loss"], name="Train loss", line=dict(color="#38bdf8", width=2))
                    )
                    figure_history.add_trace(
                        go.Scatter(x=epochs, y=history["val_loss"], name="Validation loss", line=dict(color="#f59e0b", width=2))
                    )
                    figure_history.update_layout(
                        BASE_CHART_LAYOUT,
                        height=300,
                        xaxis_title="Epoch",
                        yaxis_title="Huber loss",
                        showlegend=True,
                    )
                    st.plotly_chart(figure_history, width="stretch", config=PLOT_CONFIG, key="bench_history")
                    refit_note = ""
                    if metrics.get("refit_on_all_engines"):
                        refit_note = (
                            f" The shipped model was refit on all training engines for "
                            f"{metrics.get('best_epochs', 'the best')} epochs."
                        )
                    st.caption(
                        f"Validation engines are held out by engine ID: {metrics.get('validation_engines', [])}."
                        + refit_note
                    )

        analysis_file = BASE_DIR / "model_analysis.json"
        if analysis_file.exists():
            with open(analysis_file, "r") as handle:
                analysis = json.load(handle)
            with st.expander("Baselines & ablations (uncapped-truth RMSE, single runs)"):
                baseline_rows = []
                for name, values in analysis.get("baselines", {}).items():
                    scores = values.get("uncapped") or values["capped"]
                    baseline_rows.append(
                        {"Model": f"{name} (single run)", "RMSE": scores["rmse"], "MAE": scores["mae"], "R²": scores["r2_score"]}
                    )
                if uncapped:
                    baseline_rows.append(
                        {
                            "Model": f"deployed BiLSTM (seed {primary_seed}, refit)",
                            "RMSE": uncapped["rmse"],
                            "MAE": uncapped["mae"],
                            "R²": uncapped["r2_score"],
                        }
                    )
                else:
                    baseline_rows.append(
                        {"Model": f"deployed BiLSTM (seed {primary_seed}, refit)", "RMSE": capped["rmse"], "MAE": capped["mae"], "R²": capped["r2_score"]}
                    )
                st.markdown("**Baselines (uncapped truth)**")
                st.dataframe(pd.DataFrame(baseline_rows), width="stretch", hide_index=True)
                st.markdown("**Window length (uncapped truth)**")
                st.dataframe(
                    pd.DataFrame(
                        [
                            {
                                "Window": key,
                                "RMSE (uncapped truth)": value["metrics_uncapped"]["rmse"],
                                "MAE (uncapped truth)": value["metrics_uncapped"]["mae"],
                                "R² (uncapped truth)": value["metrics_uncapped"]["r2_score"],
                            }
                            for key, value in analysis.get("ablations", {}).get("window_length", {}).items()
                        ]
                    ),
                    width="stretch",
                    hide_index=True,
                )
                st.markdown("**RUL cap (uncapped truth only — capped columns are not comparable across caps)**")
                st.dataframe(
                    pd.DataFrame(
                        [
                            {
                                "Cap": key,
                                "RMSE (uncapped truth)": value["metrics_uncapped"]["rmse"],
                                "MAE (uncapped truth)": value["metrics_uncapped"]["mae"],
                                "R² (uncapped truth)": value["metrics_uncapped"]["r2_score"],
                            }
                            for key, value in analysis.get("ablations", {}).get("rul_cap", {}).items()
                        ]
                    ),
                    width="stretch",
                    hide_index=True,
                )
                seed_unc = (seed_summary.get("metrics_uncapped") or {}).get("rmse", {}) if seed_summary else {}
                if seed_unc.get("std"):
                    noise_text = f"about {seed_unc['std']:.1f} RMSE"
                else:
                    noise_text = "about 2 RMSE"
                st.caption(
                    f"Baselines and ablation arms are single runs (seed 0, 40-epoch budget, no all-engine refit) "
                    f"and everything here is scored against uncapped truth. The 5-seed RMSE standard deviation is "
                    f"{noise_text}, so most gaps between arms are within seed noise. The window-30 arm differs from "
                    f"the deployed model (seed {primary_seed}, refit on all 100 training engines) for the same reason."
                )

# --- VIEW 6: RAW TELEMETRY HYPERTABLE ---
elif nav_view == "📋 Raw Telemetry Hypertable":
    df_display = df.copy()
    inactive_sensors = [
        f"s{i}" for i in range(1, 22)
        if f"s{i}" not in ACTIVE_SENSORS and f"s{i}" in df_display.columns
    ]
    if inactive_sensors:
        df_display = df_display.drop(columns=inactive_sensors)
    rename_dict = {col: SENSOR_MAPPING[col] for col in ACTIVE_SENSORS if col in df_display.columns}
    rename_dict.update(
        {
            "engine_id": "Engine ID",
            "time": "Timestamp (UTC)",
            "cycle": "Operating Cycle",
            "setting_1": "Altitude Setting",
            "setting_2": "Mach Number Setting",
            "setting_3": "Throttle Setting",
            "true_rul": "True RUL (uncapped)",
            "max_cycle": "Final Cycle",
        }
    )
    df_display.rename(columns=rename_dict, inplace=True)
    if not is_live_db and "Timestamp (UTC)" in df_display.columns:
        df_display = df_display.drop(columns=["Timestamp (UTC)"])

    total_display_rows = len(df_display)
    if total_display_rows <= 100:
        rows_note = f"all {total_display_rows} rows"
    else:
        rows_note = f"showing last 100 of {total_display_rows} rows"

    rcol1, rcol2 = st.columns([3, 1])
    with rcol1:
        st.markdown(
            f"##### 🗄️ Ingested records — Unit #{selected_engine:02d} ({rows_note})"
        )
    with rcol2:
        csv = df_display.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="📥 Export CSV telemetry",
            data=csv,
            file_name=f"engine_{selected_engine}_telemetry.csv",
            mime="text/csv",
            width="stretch",
        )

    # Space so the dataframe hover toolbar does not cover the export button.
    st.markdown("<div style='height: 44px;'></div>", unsafe_allow_html=True)
    st.dataframe(
        df_display.tail(100).sort_values(by="Operating Cycle", ascending=False),
        width="stretch",
        height=400,
    )
