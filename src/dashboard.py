import os
import json
import datetime
from datetime import datetime, timezone
from pathlib import Path
from dotenv import load_dotenv

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
import psycopg2
import joblib
import tensorflow as tf

# Load .env variables
load_dotenv()

BASE_DIR = Path(__file__).parent.parent

# ---------------------------------------------------------
# 1. STREAMLIT CONFIGURATION & CUSTOM DARK THEME
# ---------------------------------------------------------
st.set_page_config(
    page_title="Project P_215: Industrial Machine RUL Prediction",
    page_icon="🏭",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Enterprise CSS Theme
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
        background-color: #0b0f19;
        color: #f8fafc;
    }

    .main .block-container {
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
        justify-content: space-between;
        align-items: center;
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.35);
    }

    .hero-title {
        font-size: 20px;
        font-weight: 800;
        color: #f8fafc;
        display: flex;
        align-items: center;
        gap: 12px;
    }

    .hero-subtitle {
        font-size: 12px;
        color: #94a3b8;
        margin-top: 4px;
    }

    .badge {
        font-size: 10.5px;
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
        font-size: 11px;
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
        font-size: 11px;
        color: #64748b;
        display: flex;
        justify-content: space-between;
    }

    .chart-container-card {
        background: rgba(15, 23, 42, 0.75);
        border: 1px solid rgba(255, 255, 255, 0.06);
        border-radius: 10px;
        padding: 16px;
        margin-bottom: 14px;
        box-shadow: 0 4px 14px rgba(0, 0, 0, 0.2);
    }

    .chart-card-header {
        display: flex;
        justify-content: space-between;
        align-items: center;
        margin-bottom: 10px;
    }

    .chart-card-title {
        font-size: 13.5px;
        font-weight: 700;
        color: #f8fafc;
    }

    .chart-card-pill {
        font-family: 'JetBrains Mono', monospace;
        font-size: 11px;
        font-weight: 700;
        padding: 3px 8px;
        border-radius: 5px;
        border: 1px solid rgba(255, 255, 255, 0.1);
        background: rgba(255, 255, 255, 0.05);
    }
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------
# 2. AUTO-REFRESH CONFIGURATION
# ---------------------------------------------------------
try:
    from streamlit_autorefresh import st_autorefresh
    has_autorefresh = True
except ImportError:
    has_autorefresh = False

# ---------------------------------------------------------
# 3. LOAD MACHINE LEARNING ASSETS
# ---------------------------------------------------------
@st.cache_resource(show_spinner=False)
def load_ml_assets():
    try:
        model = tf.keras.models.load_model(BASE_DIR / 'lstm_rul_model.keras')
        scaler = joblib.load(BASE_DIR / 'scaler.gz')
        return model, scaler
    except Exception:
        return None, None

model, scaler = load_ml_assets()

# 15 active degradation sensors (dropping flatline sensors s1, s5, s10, s16, s18, s19)
active_sensors = ['s2', 's3', 's4', 's6', 's7', 's8', 's9', 's11', 's12', 's13', 's14', 's15', 's17', 's20', 's21']

sensor_mapping = {
    's2': 'LPC Outlet Temp (°R)',
    's3': 'HPC Outlet Temp (°R)',
    's4': 'LPT Outlet Temp (°R)',
    's6': 'Bypass-Duct Pressure (psia)',
    's7': 'HPC Outlet Pressure (psia)',
    's8': 'Physical Fan Speed (rpm)',
    's9': 'Physical Core Speed (rpm)',
    's11': 'HPC Static Pressure (psia)',
    's12': 'Fuel Flow Ratio',
    's13': 'Corrected Fan Speed (rpm)',
    's14': 'Corrected Core Speed (rpm)',
    's15': 'Bypass Ratio',
    's17': 'Bleed Enthalpy',
    's20': 'HPT Coolant Bleed (lbm/s)',
    's21': 'LPT Coolant Bleed (lbm/s)'
}

# ---------------------------------------------------------
# 4. DATA PIPELINE (HYBRID: TIMESCALEDB + C-MAPSS REPLAY)
# ---------------------------------------------------------
@st.cache_data(show_spinner=False)
def load_cmapss_dataset():
    """Load C-MAPSS FD001 dataset as fallback / local simulation source."""
    try:
        csv_path = BASE_DIR / "CMaps" / "train_FD001.txt"
        cols = ['engine_id', 'cycle', 'setting_1', 'setting_2', 'setting_3'] + [f's{i}' for i in range(1, 22)]
        return pd.read_csv(csv_path, sep=r'\s+', header=None, names=cols)
    except Exception:
        return pd.DataFrame()

def init_db_connection():
    try:
        return psycopg2.connect(
            host=os.getenv("DB_HOST", "localhost"),
            database=os.getenv("DB_NAME", "predictive_maintenance"),
            user=os.getenv("DB_USER", "admin"),
            password=os.getenv("DB_PASSWORD", "adminpassword"),
            port=os.getenv("DB_PORT", "5432"),
            connect_timeout=2
        )
    except Exception:
        return None

db_conn = init_db_connection()

def get_fleet_summary(conn):
    if conn is not None:
        try:
            query = """
                SELECT 
                    engine_id, 
                    MAX(cycle) as latest_cycle, 
                    MAX(time) as latest_telemetry_time,
                    COUNT(*) as data_points
                FROM engine_telemetry 
                GROUP BY engine_id 
                ORDER BY engine_id ASC;
            """
            df_fleet = pd.read_sql(query, conn)
            if not df_fleet.empty:
                return df_fleet, "TimescaleDB (Live Hypertable)"
        except Exception:
            pass

    # Fallback to C-MAPSS local simulation
    raw_df = load_cmapss_dataset()
    if not raw_df.empty:
        summary = raw_df.groupby('engine_id').agg(
            latest_cycle=('cycle', 'max'),
            data_points=('cycle', 'count')
        ).reset_index()
        summary['latest_telemetry_time'] = datetime.now(timezone.utc).isoformat()
        return summary, "C-MAPSS Simulation (Local Replay)"

    return pd.DataFrame(), "No Telemetry Available"

fleet_df, data_source_label = get_fleet_summary(db_conn)
is_live_db = "TimescaleDB" in data_source_label

def get_engine_data(engine_id, max_cycle=None):
    if is_live_db and db_conn is not None:
        try:
            query = f"""
                SELECT time, cycle, setting_1, setting_2, setting_3, sensor_readings 
                FROM engine_telemetry 
                WHERE engine_id = {int(engine_id)} 
                ORDER BY cycle ASC;
            """
            df_raw = pd.read_sql(query, db_conn)
            if not df_raw.empty:
                sensors_df = pd.json_normalize(
                    df_raw['sensor_readings'].apply(lambda x: x if isinstance(x, dict) else json.loads(x))
                ).astype(float)
                result = pd.concat([df_raw[['time', 'cycle', 'setting_1', 'setting_2', 'setting_3']], sensors_df], axis=1)
                return result
        except Exception:
            pass

    # Simulation fallback
    raw_df = load_cmapss_dataset()
    if not raw_df.empty:
        sub = raw_df[raw_df['engine_id'] == int(engine_id)].copy()
        if max_cycle is not None:
            sub = sub[sub['cycle'] <= int(max_cycle)].copy()
        sub['time'] = datetime.now(timezone.utc).isoformat()
        return sub
    return pd.DataFrame()

# ---------------------------------------------------------
# 5. SIDEBAR: NAVIGATION, ASSET CONTROLS & ARCHITECTURE
# ---------------------------------------------------------
if fleet_df.empty:
    st.error("⚠️ Neither TimescaleDB nor C-MAPSS dataset was found. Check your CMaps directory.")
    st.stop()

engine_list = fleet_df['engine_id'].tolist()
if "selected_engine_id" not in st.session_state:
    st.session_state.selected_engine_id = engine_list[0] if engine_list else 1

if st.session_state.selected_engine_id not in engine_list and engine_list:
    st.session_state.selected_engine_id = engine_list[0]

with st.sidebar:
    st.markdown("""
    <div style="display: flex; align-items: center; gap: 10px; margin-bottom: 12px; padding-top: 5px;">
        <div style="width: 38px; height: 38px; background: linear-gradient(135deg, #0284c7, #6366f1); border-radius: 8px; display: flex; align-items: center; justify-content: center; font-size: 20px; box-shadow: 0 4px 12px rgba(99, 102, 241, 0.4);">
            🏭
        </div>
        <div>
            <div style="font-weight: 800; font-size: 13.5px; color: #f8fafc; letter-spacing: 0.2px; line-height: 1.2;">PROJECT P_215</div>
            <div style="font-size: 10px; color: #38bdf8; text-transform: uppercase; font-weight: 600;">IoT Predictive Maintenance</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")

    # Diagnostic Workspace Navigation
    st.markdown("##### 🧭 Diagnostic Workspace")
    nav_view = st.radio(
        "Select Diagnostic View",
        options=[
            "📈 Subsystem Telemetry",
            "🎯 AI Prognostics & Degradation Curve",
            "🕸️ Multi-Sensor Fingerprint",
            "🏭 Fleet-Wide Health Matrix",
            "🧪 Model Benchmark & NASA Ground Truth",
            "📋 Raw Telemetry Hypertable"
        ],
        key="nav_view_selector",
        label_visibility="collapsed"
    )

    st.markdown("---")

    # Machine Unit Selector
    st.markdown("##### ⚙️ Monitored Machinery Asset")
    current_idx = engine_list.index(st.session_state.selected_engine_id) if st.session_state.selected_engine_id in engine_list else 0

    def on_engine_selection_change():
        st.session_state.selected_engine_id = st.session_state.machinery_selector_widget

    selected_engine = st.selectbox(
        "Select Machinery Asset",
        options=engine_list,
        index=current_idx,
        format_func=lambda x: f"Turbine Unit #{x:02d}",
        key="machinery_selector_widget",
        on_change=on_engine_selection_change,
        label_visibility="collapsed"
    )
    selected_engine = st.session_state.selected_engine_id

    # Simulation scrubber when offline
    simulated_max_cycle = None
    if not is_live_db:
        raw_engine_df = load_cmapss_dataset()
        engine_max_c = int(raw_engine_df[raw_engine_df['engine_id'] == selected_engine]['cycle'].max()) if not raw_engine_df.empty else 150
        st.markdown("##### 🕹️ Simulated Cycle Replay")
        simulated_max_cycle = st.slider(
            "Scrub Operational Cycle:",
            min_value=30,
            max_value=engine_max_c,
            value=engine_max_c,
            step=1,
            help="Simulate the engine degrading over time from cycle 30 to final failure."
        )

    st.markdown("---")

    # Real-Time Telemetry Sync
    st.markdown("##### ⏱️ Telemetry Live Sync")
    auto_refresh = st.toggle("Real-Time Polling", value=True, key="live_sync_toggle")
    refresh_rate = st.select_slider("Polling Rate (sec)", options=[1, 2, 3, 5, 10], value=2, key="poll_rate_slider")

    if auto_refresh and has_autorefresh and is_live_db:
        st_autorefresh(interval=refresh_rate * 1000, key="telemetry_stream_heartbeat")

    # Quick Refresh Buttons
    col_btn1, col_btn2 = st.columns(2)
    with col_btn1:
        if st.button("🔄 Sync Now", use_container_width=True):
            st.cache_data.clear()
            st.rerun()
    with col_btn2:
        if st.button("🧹 Clear Cache", use_container_width=True):
            st.cache_data.clear()
            st.success("Refreshed!")

    st.markdown("---")

    # Architecture Card
    st.markdown(f"""
    <div style="background: rgba(15, 23, 42, 0.6); padding: 12px; border-radius: 8px; border: 1px solid rgba(255,255,255,0.06); font-size: 11px; color: #94a3b8; line-height: 1.5;">
        <div style="color: #38bdf8; font-weight: 700; margin-bottom: 6px;">PROJECT P_215 ARCHITECTURE</div>
        <div>• <b>Source:</b> NASA C-MAPSS FD001</div>
        <div>• <b>Broker:</b> HiveMQ MQTT (port 1883)</div>
        <div>• <b>Storage:</b> TimescaleDB (port 5432)</div>
        <div>• <b>Model:</b> Bidirectional LSTM (Cap 125)</div>
        <div>• <b>Pipeline Status:</b> <span style="color: {'#10b981' if is_live_db else '#f59e0b'}; font-weight: 700;">{data_source_label}</span></div>
    </div>
    """, unsafe_allow_html=True)

# ---------------------------------------------------------
# 6. DATA PROCESSING & LSTM INFERENCE ENGINE
# ---------------------------------------------------------
df = get_engine_data(selected_engine, max_cycle=simulated_max_cycle)

if df.empty:
    st.warning(f"No telemetry points available for Unit #{selected_engine}.")
    st.stop()

current_cycle = int(df['cycle'].max())
total_records = len(df)
latest_timestamp = df['time'].iloc[-1] if 'time' in df.columns else datetime.now(timezone.utc).isoformat()

# LSTM RUL Prediction
rul_val = None
rul_status = "GATHERING"
rul_color = "#38bdf8"
rul_badge_text = "INSUFFICIENT BUFFER (< 30 CYCLES)"
health_index = 100.0

if len(df) >= 30 and model is not None and scaler is not None:
    recent_data = df.tail(30).copy()
    recent_features = recent_data[active_sensors].values
    scaled_features = scaler.transform(recent_features)
    lstm_input = scaled_features.reshape(1, 30, len(active_sensors))

    pred = model.predict(lstm_input, verbose=0)
    rul_val = max(0, int(round(pred[0][0])))

    nominal_baseline_cycles = 125
    health_index = min(100.0, max(5.0, (rul_val / nominal_baseline_cycles) * 100.0))

    # Early Maintenance Warnings classification
    if rul_val > 60:
        rul_status = "NOMINAL"
        rul_color = "#10b981"  # Emerald
        rul_badge_text = "OPTIMAL HEALTH — NO SERVICE REQUIRED"
    elif rul_val > 25:
        rul_status = "WARNING"
        rul_color = "#f59e0b"  # Amber
        rul_badge_text = "EARLY WARNING — SCHEDULE INSPECTION"
    else:
        rul_status = "CRITICAL"
        rul_color = "#ef4444"  # Crimson Red
        rul_badge_text = "CRITICAL ALARM — IMMINENT OVERHAUL REQUIRED"

# ---------------------------------------------------------
# 7. HERO HEADER BANNER
# ---------------------------------------------------------
status_badge_class = "badge-live" if is_live_db else "badge-sim"
status_badge_label = "LIVE TIMESCALEDB STREAM" if is_live_db else "C-MAPSS REPLAY SIMULATION"

st.markdown(f"""
<div class="hero-banner">
    <div>
        <div class="hero-title">
            <span>🏭 Industrial Machine Remaining Useful Life Prediction (P_215)</span>
            <span class="badge {status_badge_class}"><span class="pulse-dot" style="background-color: {'#10b981' if is_live_db else '#f59e0b'}; box-shadow: 0 0 10px {'#10b981' if is_live_db else '#f59e0b'};"></span> {status_badge_label}</span>
        </div>
        <div class="hero-subtitle">
            Embedded IoT Telemetry (MQTT) → TimescaleDB Ingestion → Bidirectional LSTM Prognostics & Early Maintenance Warnings
        </div>
    </div>
    <div style="display: flex; gap: 10px; align-items: center;">
        <span class="badge badge-ai">BIDIRECTIONAL-LSTM: ACTIVE</span>
        <span class="badge" style="background: rgba(192, 132, 252, 0.15); color: #c084fc; border: 1px solid rgba(192, 132, 252, 0.3);">RUL CAP: 125 CYC</span>
    </div>
</div>
""", unsafe_allow_html=True)

# ---------------------------------------------------------
# 8. EARLY MAINTENANCE WARNING & ALARM BANNERS
# ---------------------------------------------------------
if rul_val is not None:
    if rul_val <= 25:
        st.markdown(f"""
        <div class="alert-banner alert-critical">
            <div style="display: flex; align-items: center; gap: 12px;">
                <div style="font-size: 26px;">🚨</div>
                <div>
                    <div style="font-weight: 800; color: #f87171; font-size: 14px; text-transform: uppercase; letter-spacing: 0.5px;">
                        CRITICAL MAINTENANCE ALARM: MACHINERY UNIT #{selected_engine:02d}
                    </div>
                    <div style="color: #fecaca; font-size: 12.5px; margin-top: 3px;">
                        Prognostics model predicts critical failure threshold breach within <b>{rul_val} operational cycles</b>. Trigger emergency overhaul protocol and schedule immediate component replacement.
                    </div>
                </div>
            </div>
            <div>
                <span style="background: #ef4444; color: #fff; padding: 6px 14px; border-radius: 6px; font-weight: 800; font-size: 11px; text-transform: uppercase;">EMERGENCY LEVEL 1</span>
            </div>
        </div>
        """, unsafe_allow_html=True)
    elif rul_val <= 60:
        st.markdown(f"""
        <div class="alert-banner alert-warning">
            <div style="display: flex; align-items: center; gap: 12px;">
                <div style="font-size: 26px;">⚠️</div>
                <div>
                    <div style="font-weight: 800; color: #fbbf24; font-size: 14px; text-transform: uppercase; letter-spacing: 0.5px;">
                        EARLY MAINTENANCE ADVISORY: MACHINERY UNIT #{selected_engine:02d}
                    </div>
                    <div style="color: #fef3c7; font-size: 12.5px; margin-top: 3px;">
                        Sensor degradation signatures accelerating. Remaining Useful Life estimated at <b>{rul_val} cycles</b>. Order spare turbofan assemblies and schedule planned maintenance downtime.
                    </div>
                </div>
            </div>
            <div>
                <span style="background: #f59e0b; color: #000; padding: 6px 14px; border-radius: 6px; font-weight: 800; font-size: 11px; text-transform: uppercase;">ADVISORY LEVEL 2</span>
            </div>
        </div>
        """, unsafe_allow_html=True)

# ---------------------------------------------------------
# 9. EXECUTIVE KPI ROW
# ---------------------------------------------------------
kpi1, kpi2, kpi3, kpi4, kpi5 = st.columns(5)

with kpi1:
    st.markdown(f"""
    <div class="metric-card" style="--card-accent: #38bdf8;">
        <div class="metric-title">TARGET MACHINERY</div>
        <div class="metric-value">Unit #{selected_engine:02d}</div>
        <div class="metric-sub">
            <span>Turbofan HPC/LPC</span>
            <span style="color: #38bdf8;">ACTIVE</span>
        </div>
    </div>
    """, unsafe_allow_html=True)

with kpi2:
    st.markdown(f"""
    <div class="metric-card" style="--card-accent: #0284c7;">
        <div class="metric-title">CURRENT CYCLE</div>
        <div class="metric-value">{current_cycle}</div>
        <div class="metric-sub">
            <span>Total Points: {total_records}</span>
            <span>+1 cyc/tick</span>
        </div>
    </div>
    """, unsafe_allow_html=True)

with kpi3:
    rul_display = f"{rul_val} CYC" if rul_val is not None else "BUFFERING"
    st.markdown(f"""
    <div class="metric-card" style="--card-accent: {rul_color};">
        <div class="metric-title">PREDICTED RUL</div>
        <div class="metric-value" style="color: {rul_color};">{rul_display}</div>
        <div class="metric-sub">
            <span style="color: {rul_color}; font-weight: 700;">{rul_status}</span>
            <span>30-Cyc Window</span>
        </div>
    </div>
    """, unsafe_allow_html=True)

with kpi4:
    st.markdown(f"""
    <div class="metric-card" style="--card-accent: {rul_color};">
        <div class="metric-title">HEALTH INDEX</div>
        <div class="metric-value" style="color: {rul_color};">{health_index:.1f}%</div>
        <div class="metric-sub">
            <span>Integrity Score</span>
            <span>Baseline: 125 cyc</span>
        </div>
    </div>
    """, unsafe_allow_html=True)

with kpi5:
    est_hours = f"{rul_val * 1.8:.0f} hrs" if rul_val is not None else "-- hrs"
    st.markdown(f"""
    <div class="metric-card" style="--card-accent: #c084fc;">
        <div class="metric-title">EST. OPERATING TIME</div>
        <div class="metric-value">{est_hours}</div>
        <div class="metric-sub">
            <span>Flight Hours Equivalent</span>
            <span>1.8h / cycle</span>
        </div>
    </div>
    """, unsafe_allow_html=True)

st.markdown("<div style='height: 12px;'></div>", unsafe_allow_html=True)

# ---------------------------------------------------------
# 10. PLOTLY CHART THEME
# ---------------------------------------------------------
BASE_CHART_LAYOUT = dict(
    paper_bgcolor='rgba(0, 0, 0, 0)',
    plot_bgcolor='rgba(11, 15, 25, 0.7)',
    font=dict(family="Inter, sans-serif", color="#94a3b8", size=11),
    margin=dict(l=50, r=15, t=10, b=40),
    autosize=True,
    showlegend=False,
    xaxis=dict(
        gridcolor='rgba(255, 255, 255, 0.05)',
        zerolinecolor='rgba(255, 255, 255, 0.08)',
        showline=True,
        linecolor='rgba(255, 255, 255, 0.1)',
        tickfont=dict(color="#94a3b8", size=10),
        title=dict(text="Operating Cycle", font=dict(color="#94a3b8", size=11), standoff=8)
    ),
    yaxis=dict(
        gridcolor='rgba(255, 255, 255, 0.05)',
        zerolinecolor='rgba(255, 255, 255, 0.08)',
        showline=True,
        linecolor='rgba(255, 255, 255, 0.1)',
        tickfont=dict(color="#94a3b8", size=10),
        autorange=True
    ),
    hoverlabel=dict(
        bgcolor="#1e293b",
        bordercolor="#38bdf8",
        font=dict(color="#f8fafc", family="JetBrains Mono", size=11)
    ),
    hovermode="x unified"
)

PLOT_CONFIG = {'displayModeBar': False, 'responsive': True}

# ---------------------------------------------------------
# 11. DIAGNOSTIC WORKSPACE VIEWS
# ---------------------------------------------------------

# --- VIEW 1: SUBSYSTEM TELEMETRY ---
if nav_view == "📈 Subsystem Telemetry":
    ctrl_col1, ctrl_col2, ctrl_col3 = st.columns([1.8, 1.1, 1.1])
    with ctrl_col1:
        telemetry_view = st.selectbox(
            "Perspective View",
            options=["Split Subsystems (2x2 Grid)", "Individual Sensor Focus", "Full Engine Matrix"],
            index=0,
            label_visibility="collapsed"
        )
    with ctrl_col2:
        smooth_trend = st.checkbox("✨ 5-Cycle Smoothing", value=True)
    with ctrl_col3:
        show_raw_band = st.checkbox("Show Raw Envelope", value=True)

    st.markdown("<div style='height: 4px;'></div>", unsafe_allow_html=True)

    if telemetry_view == "Split Subsystems (2x2 Grid)":
        row1_c1, row1_c2 = st.columns(2)

        # LPC Outlet Temp (s2)
        with row1_c1:
            curr_s2 = df['s2'].iloc[-1]
            st.markdown(f"""
            <div class="chart-container-card">
                <div class="chart-card-header">
                    <div class="chart-card-title">🌡️ {sensor_mapping['s2']}</div>
                    <div style="display: flex; align-items: center; gap: 8px;">
                        <div class="chart-card-pill" style="color: #38bdf8;">{curr_s2:.2f} °R</div>
                    </div>
                </div>
            """, unsafe_allow_html=True)

            fig1 = go.Figure()
            if show_raw_band:
                fig1.add_trace(go.Scatter(x=df['cycle'], y=df['s2'], name="Raw", line=dict(color="rgba(56,189,248,0.3)", width=1)))
            if smooth_trend:
                s2_smooth = df['s2'].rolling(window=5, min_periods=1).mean()
                fig1.add_trace(go.Scatter(x=df['cycle'], y=s2_smooth, name="Smoothed", line=dict(color="#38bdf8", width=2.5)))
            fig1.update_layout(BASE_CHART_LAYOUT, height=260, yaxis_title="Temp (°R)")
            st.plotly_chart(fig1, use_container_width=True, config=PLOT_CONFIG)
            st.markdown("</div>", unsafe_allow_html=True)

        # HPC Outlet Temp (s3)
        with row1_c2:
            curr_s3 = df['s3'].iloc[-1]
            st.markdown(f"""
            <div class="chart-container-card">
                <div class="chart-card-header">
                    <div class="chart-card-title">🔥 {sensor_mapping['s3']}</div>
                    <div style="display: flex; align-items: center; gap: 8px;">
                        <div class="chart-card-pill" style="color: #fb7185;">{curr_s3:.2f} °R</div>
                    </div>
                </div>
            """, unsafe_allow_html=True)

            fig2 = go.Figure()
            if show_raw_band:
                fig2.add_trace(go.Scatter(x=df['cycle'], y=df['s3'], name="Raw", line=dict(color="rgba(251,113,133,0.3)", width=1)))
            if smooth_trend:
                s3_smooth = df['s3'].rolling(window=5, min_periods=1).mean()
                fig2.add_trace(go.Scatter(x=df['cycle'], y=s3_smooth, name="Smoothed", line=dict(color="#fb7185", width=2.5)))
            fig2.update_layout(BASE_CHART_LAYOUT, height=260, yaxis_title="Temp (°R)")
            st.plotly_chart(fig2, use_container_width=True, config=PLOT_CONFIG)
            st.markdown("</div>", unsafe_allow_html=True)

        row2_c1, row2_c2 = st.columns(2)

        # HPC Pressure (s7)
        with row2_c1:
            curr_s7 = df['s7'].iloc[-1]
            st.markdown(f"""
            <div class="chart-container-card">
                <div class="chart-card-header">
                    <div class="chart-card-title">💨 {sensor_mapping['s7']}</div>
                    <div style="display: flex; align-items: center; gap: 8px;">
                        <div class="chart-card-pill" style="color: #10b981;">{curr_s7:.2f} psia</div>
                    </div>
                </div>
            """, unsafe_allow_html=True)

            fig3 = go.Figure()
            if show_raw_band:
                fig3.add_trace(go.Scatter(x=df['cycle'], y=df['s7'], name="Raw", line=dict(color="rgba(16,185,129,0.3)", width=1)))
            if smooth_trend:
                s7_smooth = df['s7'].rolling(window=5, min_periods=1).mean()
                fig3.add_trace(go.Scatter(x=df['cycle'], y=s7_smooth, name="Smoothed", line=dict(color="#10b981", width=2.5)))
            fig3.update_layout(BASE_CHART_LAYOUT, height=260, yaxis_title="Pressure (psia)")
            st.plotly_chart(fig3, use_container_width=True, config=PLOT_CONFIG)
            st.markdown("</div>", unsafe_allow_html=True)

        # Corrected Core Speed (s14)
        with row2_c2:
            curr_s14 = df['s14'].iloc[-1]
            st.markdown(f"""
            <div class="chart-container-card">
                <div class="chart-card-header">
                    <div class="chart-card-title">⚙️ {sensor_mapping['s14']}</div>
                    <div style="display: flex; align-items: center; gap: 8px;">
                        <div class="chart-card-pill" style="color: #c084fc;">{curr_s14:.1f} rpm</div>
                    </div>
                </div>
            """, unsafe_allow_html=True)

            fig4 = go.Figure()
            if show_raw_band:
                fig4.add_trace(go.Scatter(x=df['cycle'], y=df['s14'], name="Raw", line=dict(color="rgba(192,132,252,0.3)", width=1)))
            if smooth_trend:
                s14_smooth = df['s14'].rolling(window=5, min_periods=1).mean()
                fig4.add_trace(go.Scatter(x=df['cycle'], y=s14_smooth, name="Smoothed", line=dict(color="#c084fc", width=2.5)))
            fig4.update_layout(BASE_CHART_LAYOUT, height=260, yaxis_title="Speed (rpm)")
            st.plotly_chart(fig4, use_container_width=True, config=PLOT_CONFIG)
            st.markdown("</div>", unsafe_allow_html=True)

    elif telemetry_view == "Individual Sensor Focus":
        chosen_sensor = st.selectbox(
            "Select Diagnostic Sensor Channel",
            options=active_sensors,
            format_func=lambda s: f"{sensor_mapping[s]}"
        )
        sensor_label = sensor_mapping[chosen_sensor]
        curr_v = df[chosen_sensor].iloc[-1]

        st.markdown(f"""
        <div class="chart-container-card">
            <div class="chart-card-header">
                <div class="chart-card-title">📊 Detailed Channel Analysis: {sensor_label}</div>
                <div class="chart-card-pill">Current: {curr_v:.3f}</div>
            </div>
        """, unsafe_allow_html=True)

        fig_focus = go.Figure()
        fig_focus.add_trace(go.Scatter(x=df['cycle'], y=df[chosen_sensor], name="Raw", line=dict(color="rgba(56,189,248,0.35)", width=1.2)))
        if smooth_trend:
            focus_smooth = df[chosen_sensor].rolling(window=5, min_periods=1).mean()
            fig_focus.add_trace(go.Scatter(x=df['cycle'], y=focus_smooth, name="Smoothed", line=dict(color="#38bdf8", width=3)))
        fig_focus.update_layout(BASE_CHART_LAYOUT, height=360, yaxis_title=sensor_label)
        st.plotly_chart(fig_focus, use_container_width=True, config=PLOT_CONFIG)
        st.markdown("</div>", unsafe_allow_html=True)

    else:
        st.markdown("##### 🔍 Real-Time Sensor Readings Snapshot")
        latest_readings = df[active_sensors].iloc[-1].to_frame().reset_index()
        latest_readings.columns = ['Sensor ID', 'Current Value']
        latest_readings['Parameter'] = latest_readings['Sensor ID'].apply(lambda x: sensor_mapping[x])
        latest_readings['Baseline (First 10)'] = latest_readings['Sensor ID'].apply(lambda x: df.head(10)[x].mean())
        latest_readings['Drift Delta'] = latest_readings['Current Value'] - latest_readings['Baseline (First 10)']

        st.dataframe(
            latest_readings[['Parameter', 'Current Value', 'Baseline (First 10)', 'Drift Delta']],
            use_container_width=True,
            hide_index=True
        )

# --- VIEW 2: AI PROGNOSTICS & DEGRADATION CURVE ---
elif nav_view == "🎯 AI Prognostics & Degradation Curve":
    prog_col1, prog_col2 = st.columns([1, 2])

    with prog_col1:
        st.markdown(f"""
        <div class="chart-container-card">
            <div class="chart-card-header">
                <div class="chart-card-title">🎯 Neural RUL Gauge</div>
                <div class="chart-card-pill" style="color: {rul_color}; border-color: {rul_color};">{rul_status}</div>
            </div>
        """, unsafe_allow_html=True)

        gauge_val = rul_val if rul_val is not None else 0
        fig_gauge = go.Figure(go.Indicator(
            mode="gauge+number",
            value=gauge_val,
            domain={'x': [0, 1], 'y': [0, 1]},
            number={'suffix': " CYC", 'font': {'color': rul_color, 'family': 'JetBrains Mono', 'size': 32}},
            gauge={
                'axis': {'range': [0, 130], 'tickwidth': 1, 'tickcolor': "#475569"},
                'bar': {'color': rul_color, 'thickness': 0.28},
                'bgcolor': "rgba(15, 23, 42, 0.8)",
                'steps': [
                    {'range': [0, 25], 'color': 'rgba(239, 68, 68, 0.25)'},
                    {'range': [25, 60], 'color': 'rgba(245, 158, 11, 0.25)'},
                    {'range': [60, 130], 'color': 'rgba(16, 185, 129, 0.25)'}
                ],
                'threshold': {
                    'line': {'color': "#ef4444", 'width': 3},
                    'thickness': 0.8,
                    'value': 25
                }
            }
        ))
        fig_gauge.update_layout(paper_bgcolor='rgba(0,0,0,0)', font=dict(color="#94a3b8"), height=280, margin=dict(l=20, r=20, t=10, b=10))
        st.plotly_chart(fig_gauge, use_container_width=True, config=PLOT_CONFIG)
        st.markdown("</div>", unsafe_allow_html=True)

    with prog_col2:
        st.markdown(f"""
        <div class="chart-container-card">
            <div class="chart-card-header">
                <div class="chart-card-title">📉 Run-to-Failure Degradation Trajectory</div>
                <div class="chart-card-pill" style="color: {rul_color};">Health: {health_index:.1f}%</div>
            </div>
        """, unsafe_allow_html=True)

        # Historical Degradation Trajectory Curve
        fig_curve = go.Figure()
        # Simulated run-to-failure baseline curve for this engine
        total_cyc = current_cycle + (rul_val if rul_val is not None else 50)
        history_x = np.arange(1, current_cycle + 1)
        history_health = 100.0 - (history_x / total_cyc) ** 1.8 * 100.0

        fig_curve.add_trace(go.Scatter(
            x=history_x,
            y=history_health,
            mode='lines',
            name='Observed Degradation',
            line=dict(color='#38bdf8', width=3)
        ))

        if rul_val is not None:
            future_x = np.arange(current_cycle, total_cyc + 1)
            future_health = 100.0 - (future_x / total_cyc) ** 1.8 * 100.0
            fig_curve.add_trace(go.Scatter(
                x=future_x,
                y=future_health,
                mode='lines',
                name='Predicted Trajectory',
                line=dict(color='#f59e0b', width=2.5, dash='dash')
            ))

        fig_curve.add_hline(y=20, line_dash="dot", line_color="#ef4444", annotation_text="Critical Overhaul Limit (20%)", annotation_font_color="#ef4444")
        fig_curve.update_layout(BASE_CHART_LAYOUT, height=280, yaxis_title="Machinery Health Index (%)", showlegend=True)
        st.plotly_chart(fig_curve, use_container_width=True, config=PLOT_CONFIG)
        st.markdown("</div>", unsafe_allow_html=True)

# --- VIEW 3: MULTI-SENSOR DEGRADATION FINGERPRINT (RADAR) ---
elif nav_view == "🕸️ Multi-Sensor Fingerprint":
    rad_col1, rad_col2 = st.columns([1.5, 1])

    with rad_col1:
        st.markdown("""
        <div class="chart-container-card">
            <div class="chart-card-header">
                <div class="chart-card-title">🕸️ Degradation Radar Fingerprint</div>
            </div>
        """, unsafe_allow_html=True)

        baseline_mean = df[active_sensors].head(15).mean()
        current_vals = df[active_sensors].iloc[-1]
        range_vals = (df[active_sensors].max() - df[active_sensors].min()).replace(0, 1.0)
        norm_current = ((current_vals - baseline_mean) / range_vals).clip(-1, 1).values
        labels = [sensor_mapping[s].split('(')[0].strip() for s in active_sensors]

        fig_radar = go.Figure()
        fig_radar.add_trace(go.Scatterpolar(
            r=np.zeros(len(labels)),
            theta=labels,
            fill='toself',
            name='Baseline Healthy State',
            line=dict(color='#10b981', width=1.5),
            fillcolor='rgba(16, 185, 129, 0.1)'
        ))
        fig_radar.add_trace(go.Scatterpolar(
            r=norm_current,
            theta=labels,
            fill='toself',
            name='Current Operational State',
            line=dict(color='#f43f5e', width=2),
            fillcolor='rgba(244, 63, 94, 0.2)'
        ))
        fig_radar.update_layout(
            polar=dict(radialaxis=dict(visible=True, range=[-1, 1], gridcolor="rgba(255,255,255,0.08)")),
            paper_bgcolor='rgba(0,0,0,0)',
            font=dict(color="#94a3b8", size=9),
            height=380,
            showlegend=True,
            margin=dict(l=40, r=40, t=20, b=20)
        )
        st.plotly_chart(fig_radar, use_container_width=True, config=PLOT_CONFIG)
        st.markdown("</div>", unsafe_allow_html=True)

    with rad_col2:
        st.markdown("##### 🔍 Top Sensor Drift Channels")
        drift = ((current_vals - baseline_mean).abs() / range_vals * 100).sort_values(ascending=False).head(5)
        for s_id, pct in drift.items():
            st.markdown(f"""
            <div style="background: rgba(15, 23, 42, 0.85); border: 1px solid rgba(255,255,255,0.06); border-radius: 6px; padding: 10px 14px; margin-bottom: 8px;">
                <div style="display: flex; justify-content: space-between; font-weight: 700; color: #38bdf8; font-size: 12px;">
                    <span>{sensor_mapping[s_id]}</span>
                    <span style="font-family: 'JetBrains Mono'; color: #f8fafc;">{current_vals[s_id]:.2f}</span>
                </div>
                <div style="font-size: 11px; color: #94a3b8; margin-top: 4px;">
                    Relative Variance Drift: <b style="color: #f43f5e;">{pct:.1f}%</b>
                </div>
            </div>
            """, unsafe_allow_html=True)

# --- VIEW 4: FLEET-WIDE HEALTH MATRIX ---
elif nav_view == "🏭 Fleet-Wide Health Matrix":
    st.markdown("##### 🌐 Fleet Health & Degradation Status (100 Turbofan Assets)")
    fleet_display = fleet_df.copy()
    fleet_display['Status'] = fleet_display['latest_cycle'].apply(
        lambda c: "🟢 NOMINAL" if c < 100 else ("🟡 MONITOR" if c < 180 else "🔴 HIGH WEAR")
    )
    fleet_display.rename(columns={
        'engine_id': 'Machinery Unit ID',
        'latest_cycle': 'Cycles Run',
        'latest_telemetry_time': 'Last Heartbeat',
        'data_points': 'Total Records'
    }, inplace=True)

    st.dataframe(fleet_display, use_container_width=True, hide_index=True)

    fcol1, fcol2, fcol3 = st.columns(3)
    fcol1.metric("Monitored Turbofan Assets", len(fleet_df))
    fcol2.metric("Fleet Average Cycles", f"{fleet_df['latest_cycle'].mean():.1f}")
    fcol3.metric("Fleet Max Operating Cycle", f"{fleet_df['latest_cycle'].max()}")

# --- VIEW 5: MODEL BENCHMARK & NASA GROUND TRUTH ---
elif nav_view == "🧪 Model Benchmark & NASA Ground Truth":
    st.markdown("##### 🧪 NASA C-MAPSS FD001 Ground Truth Verification")
    st.markdown("""
    <div style="font-size: 12.5px; color: #94a3b8; margin-bottom: 14px;">
        Quantitative prognostics verification against official NASA C-MAPSS test engines (<code>test_FD001.txt</code>) and ground-truth remaining life labels (<code>RUL_FD001.txt</code>).
    </div>
    """, unsafe_allow_html=True)

    metrics_file = BASE_DIR / "model_metrics.json"
    if metrics_file.exists():
        with open(metrics_file, "r") as f:
            m = json.load(f)

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Test RMSE", f"{m['rmse']} cycles", delta="Piecewise-Linear Cap", delta_color="normal")
        m2.metric("Mean Absolute Error", f"{m['mae']} cycles")
        m3.metric("R² Score", f"{m['r2_score']}")
        m4.metric("NASA Asymmetric Score", f"{m['nasa_score']}")

        st.markdown("<div style='height: 10px;'></div>", unsafe_allow_html=True)

        samples = m.get("sample_predictions", [])
        if samples:
            sample_df = pd.DataFrame(samples)
            unit_labels = [f"Unit #{int(r['engine_id']):02d}" for _, r in sample_df.iterrows()]
            fig_bench = go.Figure()
            fig_bench.add_trace(go.Bar(
                x=unit_labels,
                y=sample_df['actual_rul'],
                name='Actual Ground Truth RUL',
                marker_color='#38bdf8'
            ))
            fig_bench.add_trace(go.Bar(
                x=unit_labels,
                y=sample_df['predicted_rul'],
                name='Bidirectional LSTM Predicted RUL',
                marker_color='#f59e0b'
            ))
            fig_bench.update_layout(
                title="NASA Test Engines — Actual RUL vs Model Predictions",
                barmode='group',
                xaxis_title="Turbine Engine ID",
                yaxis_title="Remaining Useful Life (Cycles)",
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(11, 15, 25, 0.7)',
                font=dict(color="#94a3b8"),
                height=380,
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
            )
            st.plotly_chart(fig_bench, use_container_width=True, config=PLOT_CONFIG)

            sample_df['Absolute Error'] = (sample_df['actual_rul'] - sample_df['predicted_rul']).abs().round(1)
            sample_df.rename(columns={
                'engine_id': 'Machinery Unit ID',
                'actual_rul': 'Actual Ground Truth RUL',
                'predicted_rul': 'LSTM Predicted RUL'
            }, inplace=True)
            st.dataframe(sample_df, use_container_width=True, hide_index=True)
    else:
        st.info("Run `python src/train_model.py` to evaluate the model on the test set.")

# --- VIEW 6: RAW TELEMETRY HYPERTABLE ---
elif nav_view == "📋 Raw Telemetry Hypertable":
    df_display = df.copy()
    rename_dict = {col: sensor_mapping[col] for col in active_sensors if col in df_display.columns}
    rename_dict.update({
        'time': 'Timestamp (UTC)',
        'cycle': 'Operating Cycle',
        'setting_1': 'Altitude Setting',
        'setting_2': 'Mach Number Setting',
        'setting_3': 'Throttle Setting'
    })
    df_display.rename(columns=rename_dict, inplace=True)

    rcol1, rcol2 = st.columns([3, 1])
    with rcol1:
        st.markdown(f"##### 🗄️ Ingested Records — Unit #{selected_engine:02d} ({len(df)} total rows)")
    with rcol2:
        csv = df_display.to_csv(index=False).encode('utf-8')
        st.download_button(
            label="📥 Export CSV Telemetry",
            data=csv,
            file_name=f"engine_{selected_engine}_telemetry.csv",
            mime="text/csv",
            use_container_width=True
        )

    st.dataframe(
        df_display.tail(100).sort_values(by='Operating Cycle', ascending=False),
        use_container_width=True,
        height=400
    )
