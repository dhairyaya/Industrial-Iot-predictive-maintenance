import os
import sys
import time
import json
import uuid
import argparse
import datetime
from pathlib import Path
from dotenv import load_dotenv
import pandas as pd
import paho.mqtt.client as mqtt

# Load .env for local development
load_dotenv()

# ── Paths & Config ────────────────────────────────────────────────────────────
BASE_DIR  = Path(__file__).parent.parent
MQTT_HOST = os.getenv("MQTT_HOST", "localhost")
MQTT_PORT = int(os.getenv("MQTT_PORT", "1883"))
MQTT_TOPIC = "factory/engine/telemetry"

def parse_args():
    parser = argparse.ArgumentParser(
        description="Simulated IoT Telemetry Publisher - NASA C-MAPSS Turbofan Degradation Streamer"
    )
    parser.add_argument(
        "--engine",
        type=int,
        default=None,
        help="Stream telemetry for a specific engine ID (e.g. --engine 1). Default: all engines."
    )
    parser.add_argument(
        "--speed",
        type=float,
        default=0.5,
        help="Simulation interval between cycles in seconds (default: 0.5s, use 0.1 for fast-forward)."
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="train_FD001.txt",
        choices=["train_FD001.txt"],
        help="C-MAPSS dataset file to stream from. Only FD001 is supported: the model, "
             "scaler and sensor list are FD001-specific (FD002/FD004 have six operating conditions)."
    )
    parser.add_argument(
        "--loop",
        action="store_true",
        help="Continuously loop the telemetry stream once it reaches final run-to-failure cycle."
    )
    return parser.parse_args()

def connect_mqtt(client, host, port, max_retries=10, retry_delay=3):
    """Attempt MQTT broker connection with graceful retries."""
    for attempt in range(1, max_retries + 1):
        try:
            client.connect(host, port, 60)
            print(f"✅ [MQTT IoT Gateway] Connected to HiveMQ Broker ({host}:{port})")
            return True
        except Exception as e:
            print(f"⚠️  [Attempt {attempt}/{max_retries}] Broker not reachable ({host}:{port}): {e}")
            if attempt < max_retries:
                print(f"   Ensure HiveMQ container is running (`docker compose up -d hivemq`). Retrying in {retry_delay}s...")
                time.sleep(retry_delay)
    return False

def main():
    args = parse_args()
    data_path = BASE_DIR / "CMaps" / args.dataset

    if not data_path.exists():
        print(f"❌ Dataset file not found at: {data_path}")
        sys.exit(1)

    columns = ['engine_id', 'cycle', 'setting_1', 'setting_2', 'setting_3'] + [f's{i}' for i in range(1, 22)]
    print(f"📂 Loading industrial telemetry data from {args.dataset}...")
    df = pd.read_csv(data_path, sep=r'\s+', header=None, names=columns)

    if args.engine is not None:
        df = df[df['engine_id'] == args.engine].copy()
        if df.empty:
            print(f"❌ Engine ID #{args.engine} not found in {args.dataset}!")
            sys.exit(1)
        print(f"🎯 Target asset selected: Turbofan Unit #{args.engine:02d} ({len(df)} total operational cycles)")
    else:
        print(f"🏭 Fleet-wide simulation: {df['engine_id'].nunique()} engines ({len(df)} total operational records)")

    client = mqtt.Client(
        mqtt.CallbackAPIVersion.VERSION2,
        client_id="NASA_Industrial_IoT_Producer",
        protocol=mqtt.MQTTv5,
    )
    if not connect_mqtt(client, MQTT_HOST, MQTT_PORT):
        print("❌ Could not connect to MQTT broker after multiple attempts. Exiting.")
        sys.exit(1)

    client.loop_start()

    print("\n" + "=" * 70)
    print("📡 [SIMULATED IOT PUBLISHER] Streaming Degradation Telemetry to HiveMQ")
    print(f"   • Topic      : {MQTT_TOPIC}")
    print(f"   • Frequency  : 1 cycle per {args.speed}s")
    print(f"   • Continuous : {'Enabled (--loop)' if args.loop else 'Single Run'}")
    print("   Press Ctrl+C to stop the simulation.")
    print("=" * 70 + "\n")

    iteration = 1
    run_id = f"sim-{datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')}-{uuid.uuid4().hex[:8]}"
    try:
        while True:
            for index, row in df.iterrows():
                payload = {
                    "time": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                    "run_id": run_id,
                    "engine_id": int(row['engine_id']),
                    "cycle": int(row['cycle']),
                    "setting_1": float(row['setting_1']),
                    "setting_2": float(row['setting_2']),
                    "setting_3": float(row['setting_3']),
                    "sensor_readings": {f"s{i}": float(row[f's{i}']) for i in range(1, 22)}
                }

                client.publish(MQTT_TOPIC, json.dumps(payload), qos=1)

                # Formatted terminal telemetry monitor
                t24 = payload['sensor_readings'].get('s2', 0.0)
                t30 = payload['sensor_readings'].get('s3', 0.0)
                p30 = payload['sensor_readings'].get('s7', 0.0)
                print(
                    f"📤 [IoT Stream] Unit #{payload['engine_id']:02d} | "
                    f"Cycle: {payload['cycle']:>3d} | "
                    f"LPC Temp: {t24:>6.2f}°R | "
                    f"HPC Temp: {t30:>6.2f}°R | "
                    f"HPC Press: {p30:>6.2f} psia"
                )

                time.sleep(args.speed)

            if not args.loop:
                print("\n🏁 Reached end of telemetry dataset.")
                break
            iteration += 1
            print(f"\n🔄 Looping telemetry simulation (Iteration #{iteration})...\n")

    except KeyboardInterrupt:
        print("\n🛑 Telemetry streaming stopped by user.")
    finally:
        client.loop_stop()
        client.disconnect()
        print("🔌 MQTT Client disconnected cleanly.")

if __name__ == "__main__":
    main()
