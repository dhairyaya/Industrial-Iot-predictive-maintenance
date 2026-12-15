import os
import sys
import time
import json
from pathlib import Path
from dotenv import load_dotenv
import paho.mqtt.client as mqtt
import psycopg2
from psycopg2 import OperationalError

# Load .env for local development
load_dotenv()

# ── Database config ─────────────────────────────────────────────────────────
DB_HOST     = os.getenv("DB_HOST", "localhost")
DB_PORT     = os.getenv("DB_PORT", "5432")
DB_NAME     = os.getenv("DB_NAME", "predictive_maintenance")
DB_USER     = os.getenv("DB_USER", "admin")
DB_PASSWORD = os.getenv("DB_PASSWORD", "adminpassword")

# Vulnerable defaults are acceptable for the local demo only. Outside local
# mode, refuse to start with an unset/weak password (P2-12).
APP_ENV = os.getenv("APP_ENV", "local").lower()
if APP_ENV not in ("local", "dev", "demo") and DB_PASSWORD in ("", "adminpassword"):
    raise SystemExit(
        "⛔ Refusing to start: DB_PASSWORD is unset or uses the demo default while APP_ENV=%s." % APP_ENV
    )

# ── MQTT config ──────────────────────────────────────────────────────────────
MQTT_HOST  = os.getenv("MQTT_HOST", "localhost")
MQTT_PORT  = int(os.getenv("MQTT_PORT", "1883"))
MQTT_TOPIC = "factory/engine/telemetry"

def get_db_connection(max_retries=10, retry_delay=3):
    """Attempt TimescaleDB connection with retry logic."""
    for attempt in range(1, max_retries + 1):
        try:
            conn = psycopg2.connect(
                host=DB_HOST,
                database=DB_NAME,
                user=DB_USER,
                password=DB_PASSWORD,
                port=DB_PORT
            )
            conn.autocommit = True
            print(f"✅ Connected to TimescaleDB ({DB_USER}@{DB_HOST}:{DB_PORT}/{DB_NAME})")
            return conn
        except OperationalError as e:
            print(f"⚠️  [DB Attempt {attempt}/{max_retries}] TimescaleDB not ready: {e}")
            if attempt < max_retries:
                print(f"   Waiting {retry_delay}s for container to become healthy...")
                time.sleep(retry_delay)
    return None

def on_connect(client, userdata, flags, reason_code, properties=None):
    if reason_code == 0:
        print(f"📡 Subscribed to MQTT topic: '{MQTT_TOPIC}'")
        client.subscribe(MQTT_TOPIC, qos=1)
    else:
        print(f"❌ Failed to connect to MQTT broker with result code {reason_code}")

stats = {"total_ingested": 0, "errors": 0}

def on_message(client, userdata, msg):
    conn = userdata.get("conn")
    if conn is None or conn.closed:
        print("⚠️ Database connection lost. Reconnecting...")
        userdata["conn"] = get_db_connection()
        conn = userdata.get("conn")
        if conn is None:
            print("❌ Reconnection failed. Dropping message.")
            return

    try:
        payload = json.loads(msg.payload.decode('utf-8'))

        insert_query = """
            INSERT INTO engine_telemetry
            (time, run_id, engine_id, cycle, setting_1, setting_2, setting_3, sensor_readings)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
            ON CONFLICT (engine_id, cycle, time) DO NOTHING;
        """

        with conn.cursor() as cursor:
            cursor.execute(insert_query, (
                payload['time'],
                payload.get('run_id', 'default'),
                payload['engine_id'],
                payload['cycle'],
                payload['setting_1'],
                payload['setting_2'],
                payload['setting_3'],
                json.dumps(payload['sensor_readings'])
            ))

        stats["total_ingested"] += 1
        total = stats["total_ingested"]
        if total % 10 == 0 or total <= 5:
            print(f"💾 [TimescaleDB] Ingested #{total:>4d} | Asset: Unit #{payload['engine_id']:02d} | Cycle: {payload['cycle']:>3d}")

    except Exception as e:
        stats["errors"] += 1
        print(f"❌ Error persisting telemetry: {e}")

def main():
    print("=" * 70)
    print("📥 [INGESTION GATEWAY] MQTT -> TimescaleDB Time-Series Consumer")
    print("=" * 70)

    conn = get_db_connection()
    if conn is None:
        print("❌ Could not connect to TimescaleDB. Exiting.")
        sys.exit(1)

    client = mqtt.Client(
        mqtt.CallbackAPIVersion.VERSION2,
        client_id="NASA_Sensor_Ingestion_Consumer",
        userdata={"conn": conn},
        protocol=mqtt.MQTTv5,
    )
    client.on_connect = on_connect
    client.on_message = on_message

    for attempt in range(1, 11):
        try:
            client.connect(MQTT_HOST, MQTT_PORT, 60)
            break
        except Exception as e:
            print(f"⚠️  MQTT broker unreachable ({MQTT_HOST}:{MQTT_PORT}): {e}. Retrying in 3s...")
            time.sleep(3)
    else:
        print("❌ MQTT connection failed after retries.")
        sys.exit(1)

    print("🚀 Listening for continuous telemetry packets (Press Ctrl+C to stop)...")
    try:
        client.loop_forever()
    except KeyboardInterrupt:
        print("\n🛑 Ingestion stopped by user.")
    finally:
        client.disconnect()
        if conn and not conn.closed:
            conn.close()
        print("🔌 Clean shutdown completed.")

if __name__ == "__main__":
    main()
