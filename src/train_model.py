import json
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input, LSTM, Dense, Dropout, Bidirectional
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

# ── Paths ────────────────────────────────────────────────────────────────────
BASE_DIR   = Path(__file__).parent.parent
TRAIN_PATH = BASE_DIR / "CMaps" / "train_FD001.txt"
TEST_PATH  = BASE_DIR / "CMaps" / "test_FD001.txt"
RUL_PATH   = BASE_DIR / "CMaps" / "RUL_FD001.txt"

# ── 1. Column Schemas ────────────────────────────────────────────────────────
columns = ['engine_id', 'cycle', 'setting_1', 'setting_2', 'setting_3'] + [f's{i}' for i in range(1, 22)]

# Active degradation sensors (dropping flatline/invariant sensors s1, s5, s10, s16, s18, s19)
active_sensors = ['s2', 's3', 's4', 's6', 's7', 's8', 's9', 's11', 's12', 's13', 's14', 's15', 's17', 's20', 's21']

print("📊 Loading NASA C-MAPSS FD001 training data...")
df_train = pd.read_csv(TRAIN_PATH, sep=r'\s+', header=None, names=columns)

# ── 2. Piecewise-Linear RUL Labeling (NASA Standard, Cap=125) ────────────────
# Standard industry practice: healthy engines don't exhibit degradation signatures
# early in life. Clipping RUL to 125 stabilizes training and focuses loss on the
# actual failure trajectory.
RUL_CAP = 125
max_cycles = df_train.groupby('engine_id')['cycle'].max().reset_index()
max_cycles.rename(columns={'cycle': 'max_cycle'}, inplace=True)
df_train = df_train.merge(max_cycles, on=['engine_id'], how='left')
df_train['RUL'] = (df_train['max_cycle'] - df_train['cycle']).clip(upper=RUL_CAP)
df_train.drop(columns=['max_cycle'], inplace=True)

print(f"✅ RUL calculated with Piecewise-Linear cap at {RUL_CAP} cycles.")
print(f"   Training records: {len(df_train)} across {df_train['engine_id'].nunique()} turbofan engines.")

# ── 3. Feature Normalization ─────────────────────────────────────────────────
scaler = MinMaxScaler(feature_range=(0, 1))
df_train[active_sensors] = scaler.fit_transform(df_train[active_sensors])

# ── 4. Sequence Generation (Sliding Window of 30 Cycles) ─────────────────────
sequence_length = 30
X_train, y_train = [], []

for engine_id in df_train['engine_id'].unique():
    engine_data = df_train[df_train['engine_id'] == engine_id]
    data_matrix = engine_data[active_sensors].values
    rul_array = engine_data['RUL'].values
    
    for i in range(len(engine_data) - sequence_length):
        X_train.append(data_matrix[i : i + sequence_length, :])
        y_train.append(rul_array[i + sequence_length])

X_train = np.array(X_train)
y_train = np.array(y_train)

print(f"⚙️ Generated {X_train.shape[0]} temporal sequences of shape ({sequence_length}, {len(active_sensors)}).")

# ── 5. Enhanced LSTM Architecture ────────────────────────────────────────────
# Bidirectional LSTM to capture temporal dynamics,
# followed by LSTM layer, Dropout for regularization, and Dense prognostics head.
model = Sequential([
    Input(shape=(sequence_length, len(active_sensors))),
    Bidirectional(LSTM(64, return_sequences=True)),
    Dropout(0.2),
    LSTM(32, return_sequences=False),
    Dropout(0.2),
    Dense(32, activation='relu'),
    Dense(16, activation='relu'),
    Dense(1)
])

model.compile(
    loss='huber',
    optimizer=Adam(learning_rate=0.001),
    metrics=['mae']
)
model.summary()

# ── 6. Model Training with Early Stopping ────────────────────────────────────
callbacks = [
    EarlyStopping(monitor='val_loss', patience=6, restore_best_weights=True, verbose=1),
    ModelCheckpoint(str(BASE_DIR / 'lstm_rul_model.keras'), monitor='val_loss', save_best_only=True, verbose=0)
]

print("🚀 Training LSTM Prognostics Model...")
history = model.fit(
    X_train, y_train,
    epochs=40,
    batch_size=64,
    validation_split=0.15,
    callbacks=callbacks,
    verbose=1
)

# ── 7. Save Model and Scaler ─────────────────────────────────────────────────
model.save(BASE_DIR / 'lstm_rul_model.keras')
joblib.dump(scaler, BASE_DIR / 'scaler.gz')
print("💾 Model saved to 'lstm_rul_model.keras' and Scaler saved to 'scaler.gz'.")

# ── 8. Model Evaluation on Official NASA Test Set ─────────────────────────────
print("\n🧪 Evaluating against official NASA C-MAPSS test set (test_FD001.txt)...")
df_test = pd.read_csv(TEST_PATH, sep=r'\s+', header=None, names=columns)
rul_ground_truth = pd.read_csv(RUL_PATH, header=None, names=['true_rul'])['true_rul'].values
rul_ground_truth_capped = np.clip(rul_ground_truth, 0, RUL_CAP)

df_test[active_sensors] = scaler.transform(df_test[active_sensors])

y_pred = []
test_engines = df_test['engine_id'].unique()

for eid in test_engines:
    eng_df = df_test[df_test['engine_id'] == eid]
    if len(eng_df) >= sequence_length:
        seq = eng_df[active_sensors].tail(sequence_length).values
    else:
        # Pad with initial cycle if shorter than sequence_length
        pad_len = sequence_length - len(eng_df)
        pad = np.repeat(eng_df[active_sensors].iloc[0:1].values, pad_len, axis=0)
        seq = np.vstack([pad, eng_df[active_sensors].values])
    
    seq = seq.reshape(1, sequence_length, len(active_sensors))
    pred_rul = float(model.predict(seq, verbose=0)[0][0])
    y_pred.append(max(0.0, pred_rul))

y_pred = np.array(y_pred)

# Metrics
rmse = float(np.sqrt(mean_squared_error(rul_ground_truth_capped, y_pred)))
mae  = float(mean_absolute_error(rul_ground_truth_capped, y_pred))
r2   = float(r2_score(rul_ground_truth_capped, y_pred))

# NASA Asymmetric Scoring Function
# d < 0 (late prediction, dangerous) -> exp(-d/10) - 1
# d >= 0 (early prediction, safe)   -> exp(d/13) - 1
diff = y_pred - rul_ground_truth_capped
nasa_score = float(np.sum(np.where(diff < 0, np.exp(-diff / 10.0) - 1.0, np.exp(diff / 13.0) - 1.0)))

metrics = {
    "dataset": "NASA C-MAPSS FD001",
    "test_engines": int(len(test_engines)),
    "rmse": round(rmse, 2),
    "mae": round(mae, 2),
    "r2_score": round(r2, 4),
    "nasa_score": round(nasa_score, 2),
    "rul_cap": RUL_CAP,
    "sample_predictions": [
        {"engine_id": int(i + 1), "actual_rul": int(rul_ground_truth[i]), "predicted_rul": round(float(y_pred[i]), 1)}
        for i in range(min(20, len(y_pred)))
    ]
}

with open(BASE_DIR / "model_metrics.json", "w") as f:
    json.dump(metrics, f, indent=2)

print(f"🎯 Evaluation Complete:")
print(f"   • Test RMSE: {rmse:.2f} cycles")
print(f"   • Test MAE : {mae:.2f} cycles")
print(f"   • Test R²  : {r2:.4f}")
print(f"   • NASA Asymmetric Score: {nasa_score:.2f}")
print("📊 Metrics exported to 'model_metrics.json'.")
