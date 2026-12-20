import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

import tensorflow as tf
from tensorflow.keras import layers, models

# Set random seeds for reproducibility
np.random.seed(42)
tf.random.set_seed(42)

# --------------------------------------------------
# 1. Configuration & Dataset Loading
# --------------------------------------------------
CSV_PATH = "ev_charging_demand_prediction_dataset.csv"

FEATURE_COLUMNS = [
    "hour",
    "day_of_week",
    "month",
    "is_weekend",
    "is_holiday",
    "temperature_c",
    "humidity_pct",
    "traffic_index",
    "ev_charging_sessions",
    "total_chargers",
    "available_chargers",
]
TARGET_COLUMN = "energy_demand_kwh"
LOOKBACK = 24
EPOCHS = 30
BATCH_SIZE = 32

if os.path.exists(CSV_PATH):
    df = pd.read_csv(CSV_PATH)
    print(f"Loaded dataset from '{CSV_PATH}' ({len(df):,} rows)")
else:
    print(f"'{CSV_PATH}' not found. Generating synthetic dataset for demonstration...")
    rng = np.random.default_rng(42)
    n_rows = 2000
    timestamps = pd.date_range("2025-01-01", periods=n_rows, freq="h")
    hour = timestamps.hour
    day_of_week = timestamps.dayofweek
    month = timestamps.month
    is_weekend = (day_of_week >= 5).astype(int)
    is_holiday = rng.choice([0, 1], size=n_rows, p=[0.97, 0.03])
    temperature_c = 22 + 8 * np.sin(2 * np.pi * hour / 24) + rng.normal(0, 2, n_rows)
    humidity_pct = np.clip(55 - 10 * np.sin(2 * np.pi * hour / 24) + rng.normal(0, 5, n_rows), 20, 95)
    traffic_index = np.clip(
        50 + 30 * np.sin(2 * np.pi * (hour - 8) / 24) - 10 * is_weekend + rng.normal(0, 5, n_rows), 10, 100
    )
    total_chargers = np.full(n_rows, 20)
    ev_charging_sessions = np.clip(
        np.round(traffic_index / 6 + rng.normal(0, 1.5, n_rows)), 0, total_chargers
    ).astype(int)
    available_chargers = total_chargers - ev_charging_sessions
    energy_demand_kwh = np.clip(
        ev_charging_sessions * 14.5 + 0.4 * traffic_index + 0.3 * np.abs(temperature_c - 20) + rng.normal(0, 8, n_rows),
        0,
        None,
    )
    df = pd.DataFrame({
        "timestamp": timestamps,
        "hour": hour,
        "day_of_week": day_of_week,
        "month": month,
        "is_weekend": is_weekend,
        "is_holiday": is_holiday,
        "temperature_c": np.round(temperature_c, 2),
        "humidity_pct": np.round(humidity_pct, 2),
        "traffic_index": np.round(traffic_index, 2),
        "ev_charging_sessions": ev_charging_sessions,
        "total_chargers": total_chargers,
        "available_chargers": available_chargers,
        "energy_demand_kwh": np.round(energy_demand_kwh, 2),
    })

required_columns = FEATURE_COLUMNS + [TARGET_COLUMN]
missing_columns = [col for col in required_columns if col not in df.columns]
if missing_columns:
    raise ValueError(f"Missing required columns: {missing_columns}")

if "timestamp" in df.columns:
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    df = df.sort_values("timestamp")

df = df.dropna(subset=required_columns).reset_index(drop=True)

# --------------------------------------------------
# 2. Exploratory Data Analysis (EDA)
# --------------------------------------------------
fig, ax = plt.subplots(figsize=(12, 4))
x_axis = df["timestamp"] if "timestamp" in df.columns else np.arange(len(df))
ax.plot(x_axis, df[TARGET_COLUMN], linewidth=0.8)
ax.set_title("Hourly EV Charging Energy Demand")
ax.set_xlabel("Time")
ax.set_ylabel("Energy demand (kWh)")
fig.tight_layout()
plt.show()

# --------------------------------------------------
# 3. Chronological Split, Scaling & Sequences
# --------------------------------------------------
x_values = df[FEATURE_COLUMNS].astype("float32").to_numpy()
y_values = df[[TARGET_COLUMN]].astype("float32").to_numpy()

split_index = int(len(df) * 0.80)
x_scaler = MinMaxScaler()
y_scaler = MinMaxScaler()

x_scaler.fit(x_values[:split_index])
y_scaler.fit(y_values[:split_index])

x_scaled = x_scaler.transform(x_values)
y_scaled = y_scaler.transform(y_values)

X_sequences, y_sequences, target_indices = [], [], []
for i in range(LOOKBACK, len(df)):
    X_sequences.append(x_scaled[i - LOOKBACK:i, :])
    y_sequences.append(y_scaled[i, 0])
    target_indices.append(i)

X_sequences = np.asarray(X_sequences, dtype="float32")
y_sequences = np.asarray(y_sequences, dtype="float32")
target_indices = np.asarray(target_indices)

train_mask = target_indices < split_index
test_mask = target_indices >= split_index

X_train, y_train = X_sequences[train_mask], y_sequences[train_mask]
X_test, y_test = X_sequences[test_mask], y_sequences[test_mask]

# --------------------------------------------------
# 4. Build & Train LSTM + Attention Model
# --------------------------------------------------
tf.keras.backend.clear_session()

inputs = layers.Input(shape=(LOOKBACK, len(FEATURE_COLUMNS)))
x = layers.LSTM(64, return_sequences=True)(inputs)
x = layers.Dropout(0.2)(x)
attention = layers.Attention()([x, x])
x = layers.GlobalAveragePooling1D()(attention)
x = layers.Dense(32, activation="relu")(x)
x = layers.Dropout(0.2)(x)
outputs = layers.Dense(1)(x)

model = models.Model(inputs, outputs)
model.compile(optimizer="adam", loss="mse", metrics=["mae"])

early_stopping = tf.keras.callbacks.EarlyStopping(
    monitor="val_loss",
    patience=5,
    restore_best_weights=True,
)

history = model.fit(
    X_train,
    y_train,
    validation_split=0.15,
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    callbacks=[early_stopping],
    shuffle=False,
    verbose=1,
)

# --------------------------------------------------
# 5. Evaluate & Predict Next-Hour Demand
# --------------------------------------------------
predicted_scaled = model.predict(X_test, verbose=0)
y_test_actual = y_scaler.inverse_transform(y_test.reshape(-1, 1)).ravel()
predicted_actual = y_scaler.inverse_transform(predicted_scaled).ravel()

mae = mean_absolute_error(y_test_actual, predicted_actual)
rmse = np.sqrt(mean_squared_error(y_test_actual, predicted_actual))
r2 = r2_score(y_test_actual, predicted_actual)

print(f"\nMAE:      {mae:.2f} kWh")
print(f"RMSE:     {rmse:.2f} kWh")
print(f"R² Score: {r2:.4f}")

# Plot Actual vs Predicted
plot_count = min(200, len(y_test_actual))
fig, ax = plt.subplots(figsize=(12, 4))
ax.plot(y_test_actual[:plot_count], label="Actual demand")
ax.plot(predicted_actual[:plot_count], label="Predicted demand")
ax.set_xlabel("Test hour")
ax.set_ylabel("Energy demand (kWh)")
ax.set_title("Actual vs Predicted EV Charging Demand")
ax.legend()
fig.tight_layout()
plt.show()

# Next-hour forecast
next_input = x_scaled[-LOOKBACK:, :].reshape(1, LOOKBACK, len(FEATURE_COLUMNS))
next_scaled = model.predict(next_input, verbose=0)
next_demand = float(y_scaler.inverse_transform(next_scaled)[0, 0])
print(f"Predicted next-hour energy demand: {next_demand:.2f} kWh")

# Save results & model
pd.DataFrame({
    "actual_energy_demand_kwh": y_test_actual,
    "predicted_energy_demand_kwh": predicted_actual,
}).to_csv("ev_charging_prediction_results.csv", index=False)
model.save("ev_charging_lstm_attention.keras")
