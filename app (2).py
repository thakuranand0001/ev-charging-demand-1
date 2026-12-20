"""
EV Charging Demand Prediction - Streamlit App
Model: LSTM + Attention
Target: energy_demand_kwh

Run:
    pip install -r requirements.txt
    streamlit run app.py

Upload ev_charging_demand_prediction_dataset.csv in the app.
"""

import io
import os
import tempfile

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

import tensorflow as tf
from tensorflow.keras import layers, models


# --------------------------------------------------
# Page configuration
# --------------------------------------------------
st.set_page_config(
    page_title="EV Charging Demand Prediction",
    page_icon="⚡",
    layout="wide"
)

st.title("⚡ EV Charging Demand Prediction")
st.caption("LSTM + Attention | Predict next-hour electricity demand in kWh")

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

st.sidebar.header("Project settings")
epochs = st.sidebar.slider("Training epochs", min_value=5, max_value=100, value=30, step=5)
batch_size = st.sidebar.selectbox("Batch size", [16, 32, 64], index=1)
st.sidebar.info("The model uses the previous 24 hourly rows to predict the following hour.")


# --------------------------------------------------
# Dataset upload
# --------------------------------------------------
st.subheader("1. Upload dataset")
uploaded_file = st.file_uploader(
    "Upload EV charging demand CSV",
    type=["csv"],
    help="Expected file: ev_charging_demand_prediction_dataset.csv"
)

if uploaded_file is None:
    st.info("Upload your CSV dataset to begin.")
    st.markdown(
        "**Required target column:** `energy_demand_kwh`  \n"
        "**Input columns:** time, calendar, weather, traffic and charger information."
    )
    st.stop()

try:
    df = pd.read_csv(uploaded_file)
except Exception as exc:
    st.error(f"Could not read CSV file: {exc}")
    st.stop()

required_columns = FEATURE_COLUMNS + [TARGET_COLUMN]
missing_columns = [col for col in required_columns if col not in df.columns]

if missing_columns:
    st.error("Missing required columns: " + ", ".join(missing_columns))
    st.stop()

if "timestamp" in df.columns:
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    df = df.sort_values("timestamp")

df = df.dropna(subset=required_columns).reset_index(drop=True)

if len(df) <= LOOKBACK + 10:
    st.error(f"Dataset must contain more than {LOOKBACK + 10} valid rows.")
    st.stop()

st.success("Dataset loaded and validated.")
m1, m2, m3 = st.columns(3)
m1.metric("Rows", f"{len(df):,}")
m2.metric("Input features", len(FEATURE_COLUMNS))
m3.metric("Prediction target", TARGET_COLUMN)

with st.expander("Preview dataset"):
    st.dataframe(df.head(20), use_container_width=True)

with st.expander("Column information"):
    descriptions = {
        "timestamp": "Date and time of the observation",
        "hour": "Hour of the day",
        "day_of_week": "Day number (Monday=0)",
        "month": "Month number",
        "is_weekend": "Weekend indicator",
        "is_holiday": "Holiday indicator",
        "temperature_c": "Temperature in Celsius",
        "humidity_pct": "Relative humidity percentage",
        "traffic_index": "Traffic indicator",
        "ev_charging_sessions": "Number of charging sessions",
        "total_chargers": "Total chargers at the station",
        "available_chargers": "Available chargers",
        "energy_demand_kwh": "Electricity demand in kWh (target)",
    }
    info_df = pd.DataFrame({
        "Column": df.columns,
        "Description": [descriptions.get(c, "Additional dataset column") for c in df.columns],
        "Data type": [str(df[c].dtype) for c in df.columns],
        "Missing values": [int(df[c].isna().sum()) for c in df.columns],
    })
    st.dataframe(info_df, use_container_width=True)


# --------------------------------------------------
# Exploratory data analysis
# --------------------------------------------------
st.subheader("2. Explore the data")
tab1, tab2, tab3 = st.tabs(["Demand trend", "Demand distribution", "Feature correlation"])

with tab1:
    fig, ax = plt.subplots(figsize=(12, 4))
    x_axis = df["timestamp"] if "timestamp" in df.columns else np.arange(len(df))
    ax.plot(x_axis, df[TARGET_COLUMN], linewidth=0.8)
    ax.set_title("Hourly EV Charging Energy Demand")
    ax.set_xlabel("Time")
    ax.set_ylabel("Energy demand (kWh)")
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

with tab2:
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.hist(df[TARGET_COLUMN], bins=40)
    ax.set_title("Distribution of EV Energy Demand")
    ax.set_xlabel("Energy demand (kWh)")
    ax.set_ylabel("Frequency")
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

with tab3:
    corr = df[FEATURE_COLUMNS + [TARGET_COLUMN]].corr(numeric_only=True)[TARGET_COLUMN]
    st.dataframe(
        corr.sort_values(ascending=False).rename("Correlation with demand").to_frame(),
        use_container_width=True
    )
    fig, ax = plt.subplots(figsize=(10, 4))
    corr.drop(TARGET_COLUMN).sort_values().plot(kind="bar", ax=ax)
    ax.set_title("Feature Correlation with Energy Demand")
    ax.set_ylabel("Correlation")
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


# --------------------------------------------------
# Model training
# --------------------------------------------------
st.subheader("3. Train LSTM + Attention model")
st.write(
    "The dataset is split chronologically: the first 80% is used for training "
    "and the final 20% is used for testing. Scaling is fitted on training data only."
)

if st.button("Train model", type="primary", use_container_width=True):
    with st.spinner("Preparing sequences and training the LSTM + Attention model..."):
        tf.keras.backend.clear_session()
        np.random.seed(42)
        tf.random.set_seed(42)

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
            restore_best_weights=True
        )

        history = model.fit(
            X_train,
            y_train,
            validation_split=0.15,
            epochs=epochs,
            batch_size=batch_size,
            callbacks=[early_stopping],
            shuffle=False,
            verbose=0
        )

        predicted_scaled = model.predict(X_test, verbose=0)
        y_test_actual = y_scaler.inverse_transform(y_test.reshape(-1, 1)).ravel()
        predicted_actual = y_scaler.inverse_transform(predicted_scaled).ravel()

        mae = mean_absolute_error(y_test_actual, predicted_actual)
        rmse = np.sqrt(mean_squared_error(y_test_actual, predicted_actual))
        r2 = r2_score(y_test_actual, predicted_actual)

        next_input = x_scaled[-LOOKBACK:, :].reshape(1, LOOKBACK, len(FEATURE_COLUMNS))
        next_scaled = model.predict(next_input, verbose=0)
        next_demand = float(y_scaler.inverse_transform(next_scaled)[0, 0])

        # Store fitted artifacts so the app can display results after reruns.
        st.session_state["ev_model"] = model
        st.session_state["ev_history"] = history.history
        st.session_state["ev_metrics"] = {"MAE": mae, "RMSE": rmse, "R2": r2}
        st.session_state["ev_actual"] = y_test_actual
        st.session_state["ev_predicted"] = predicted_actual
        st.session_state["ev_next_demand"] = next_demand
        st.session_state["ev_x_scaler"] = x_scaler
        st.session_state["ev_y_scaler"] = y_scaler
        st.session_state["ev_feature_columns"] = FEATURE_COLUMNS
        st.session_state["ev_x_scaled"] = x_scaled

    st.success("Model training completed!")


# --------------------------------------------------
# Display training results
# --------------------------------------------------
if "ev_model" in st.session_state:
    st.subheader("4. Model performance")
    metrics = st.session_state["ev_metrics"]
    c1, c2, c3 = st.columns(3)
    c1.metric("MAE", f'{metrics["MAE"]:.2f} kWh')
    c2.metric("RMSE", f'{metrics["RMSE"]:.2f} kWh')
    c3.metric("R² score", f'{metrics["R2"]:.4f}')

    st.subheader("5. Training and validation loss")
    history = st.session_state["ev_history"]
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(history["loss"], label="Training loss")
    ax.plot(history["val_loss"], label="Validation loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("MSE loss")
    ax.set_title("Model Loss")
    ax.legend()
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    st.subheader("6. Actual vs predicted demand")
    actual = st.session_state["ev_actual"]
    predicted = st.session_state["ev_predicted"]
    plot_count = min(200, len(actual))

    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(actual[:plot_count], label="Actual demand")
    ax.plot(predicted[:plot_count], label="Predicted demand")
    ax.set_xlabel("Test hour")
    ax.set_ylabel("Energy demand (kWh)")
    ax.set_title("Actual vs Predicted EV Charging Demand")
    ax.legend()
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    st.subheader("7. Next-hour demand prediction")
    st.metric(
        "Predicted next-hour energy demand",
        f'{st.session_state["ev_next_demand"]:.2f} kWh'
    )
    st.caption(
        "This prediction uses the last 24 rows of available feature data. "
        "It is a demonstration forecast; future weather and traffic inputs are not independently forecast."
    )

    results_df = pd.DataFrame({
        "actual_energy_demand_kwh": actual,
        "predicted_energy_demand_kwh": predicted
    })
    st.download_button(
        "Download prediction results CSV",
        data=results_df.to_csv(index=False).encode("utf-8"),
        file_name="ev_charging_prediction_results.csv",
        mime="text/csv"
    )

    # Save model to a temporary file to create a downloadable Keras model.
    model = st.session_state["ev_model"]
    with tempfile.NamedTemporaryFile(suffix=".keras", delete=False) as tmp:
        model_path = tmp.name
    try:
        model.save(model_path)
        with open(model_path, "rb") as model_file:
            model_bytes = model_file.read()
        st.download_button(
            "Download trained model (.keras)",
            data=model_bytes,
            file_name="ev_charging_lstm_attention.keras",
            mime="application/octet-stream"
        )
    finally:
        if os.path.exists(model_path):
            os.remove(model_path)

st.divider()
st.caption(
    "Note: The provided practice dataset is synthetic. Model scores are for learning "
    "and do not establish real-world EV charging performance."
)
