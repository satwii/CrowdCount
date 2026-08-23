import streamlit as st
import pandas as pd
import numpy as np
import io
import subprocess
import joblib
import time
from pyspark.sql import SparkSession
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from statsmodels.tsa.arima.model import ARIMAResults
from PIL import Image

# --- MUST BE FIRST ---
st.set_page_config(page_title="CrowdPulse AI", layout="wide")

# --- 1. RESOURCE LOADING ---
@st.cache_resource
def load_assets():
    # Spark Config: Use 'namenode' if inside Docker, 'localhost' if outside
    # We use 'in-memory' catalog to avoid Hive Metastore issues
    spark = (SparkSession.builder
            .appName("CrowdPulse_Dashboard")
            .config("spark.hadoop.fs.defaultFS", "hdfs://localhost:9000")
            .config("spark.sql.catalogImplementation", "in-memory")
            .config("spark.hadoop.dfs.client.use.datanode.hostname", "false")
            .getOrCreate())

    # Load TSA Assets
    arimax = ARIMAResults.load("arimax_model.pkl")
    scaler = joblib.load("residual_scaler.pkl")
    
    # Manual LSTM Build to solve the 'time_major' and 'Sequential' errors
    lstm = Sequential([
        LSTM(64, activation='tanh', input_shape=(5, 1), return_sequences=True),
        Dropout(0.2),
        LSTM(32, activation='tanh'),
        Dense(1)
    ])
    lstm.build(input_shape=(None, 5, 1))
    
    # Inject Weights via Numpy Bridge
    weights_np = joblib.load("lstm_weights_numpy.pkl")
    lstm.set_weights(weights_np)
    
    return spark, arimax, lstm, scaler

spark, arimax_model, lstm_model, residual_scaler = load_assets()

# --- 2. PREDICTION LOGIC ---
def process_dashboard():
    try:
        # Direct HDFS Read (The Gold Layer Path)
        gold_path = "hdfs://localhost:9000/user/crowd_project/gold_pred"
        df_spark = spark.read.parquet(gold_path)
        full_df = df_spark.toPandas()
        
        full_df['ingest_timestamp'] = pd.to_datetime(full_df['ingest_timestamp'])
        full_df = full_df.sort_values('ingest_timestamp').reset_index(drop=True)
        
        # Feature Engineering for ARIMAX
        full_df['Lag_1'] = full_df['predicted_count'].shift(1)
        full_df['Moving_Avg_5'] = full_df['predicted_count'].rolling(window=5).mean()
        full_df['Volatility'] = full_df['predicted_count'].diff().abs()
        full_df = full_df.fillna(0)

        # 1. Linear Forecast (ARIMAX)
        last_exog = full_df[['Lag_1', 'Moving_Avg_5', 'Volatility']].tail(1).values
        future_exog = np.repeat(last_exog, 3, axis=0)
        linear_forecast = arimax_model.forecast(steps=3, exog=future_exog)

        # 2. Non-Linear Correction (LSTM)
        recent_history = full_df['predicted_count'].tail(5).values
        scaled_input = residual_scaler.transform(recent_history.reshape(-1, 1)).reshape(1, 5, 1)
        correction = lstm_model.predict(scaled_input, verbose=0).flatten()[0]
        
        # 3. Hybrid Result
        predictions = linear_forecast + correction
        return full_df, predictions

    except Exception as e:
        st.warning(f"Waiting for HDFS Data Stream... (Error: {e})")
        return None

# --- 3. UI DISPLAY ---
st.title("CrowdPulse: Hybrid TSA Forecasting")

result = process_dashboard()

if result is not None:
    data, pred_steps = result
    latest = data.iloc[-1]
    
    col1, col2 = st.columns([1.5, 1])
    
    with col1:
        st.subheader(f"Live Stream: {latest['filename']}")
        try:
            # Fetch raw image from Dockerized HDFS
            cmd = ["docker", "exec", "namenode", "hdfs", "dfs", "-cat", f"/user/crowd_project/raw_data/{latest['filename']}"]
            img_bytes = subprocess.check_output(cmd)
            st.image(Image.open(io.BytesIO(img_bytes)), use_container_width=True)
        except:
            st.info("Syncing visual frame from HDFS...")

    with col2:
        st.metric("Current Crowd", f"{latest['predicted_count']:.0f}")
        st.write("---")
        st.subheader("Predictive Horizon (T+3)")
        p1, p2, p3 = st.columns(3)
        # Handle indexing correctly for metrics
        preds = pred_steps.values if hasattr(pred_steps, 'values') else pred_steps
        p1.metric("Next", f"{preds[0]:.0f}")
        p2.metric("+2 Steps", f"{preds[1]:.0f}")
        p3.metric("+3 Steps", f"{preds[2]:.0f}")

    st.subheader("Historical Ingestion Trend")
    st.line_chart(data.set_index('ingest_timestamp')['predicted_count'])
    
    time.sleep(5)
    st.rerun()
else:
    time.sleep(5)
    st.rerun()