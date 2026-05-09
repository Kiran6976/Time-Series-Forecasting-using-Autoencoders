import streamlit as st
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import sys
import os
import time
import streamlit.components.v1 as components

# Add root project dir to path to find custom modules
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from preprocessing.data_loader import load_stock_data
from preprocessing.cleaner import clean_data
from preprocessing.scaler import FeatureScaler
from feature_engineering.technical_indicators import add_technical_indicators
from autoencoders.base_ae import BaseAutoencoder
from autoencoders.denoising_ae import DenoisingAutoencoder
from autoencoders.variational_ae import VariationalAutoencoder
from autoencoders.stacked_ae import StackedAutoencoder
from forecasting_models.lstm_gru import LSTMForecaster, GRUForecaster
from forecasting_models.transformer import TimeSeriesTransformer
from forecasting_models.hybrid_model import HybridForecastingModel
from training.dataset import TimeSeriesDataset
from training.trainer import ModelTrainer
from training.experiment_manager import ExperimentManager
from evaluation.metrics import calculate_metrics
from visualization.plots import plot_loss_curves, plot_predictions, plot_future_forecast

st.set_page_config(page_title="Stock Price Forecaster", layout="wide")

st.title("📈 Hybrid Deep Learning Stock Price Forecasting System")
st.markdown("""
Build sophisticated time-series forecasting models using Autoencoders for feature extraction 
and LSTMs/Transformers for sequence prediction.
""")

# --- Sidebar Configuration ---
st.sidebar.header("1. Upload Data")
uploaded_file = st.sidebar.file_uploader("Upload Stock Data (CSV)", type="csv")

st.sidebar.header("2. Model Selection")
autoencoder_types = st.sidebar.multiselect("Select Autoencoder(s) (1 to 4)", 
                                         ["Base Autoencoder (AE)", "Denoising Autoencoder (DAE)", "Variational Autoencoder (VAE)", "Stacked Autoencoder (SAE)"],
                                         default=["Base Autoencoder (AE)"],
                                         max_selections=4)
latent_dim = st.sidebar.slider("Latent Dimension", min_value=4, max_value=32, value=16, step=2)

forecaster_types = st.sidebar.multiselect("Select Forecaster(s)", 
                                          ["LSTM", "GRU", "Transformer"],
                                          default=["LSTM", "GRU", "Transformer"])

st.sidebar.header("3. Hyperparameters")
window_size = st.sidebar.slider("Sequence Window Size (Days)", min_value=10, max_value=60, value=20)
forecast_horizon = st.sidebar.slider("Forecast Horizon (Days Ahead)", min_value=1, max_value=14, value=1)
epochs = st.sidebar.slider("Epochs", min_value=10, max_value=200, value=50, step=10)
batch_size = st.sidebar.slider("Batch Size", min_value=16, max_value=128, value=32, step=16)
learning_rate = st.sidebar.selectbox("Learning Rate", [0.01, 0.005, 0.001, 0.0005, 0.0001], index=2)

if uploaded_file is not None:
    # Save temp file
    with open("temp.csv", "wb") as f:
        f.write(uploaded_file.getbuffer())
        
    df_raw = load_stock_data("temp.csv")
    
    st.sidebar.header("4. Column Selection")
    numeric_cols = df_raw.select_dtypes(include=[np.number]).columns.tolist()
    
    if len(numeric_cols) >= 2:
        target_col = st.sidebar.selectbox("Target Column (To Forecast)", numeric_cols, index=len(numeric_cols)-1 if 'Close' not in numeric_cols else numeric_cols.index('Close'))
        feature_col = st.sidebar.selectbox("Additional Feature Column (For extra indicators)", numeric_cols, index=0)
        st.sidebar.info("Notice: The model is now configured to automatically ingest ALL available numeric columns + all generated technical indicators simultaneously for maximum predictive accuracy.")
    else:
        st.warning("Needs at least 2 numerical columns.")
        target_col = numeric_cols[0] if numeric_cols else None
        feature_col = target_col
    # --- Data Processing Pipeline ---
    st.header("Data Processing & EDA")
    if target_col and feature_col:
        with st.spinner("Processing data and generating technical indicators..."):
            st.write("Raw Data Snippet:", df_raw.head())
            
            df_cleaned = clean_data(df_raw)
            df_features = add_technical_indicators(df_cleaned, target_col=target_col, feature_col=feature_col)
            
            # Scaling
            scaler = FeatureScaler(method='minmax')
            df_scaled = scaler.fit_transform(df_features)
            
            st.success(f"Data processed successfully! Total features: {df_scaled.shape[1]}")
            st.write("Engineered Features Snippet:", df_scaled.tail())

        # --- 🥇 Stock Price + Indicators Chart ---
        st.markdown("---")
        st.subheader("🥇 Stock Price & Technical Indicators")

        import matplotlib.pyplot as plt
        import matplotlib.dates as mdates

        sma14_col  = f"{target_col}_SMA_14"
        sma50_col  = f"{target_col}_SMA_50"
        bb_high_col = "BB_High"
        bb_low_col  = "BB_Low"

        # --- Date range filter ---
        chart_min = df_features.index.min().to_pydatetime()
        chart_max = df_features.index.max().to_pydatetime()

        col_l, col_r = st.columns(2)
        with col_l:
            range_start = st.date_input("📅 From", value=chart_min,
                                        min_value=chart_min, max_value=chart_max,
                                        key="chart_from")
        with col_r:
            range_end = st.date_input("📅 To", value=chart_max,
                                      min_value=chart_min, max_value=chart_max,
                                      key="chart_to")

        df_chart = df_features.loc[
            (df_features.index >= pd.Timestamp(range_start)) &
            (df_features.index <= pd.Timestamp(range_end))
        ]

        if df_chart.empty:
            st.warning("No data in the selected date range. Please adjust the filter.")
        else:
            fig, ax = plt.subplots(figsize=(14, 6))
            fig.patch.set_facecolor("#0f0f1a")
            ax.set_facecolor("#0f0f1a")

            # Price line
            ax.plot(df_chart.index, df_chart[target_col],
                    color="#60a5fa", linewidth=1.6, label=f"{target_col} (Price)", zorder=4)

            # SMA-14
            if sma14_col in df_chart.columns:
                ax.plot(df_chart.index, df_chart[sma14_col],
                        color="#f59e0b", linewidth=1.3, linestyle="--", label="SMA 14", zorder=3)

            # SMA-50
            if sma50_col in df_chart.columns:
                ax.plot(df_chart.index, df_chart[sma50_col],
                        color="#a78bfa", linewidth=1.3, linestyle="--", label="SMA 50", zorder=3)

            # Bollinger Bands + shaded region
            if bb_high_col in df_chart.columns and bb_low_col in df_chart.columns:
                ax.plot(df_chart.index, df_chart[bb_high_col],
                        color="#34d399", linewidth=1.0, linestyle=":", label="BB Upper", zorder=2)
                ax.plot(df_chart.index, df_chart[bb_low_col],
                        color="#f87171", linewidth=1.0, linestyle=":", label="BB Lower", zorder=2)
                ax.fill_between(df_chart.index,
                                df_chart[bb_high_col], df_chart[bb_low_col],
                                alpha=0.10, color="#818cf8", label="BB Band")

            # Train/Test split marker (only if in range)
            cutoff_preview = df_features.index.max() - pd.DateOffset(months=1)
            if pd.Timestamp(range_start) <= cutoff_preview <= pd.Timestamp(range_end):
                ax.axvline(x=cutoff_preview, color="#fb923c", linewidth=1.5,
                           linestyle="-.", label="Train / Test Split")

            # Auto-format x-axis dates based on range length
            days_shown = (pd.Timestamp(range_end) - pd.Timestamp(range_start)).days
            if days_shown <= 90:
                ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
                ax.xaxis.set_major_locator(mdates.WeekdayLocator(interval=1))
            elif days_shown <= 365:
                ax.xaxis.set_major_formatter(mdates.DateFormatter("%b '%y"))
                ax.xaxis.set_major_locator(mdates.MonthLocator(interval=1))
            else:
                ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
                ax.xaxis.set_major_locator(mdates.YearLocator())
            plt.setp(ax.xaxis.get_majorticklabels(), rotation=30, ha="right")

            # Dark theme styling
            ax.set_xlabel("Date", color="#94a3b8", fontsize=10)
            ax.set_ylabel(target_col, color="#94a3b8", fontsize=10)
            ax.tick_params(colors="#94a3b8", labelsize=8)
            for spine in ax.spines.values():
                spine.set_edgecolor("#1e293b")
            ax.grid(color="#1e293b", linewidth=0.6, linestyle="--")
            ax.legend(facecolor="#1e293b", edgecolor="#334155",
                      labelcolor="#e2e8f0", fontsize=9, loc="upper left")
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

        st.markdown("---")

        # --- Train/Test Split (Temporal 1-Month Split) ---
        max_date = df_scaled.index.max()
        cutoff_date = max_date - pd.DateOffset(months=1)

        train_data = df_scaled[df_scaled.index < cutoff_date]
        cutoff_idx = len(train_data)
        start_test_idx = max(0, cutoff_idx - window_size)
        test_data = df_scaled.iloc[start_test_idx:]

        train_size = len(train_data)
        test_eval_size = max(0, len(df_scaled) - cutoff_idx - forecast_horizon + 1)

        st.info(f"Training on historical data up to {cutoff_date.strftime('%Y-%m-%d')} ({len(train_data)} samples). "
                f"Testing and comparing models on the last month ({test_eval_size} predictions).")
    
    # Identify target column ('Close' scaled)
    # The scaler preserved feature names
    
    st.header("Training Pipeline")
    if st.button("Train Models"):
        if not forecaster_types:
            st.error("Please select at least one forecaster.")
        elif len(autoencoder_types) < 1:
            st.error("Please select at least one autoencoder.")
        else:
            with st.spinner(f"Training selected combinations..."):
                
                # Create Datasets and Loaders
                train_dataset = TimeSeriesDataset(train_data, target_col=target_col, window_size=window_size, forecast_horizon=forecast_horizon)
                test_dataset = TimeSeriesDataset(test_data, target_col=target_col, window_size=window_size, forecast_horizon=forecast_horizon)
                
                train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
                test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

            
                input_dim = df_scaled.shape[1]
                
                all_histories = {}
                all_test_predictions = {}
                all_future_predictions = {}
                all_metrics = {}
                
                exp_manager = ExperimentManager()

                # --- Animated Loading UI ---
                total_models = len(autoencoder_types) * len(forecaster_types)
                training_tips = [
                    "💡 Autoencoders compress raw data into a compact latent space for better feature extraction.",
                    "💡 LSTMs are great at capturing long-term dependencies in time-series data.",
                    "💡 Transformers use self-attention to weigh every time step differently.",
                    "💡 Denoising Autoencoders learn robust features by reconstructing corrupted inputs.",
                    "💡 Hybrid models combine the strengths of autoencoders and sequence forecasters.",
                    "💡 MAPE measures the average absolute percentage prediction error — lower is better.",
                    "💡 Lower RMSE means the model's predictions are closer to actual stock prices.",
                    "💡 The latent dimension controls how much information the autoencoder compresses.",
                ]

                loading_banner = st.empty()
                progress_bar = st.progress(0)
                progress_text = st.empty()
                timer_container = st.empty()
                tip_display = st.empty()
                completed = 0
                model_times = []  # track seconds each model took
                training_start = time.time()
                training_start_ms = int(time.time() * 1000)

                loading_banner.markdown("""
                <div style="background:linear-gradient(135deg,#0f0c29,#302b63,#24243e);
                            border-radius:16px;padding:2.5rem 2rem;text-align:center;
                            margin:1rem 0;border:1px solid rgba(255,255,255,0.12);">
                    <div style="font-size:2.8rem;margin-bottom:0.6rem;">🧠</div>
                    <h3 style="color:#a78bfa;margin:0 0 0.4rem 0;font-family:monospace;letter-spacing:1px;">
                        Neural Network Training in Progress
                    </h3>
                    <p style="color:#94a3b8;margin:0;font-size:0.9rem;">
                        Sit tight — your models are learning the patterns in your data...
                    </p>
                    <div style="display:flex;justify-content:center;gap:0.7rem;margin-top:1.4rem;">
                        <div style="width:13px;height:13px;border-radius:50%;background:#a78bfa;
                                    animation:bounce 1.2s ease-in-out infinite;"></div>
                        <div style="width:13px;height:13px;border-radius:50%;background:#818cf8;
                                    animation:bounce 1.2s ease-in-out 0.22s infinite;"></div>
                        <div style="width:13px;height:13px;border-radius:50%;background:#6366f1;
                                    animation:bounce 1.2s ease-in-out 0.44s infinite;"></div>
                    </div>
                </div>
                <style>
                @keyframes bounce {
                    0%,100%{transform:translateY(0);opacity:1}
                    50%{transform:translateY(-14px);opacity:0.65}
                }
                </style>
                """, unsafe_allow_html=True)

                tip_display.info(training_tips[0])

                # Initial animated timer render
                with timer_container:
                    components.html(f"""
                    <div style="background:rgba(10,8,30,0.9);border-radius:14px;padding:1rem 2rem;
                                display:flex;gap:3.5rem;align-items:center;font-family:monospace;
                                border:1px solid rgba(167,139,250,0.3);box-sizing:border-box;">
                        <div style="text-align:center;">
                            <div style="color:#6b7280;font-size:0.6rem;text-transform:uppercase;
                                        letter-spacing:2px;margin-bottom:6px;">&#9201; ELAPSED</div>
                            <div style="color:#f8fafc;font-size:2rem;font-weight:bold;
                                        letter-spacing:3px;min-width:70px;" id="elapsed-t">0:00</div>
                        </div>
                        <div style="width:1px;height:44px;background:rgba(255,255,255,0.12);"></div>
                        <div style="text-align:center;">
                            <div style="color:#6b7280;font-size:0.6rem;text-transform:uppercase;
                                        letter-spacing:2px;margin-bottom:6px;">&#127937; ETA</div>
                            <div style="color:#fbbf24;font-size:2rem;font-weight:bold;
                                        letter-spacing:3px;min-width:70px;">--:--</div>
                        </div>
                    </div>
                    <script>
                    const startMs = {training_start_ms};
                    function pad(n){{return String(n).padStart(2,'0');}}
                    function tick(){{
                        const s = Math.floor((Date.now() - startMs) / 1000);
                        const el = document.getElementById('elapsed-t');
                        if(el) el.textContent = Math.floor(s/60) + ':' + pad(s%60);
                    }}
                    tick();
                    setInterval(tick, 1000);
                    </script>
                    """, height=100)

                st.subheader("Training Progress and Individual Predictions")
                
                for a_type in autoencoder_types:
                    for f_type in forecaster_types:
                        model_name = f"{a_type.split(' ')[0]}_{f_type}"
                        st.write(f"#### Training {model_name}...")

                        # Update animated progress
                        pct = int((completed / total_models) * 100)
                        progress_bar.progress(pct)
                        progress_text.markdown(
                            f"<p style='color:#a78bfa;font-family:monospace;'>⚡ Training model "
                            f"<strong>{completed + 1}</strong> of <strong>{total_models}</strong>: "
                            f"<code>{model_name}</code></p>",
                            unsafe_allow_html=True
                        )

                        # Calculate ETA and re-render animated timer
                        if completed > 0:
                            elapsed_py = time.time() - training_start
                            eta_s = (elapsed_py / completed) * (total_models - completed)
                            eta_str = f"{int(eta_s // 60)}:{str(int(eta_s % 60)).zfill(2)}"
                        else:
                            eta_str = "--:--"
                        with timer_container:
                            components.html(f"""
                            <div style="background:rgba(10,8,30,0.9);border-radius:14px;padding:1rem 2rem;
                                        display:flex;gap:3.5rem;align-items:center;font-family:monospace;
                                        border:1px solid rgba(167,139,250,0.3);box-sizing:border-box;">
                                <div style="text-align:center;">
                                    <div style="color:#6b7280;font-size:0.6rem;text-transform:uppercase;
                                                letter-spacing:2px;margin-bottom:6px;">&#9201; ELAPSED</div>
                                    <div style="color:#f8fafc;font-size:2rem;font-weight:bold;
                                                letter-spacing:3px;min-width:70px;" id="elapsed-t">0:00</div>
                                </div>
                                <div style="width:1px;height:44px;background:rgba(255,255,255,0.12);"></div>
                                <div style="text-align:center;">
                                    <div style="color:#6b7280;font-size:0.6rem;text-transform:uppercase;
                                                letter-spacing:2px;margin-bottom:6px;">&#127937; ETA</div>
                                    <div style="color:#fbbf24;font-size:2rem;font-weight:bold;
                                                letter-spacing:3px;min-width:70px;">{eta_str}</div>
                                </div>
                            </div>
                            <script>
                            const startMs = {training_start_ms};
                            function pad(n){{return String(n).padStart(2,'0');}}
                            function tick(){{
                                const s = Math.floor((Date.now() - startMs) / 1000);
                                const el = document.getElementById('elapsed-t');
                                if(el) el.textContent = Math.floor(s/60) + ':' + pad(s%60);
                            }}
                            tick();
                            setInterval(tick, 1000);
                            </script>
                            """, height=100)
                        tip_display.info(training_tips[completed % len(training_tips)])

                        model_start = time.time()
                        
                        # --- Initialize Autoencoder (Fresh instance for each model) ---
                        if "Base" in a_type:
                            ae = BaseAutoencoder(input_dim=input_dim, latent_dim=latent_dim)
                        elif "Denoising" in a_type:
                            ae = DenoisingAutoencoder(input_dim=input_dim, latent_dim=latent_dim, noise_factor=0.1)
                        elif "Variational" in a_type:
                            ae = VariationalAutoencoder(input_dim=input_dim, latent_dim=latent_dim)
                        elif "Stacked" in a_type:
                            ae = StackedAutoencoder(input_dim=input_dim, latent_dim=latent_dim)
                            
                        # --- Initialize Forecaster ---
                        if "LSTM" == f_type:
                            forecaster = LSTMForecaster(input_dim=latent_dim, hidden_dim=64, num_layers=2, output_dim=1, dropout=0.15)
                        elif "GRU" == f_type:
                            forecaster = GRUForecaster(input_dim=latent_dim, hidden_dim=64, num_layers=2, output_dim=1, dropout=0.15)
                        elif "Transformer" == f_type:
                            forecaster = TimeSeriesTransformer(input_dim=latent_dim, d_model=64, nhead=4, num_layers=2, output_dim=1, dropout=0.15)
                            
                        # --- Hybrid Model ---
                        hybrid_model = HybridForecastingModel(autoencoder=ae, forecaster=forecaster)
                        
                        # --- Train ---
                        trainer = ModelTrainer(model=hybrid_model, learning_rate=learning_rate, patience=5)
                        history = trainer.train(train_loader, test_loader, epochs=epochs, save_path=f'hybrid_weights_{model_name}.pth')
                        all_histories[model_name] = history
                        
                        # Get Predictions
                        test_predictions_scaled = trainer.predict(test_loader)
                        
                        # Actuals and dates setup (only once)
                        if 'actuals' not in locals():
                            actuals_scaled = []
                            for _, y in test_loader:
                                actuals_scaled.extend(y.cpu().numpy())
                            actuals_scaled = np.array(actuals_scaled)
                            target_idx = df_scaled.columns.get_loc(target_col)
                            actuals = scaler.inverse_transform_target(actuals_scaled, target_idx)
                            
                            start_test_idx_tmp = max(0, train_size - window_size)
                            start_date_idx_tmp = start_test_idx_tmp + window_size + forecast_horizon - 1
                            end_date_idx_tmp = start_date_idx_tmp + len(actuals)
                            if end_date_idx_tmp <= len(df_features):
                                test_dates = df_features.index[start_date_idx_tmp:end_date_idx_tmp]
                            else:
                                test_dates = None
                            
                        predictions = scaler.inverse_transform_target(test_predictions_scaled, target_idx)
                        all_test_predictions[model_name] = predictions
                        
                        # Individual Actual vs Prediction Logging
                        st.write(f"**{model_name} - Actual vs Predicted Analysis**")
                        model_df = pd.DataFrame({
                            'Actual Price': actuals,
                            f'{model_name} Prediction': predictions,
                            'Difference': actuals - predictions,
                            'Error %': np.abs((actuals - predictions) / actuals) * 100
                        })
                        if test_dates is not None and len(test_dates) == len(actuals):
                            model_df.index = test_dates.strftime('%Y-%m-%d')
                            
                        # Use Streamlit's native interactive chart to guarantee it's based on the dataframe exactly
                        st.line_chart(model_df[['Actual Price', f'{model_name} Prediction']])
                        
                        st.write("Data Table:")
                        st.dataframe(model_df.style.format("{:.3f}"))
                        
                        # Compute Metrics
                        metrics = calculate_metrics(actuals, predictions)
                        all_metrics[model_name] = metrics
                        
                        # Future Forecast
                        last_window_scaled = df_scaled.values[-window_size:]
                        last_window_tensor = torch.tensor(last_window_scaled, dtype=torch.float32).unsqueeze(0)
                        
                        trainer.model.eval()
                        with torch.no_grad():
                            last_window_tensor = last_window_tensor.to(trainer.device)
                            future_pred_scaled = trainer.model(last_window_tensor).cpu().item()
                            
                        future_pred = scaler.inverse_transform_target([future_pred_scaled], target_idx)[0]
                        all_future_predictions[model_name] = [future_pred]
                        
                        # Log Experiment
                        exp_name = f"{model_name}_{forecast_horizon}d"
                        params = {
                            'autoencoder': a_type,
                            'forecaster': f_type,
                            'latent_dim': latent_dim,
                            'window_size': window_size,
                            'forecast_horizon': forecast_horizon,
                            'epochs': epochs,
                            'lr': learning_rate
                        }
                        exp_manager.log_experiment(exp_name, metrics, params)

                        # Advance progress after each model completes
                        model_times.append(time.time() - model_start)
                        completed += 1
                        pct = int((completed / total_models) * 100)
                        progress_bar.progress(pct)
                        progress_text.markdown(
                            f"<p style='color:#22c55e;font-family:monospace;'>✅ Completed "
                            f"<strong>{completed}</strong> of <strong>{total_models}</strong> models</p>",
                            unsafe_allow_html=True
                        )

                        if completed < total_models:
                            elapsed_py = time.time() - training_start
                            eta_s = (elapsed_py / completed) * (total_models - completed)
                            eta_str = f"{int(eta_s // 60)}:{str(int(eta_s % 60)).zfill(2)}"
                            with timer_container:
                                components.html(f"""
                                <div style="background:rgba(10,8,30,0.9);border-radius:14px;padding:1rem 2rem;
                                            display:flex;gap:3.5rem;align-items:center;font-family:monospace;
                                            border:1px solid rgba(167,139,250,0.3);box-sizing:border-box;">
                                    <div style="text-align:center;">
                                        <div style="color:#6b7280;font-size:0.6rem;text-transform:uppercase;
                                                    letter-spacing:2px;margin-bottom:6px;">&#9201; ELAPSED</div>
                                        <div style="color:#f8fafc;font-size:2rem;font-weight:bold;
                                                    letter-spacing:3px;min-width:70px;" id="elapsed-t">0:00</div>
                                    </div>
                                    <div style="width:1px;height:44px;background:rgba(255,255,255,0.12);"></div>
                                    <div style="text-align:center;">
                                        <div style="color:#6b7280;font-size:0.6rem;text-transform:uppercase;
                                                    letter-spacing:2px;margin-bottom:6px;">&#127937; ETA</div>
                                        <div style="color:#fbbf24;font-size:2rem;font-weight:bold;
                                                    letter-spacing:3px;min-width:70px;">{eta_str}</div>
                                    </div>
                                </div>
                                <script>
                                const startMs = {training_start_ms};
                                function pad(n){{return String(n).padStart(2,'0');}}
                                function tick(){{
                                    const s = Math.floor((Date.now() - startMs) / 1000);
                                    const el = document.getElementById('elapsed-t');
                                    if(el) el.textContent = Math.floor(s/60) + ':' + pad(s%60);
                                }}
                                tick();
                                setInterval(tick, 1000);
                                </script>
                                """, height=100)
                            tip_display.info(training_tips[completed % len(training_tips)])
                
                # Clear loading animation
                total_elapsed = time.time() - training_start
                total_elapsed_str = f"{int(total_elapsed // 60)}m {int(total_elapsed % 60)}s"
                loading_banner.empty()
                progress_text.empty()
                progress_bar.empty()
                timer_container.empty()
                tip_display.empty()

                st.success(f"🎉 Training Complete! All {total_models} models trained in **{total_elapsed_str}**.")
                st.balloons()
                
                # --- Shared Evaluation ---
                st.subheader("Test Set Evaluation (All Models)")
                
                # Metrics Table
                metrics_df = pd.DataFrame(all_metrics).T
                st.dataframe(metrics_df)
                
                # Overall comparison
                st.subheader("Comparison Analysis: Actual vs Predicted")
                comp_df = pd.DataFrame()
                if test_dates is not None and len(test_dates) == len(actuals):
                    comp_df.index = test_dates.strftime('%Y-%m-%d')
                
                comp_df['Actual Price'] = actuals
                plot_cols = ['Actual Price']
                for name, preds in all_test_predictions.items():
                    comp_df[f'{name} Prediction'] = preds
                    comp_df[f'{name} Abs Error'] = np.abs(actuals - preds)
                    comp_df[f'{name} % Error'] = np.abs((actuals - preds) / actuals) * 100
                    plot_cols.append(f'{name} Prediction')
                
                st.line_chart(comp_df[plot_cols])
                st.dataframe(comp_df.style.format("{:.3f}"))
                
                # Render the summary error table again so they don't have to scroll
                st.subheader("Summary Error Metrics (Overall)")
                st.dataframe(metrics_df)
                
                st.subheader(f"Future Forecast ({forecast_horizon} Days Ahead)")
                
                last_actual_price = df_features[target_col].iloc[-1]
                last_date = df_features.index[-1]
                future_date = last_date + pd.Timedelta(days=forecast_horizon)
                
                st.write(f"**Last Known {target_col}:** ${last_actual_price:.2f} on {last_date.strftime('%Y-%m-%d')}")
                
                future_comp_data = []
                for f_type, future_pred in all_future_predictions.items():
                    pred_val = future_pred[0]
                    direction = "📈 UP" if pred_val > last_actual_price else "📉 DOWN"
                    diff = pred_val - last_actual_price
                    pct_diff = (diff / last_actual_price) * 100
                    
                    st.write(f"**{f_type} Forecast:** ${pred_val:.2f} on {future_date.strftime('%Y-%m-%d')}   |   Trend: **{direction}** ({diff:+.2f} / {pct_diff:+.2f}%)")
                    
                    row = {
                        'Model': f_type,
                        'Future Prediction': pred_val,
                        'Trend': "UP" if pred_val > last_actual_price else "DOWN",
                        'Diff': diff,
                        '% Diff': pct_diff
                    }
                    if f_type in all_metrics:
                        row.update(all_metrics[f_type])
                    future_comp_data.append(row)
                
                hist_prices = df_features[target_col].iloc[-50:].values
                hist_dates = df_features.index[-50:]
                
                fig_future = plot_future_forecast(hist_dates, hist_prices, [future_date], all_future_predictions)
                st.pyplot(fig_future)
                
                st.subheader("Future Forecast & Error Comparison")
                future_comp_df = pd.DataFrame(future_comp_data)
                future_comp_df.set_index('Model', inplace=True)
                st.dataframe(future_comp_df.style.format(na_rep='N/A'))
                
                st.markdown("---")
                st.subheader("🏆 Model Recommendation")
                
                best_model_name = metrics_df['MAPE'].idxmin()
                best_mape = metrics_df.loc[best_model_name, 'MAPE']
                best_rmse = metrics_df.loc[best_model_name, 'RMSE']
                
                st.success(f"### Best Performing Model: {best_model_name}")
                st.write(f"Based on your dataset and test results, **{best_model_name}** is delivering the most accurate predictions. "
                         f"It has the lowest forecasting error among all tested models (MAPE: {best_mape:.3f}%, RMSE: {best_rmse:.3f}). "
                         "Compared to other models, you should rely more on the target price and future trend direction predicted by this encoder.")
                
                st.sidebar.markdown("---")
                st.sidebar.success("Models logged to experiments!")
            
else:
    st.info("Awaiting CSV dataset upload to begin.")
