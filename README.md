# 📈 Hybrid Deep Learning Stock Price Forecasting System

> A sophisticated time-series forecasting platform that combines **Autoencoder-based feature extraction** with **LSTM / GRU / Transformer sequence models** to predict future stock prices — all wrapped in an interactive Streamlit web application.

---

## 📌 Table of Contents

1. [Purpose of the System](#-purpose-of-the-system)
2. [High-Level Functionality](#-high-level-functionality)
3. [System Flow Overview](#-system-flow-overview)
4. [System Architecture](#-system-architecture)
5. [Module Breakdown](#-module-breakdown)
6. [Technical Indicators Used](#-technical-indicators-used)
7. [Getting Started](#-getting-started)
8. [Configuration & Hyperparameters](#-configuration--hyperparameters)
9. [Model Evaluation Metrics](#-model-evaluation-metrics)
10. [Project Structure](#-project-structure)

---

## 🎯 Purpose of the System

Financial time-series data (stock prices) is inherently noisy, non-stationary, and highly correlated across multiple features. Traditional forecasting models struggle because:

- Raw OHLCV data contains significant noise that masks true price signals.
- Technical indicators (RSI, MACD, Bollinger Bands, etc.) are highly correlated, leading to **multicollinearity**.
- Simple models cannot capture the complex **non-linear temporal dependencies** present in stock price dynamics.

This system addresses these challenges through a **two-stage hybrid deep learning approach**:

1. **Stage 1 — Feature Compression (Autoencoder):** Learns a compact, noise-reduced latent representation from high-dimensional feature vectors.
2. **Stage 2 — Temporal Forecasting (LSTM / GRU / Transformer):** Learns sequential patterns from the clean latent representations to predict future prices.

The result is a system that is more robust to noise, less prone to overfitting, and more interpretable than training sequence models directly on raw features.

---

## ⚙️ High-Level Functionality

| Feature | Description |
|---|---|
| **CSV Upload** | Upload any stock dataset with numeric columns (e.g. Open, Close, Volume) |
| **Autoencoder Selection** | Choose 2–4 autoencoder types for comparison (Base, Denoising, Variational, Stacked) |
| **Forecaster Selection** | Choose from LSTM, GRU, and Transformer sequence models |
| **Hyperparameter Control** | Configure window size, forecast horizon, epochs, batch size, and learning rate via sidebar |
| **Technical Indicator Generation** | Automatically computes SMA, RSI, MACD, Bollinger Bands, rolling stats, and lag features |
| **Comparative Evaluation** | Trains all selected model combinations and compares them side-by-side |
| **Future Forecast** | Predicts the next N days ahead for each model combination |
| **Model Recommendation** | Automatically identifies and recommends the best-performing model by lowest MAPE |
| **Experiment Logging** | All experiments are logged with parameters and metrics for reproducibility |
| **Animated Training UI** | Live progress bar, animated timer (elapsed + ETA), and rotating educational tips during training |

---

## 🔄 System Flow Overview

```
┌─────────────────────────────────────────────────────────────────────┐
│                         USER UPLOADS CSV                           │
└───────────────────────────────┬─────────────────────────────────────┘
                                │
                                ▼
┌─────────────────────────────────────────────────────────────────────┐
│                    1. DATA LOADING & CLEANING                       │
│  • Load CSV → Parse dates → Handle missing values → Remove outliers│
└───────────────────────────────┬─────────────────────────────────────┘
                                │
                                ▼
┌─────────────────────────────────────────────────────────────────────┐
│                    2. FEATURE ENGINEERING                           │
│  • Compute SMA (14, 50), RSI (14), MACD, Bollinger Bands           │
│  • Rolling returns, rolling std, lag features (t-1, t-2, t-3)      │
│  • All original numeric columns included automatically              │
└───────────────────────────────┬─────────────────────────────────────┘
                                │
                                ▼
┌─────────────────────────────────────────────────────────────────────┐
│                    3. SCALING                                       │
│  • MinMax normalization applied to all features                    │
│  • Scaler fit on training data only (no data leakage)             │
└───────────────────────────────┬─────────────────────────────────────┘
                                │
                                ▼
┌─────────────────────────────────────────────────────────────────────┐
│                    4. TRAIN / TEST SPLIT                            │
│  • Temporal split: last 1 calendar month reserved for testing       │
│  • Sliding window sequences constructed (window_size × features)   │
└───────────────────────────────┬─────────────────────────────────────┘
                                │
                                ▼
┌─────────────────────────────────────────────────────────────────────┐
│                    5. HYBRID MODEL TRAINING                         │
│  For each (Autoencoder × Forecaster) combination:                  │
│  ┌──────────────┐    ┌───────────────────┐    ┌─────────────────┐  │
│  │  Autoencoder │───▶│   Latent Vectors  │───▶│  Seq Forecaster │  │
│  │  (Encoder)   │    │ (compressed reprs)│    │  LSTM/GRU/Xfmr  │  │
│  └──────────────┘    └───────────────────┘    └────────┬────────┘  │
│                                                         │           │
│                                               ┌─────────▼────────┐ │
│                                               │   Price Pred.    │ │
│                                               └──────────────────┘ │
└───────────────────────────────┬─────────────────────────────────────┘
                                │
                                ▼
┌─────────────────────────────────────────────────────────────────────┐
│                    6. EVALUATION & COMPARISON                       │
│  • RMSE, MAE, MAPE, R² computed for each model                     │
│  • Side-by-side comparison tables and line charts                  │
│  • Best model recommended automatically                            │
└───────────────────────────────┬─────────────────────────────────────┘
                                │
                                ▼
┌─────────────────────────────────────────────────────────────────────┐
│                    7. FUTURE PRICE FORECAST                         │
│  • Last window of data passed through best models                  │
│  • Predicted price N days ahead with trend direction               │
└─────────────────────────────────────────────────────────────────────┘
```

---

## 🏗️ System Architecture

### Overview

The core architectural insight is the **decoupling of spatial feature compression from temporal sequence learning**:

```
Input Window (seq_len × num_features)
        │
        ▼  [Flatten each timestep]
┌───────────────────────────────┐
│        AUTOENCODER            │
│   Encoder: FC(input→64→32→z) │  ← Compresses raw features into
│   Latent z: (latent_dim,)    │    a dense, noise-filtered vector
└───────────────┬───────────────┘
                │ (latent_dim per timestep)
                ▼  [Reshape back to sequence]
┌───────────────────────────────┐
│      SEQUENCE FORECASTER      │
│  LSTM / GRU / Transformer     │  ← Learns temporal patterns
│  Input: (seq_len, latent_dim) │    from clean latent features
│  Output: scalar price pred.   │
└───────────────┬───────────────┘
                │
                ▼
         Predicted Price
```

### Autoencoder Variants

| Variant | Key Mechanism | Best For |
|---|---|---|
| **Base AE** | Standard reconstruction (Encoder → Decoder) | Clean, low-noise datasets |
| **Denoising AE (DAE)** | Adds Gaussian noise before encoding; learns to reconstruct clean input | Noisy / volatile stocks |
| **Variational AE (VAE)** | Encodes to probabilistic distribution (μ, σ); reparameterization trick | Generalization, uncertainty-aware features |
| **Stacked AE (SAE)** | Multiple encoder layers with progressive compression | High-dimensional, complex datasets |

### Sequence Forecaster Variants

| Variant | Key Mechanism | Strength |
|---|---|---|
| **LSTM** | Long Short-Term Memory cells with input/forget/output gates | Long-term trend capture |
| **GRU** | Gated Recurrent Unit (simplified LSTM) | Faster training, similar accuracy |
| **Transformer** | Multi-head self-attention over the full sequence | Captures global dependencies across all timesteps |

### Hybrid Combinations

Every selected autoencoder is paired with every selected forecaster, resulting in up to **4 × 3 = 12 model combinations** trained and compared simultaneously.

---

## 📦 Module Breakdown

```
stock_forecasting_project/
│
├── streamlit_app/
│   └── app.py                    # Main Streamlit UI — orchestrates the entire pipeline
│
├── preprocessing/
│   ├── data_loader.py            # CSV ingestion, date parsing, index setup
│   ├── cleaner.py                # Missing value handling, outlier removal, data validation
│   └── scaler.py                 # MinMax / Standard scaling with inverse transform support
│
├── feature_engineering/
│   └── technical_indicators.py   # Computes SMA, RSI, MACD, Bollinger Bands, lag features
│
├── autoencoders/
│   ├── base_ae.py                # Standard feed-forward autoencoder
│   ├── denoising_ae.py           # Autoencoder with Gaussian noise injection
│   ├── variational_ae.py         # VAE with reparameterization and KL divergence loss
│   └── stacked_ae.py             # Multi-layer deep autoencoder
│
├── forecasting_models/
│   ├── lstm_gru.py               # LSTM and GRU forecaster heads
│   ├── transformer.py            # Transformer with positional encoding
│   └── hybrid_model.py           # Glue: routes (Autoencoder + Forecaster) end-to-end
│
├── training/
│   ├── dataset.py                # PyTorch Dataset: sliding window sequence construction
│   ├── trainer.py                # Training loop, early stopping, loss tracking
│   └── experiment_manager.py     # Logs experiment params + metrics for reproducibility
│
├── evaluation/
│   └── metrics.py                # RMSE, MAE, MAPE, R² computation
│
├── visualization/
│   └── plots.py                  # Loss curves, actual vs predicted, future forecast chart
│
├── utils/
│   └── logger.py                 # Centralized logging configuration
│
└── requirements.txt              # Python dependencies
```

---

## 📊 Technical Indicators Used

The system automatically computes the following features from your uploaded data:

| Indicator | Description |
|---|---|
| **SMA (14, 50)** | Simple Moving Averages — trend direction and momentum |
| **RSI (14)** | Relative Strength Index — overbought / oversold signals |
| **MACD** | Moving Average Convergence Divergence — momentum shifts |
| **Bollinger Bands** | Upper/lower bands — volatility and breakout detection |
| **Rolling Return** | Percentage change — short-term price velocity |
| **Rolling Std (20)** | 20-day rolling standard deviation — volatility measure |
| **Lag Features (1, 2, 3)** | Autoregressive features — past values as predictors |

All original numeric columns from your CSV are also retained as features.

---

## 🚀 Getting Started

### Prerequisites

- Python 3.9+ installed
- Git (optional)

### Installation

```bash
# 1. Navigate to project directory
cd stock_forecasting_project

# 2. Create a fresh virtual environment
python -m venv venv

# 3. Activate it (Windows)
.\venv\Scripts\activate.bat

# 4. Install dependencies
pip install -r requirements.txt

# 5. Run the app
.\venv\Scripts\python.exe -m streamlit run streamlit_app/app.py
```

### Input Data Format

Upload a **CSV file** with:
- A **date/time column** (any standard date format)
- At least **2 numeric columns** (e.g. Close Price, Open Price, Volume)

Example:
```
Date,Open,High,Low,Close,Volume
2021-01-01,1450.0,1480.0,1440.0,1470.0,1200000
2021-01-02,1470.0,1510.0,1460.0,1500.0,1350000
...
```

---

## 🎛️ Configuration & Hyperparameters

| Parameter | Default | Description |
|---|---|---|
| **Autoencoder Type(s)** | Base, Denoising | 2–4 autoencoder variants to compare |
| **Forecaster Type(s)** | LSTM, GRU, Transformer | Sequence models to pair with autoencoders |
| **Latent Dimension** | 16 | Size of the compressed feature vector |
| **Sequence Window Size** | 20 days | Number of past days used as input per prediction |
| **Forecast Horizon** | 1 day | How many days ahead to predict |
| **Epochs** | 30 | Maximum training iterations per model |
| **Batch Size** | 64 | Samples processed per gradient update |
| **Learning Rate** | 0.001 | Optimizer step size |

> **Tip:** For faster training, keep epochs at 30 and batch size at 64. For higher accuracy on larger datasets, you may increase epochs to 80–100.

---

## 📏 Model Evaluation Metrics

| Metric | Full Name | Lower is Better |
|---|---|---|
| **RMSE** | Root Mean Squared Error | ✅ |
| **MAE** | Mean Absolute Error | ✅ |
| **MAPE** | Mean Absolute Percentage Error | ✅ |
| **R²** | Coefficient of Determination | ❌ (higher is better) |

The system automatically selects the **best model by lowest MAPE** and provides a recommendation with a plain-English explanation.

---

## 🧑‍💻 Tech Stack

| Component | Technology |
|---|---|
| **UI / Frontend** | Streamlit |
| **Deep Learning** | PyTorch |
| **Data Processing** | Pandas, NumPy |
| **Technical Indicators** | `ta` (Technical Analysis library) |
| **Visualization** | Matplotlib, Seaborn, Streamlit native charts |
| **Experiment Tracking** | Custom JSON-based experiment manager |

---

*Built with PyTorch · Streamlit · Python 3.11*
