import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np

def plot_loss_curves(train_loss: list, val_loss: list):
    """Plots training and validation loss curves."""
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(train_loss, label='Training Loss', color='#1f77b4', linewidth=2)
    ax.plot(val_loss, label='Validation Loss', color='#ff7f0e', linewidth=2)
    ax.set_title('Model Loss Over Epochs', fontsize=14, fontweight='bold')
    ax.set_xlabel('Epochs', fontsize=12)
    ax.set_ylabel('Loss (MSE)', fontsize=12)
    ax.legend()
    ax.grid(True, linestyle='--', alpha=0.6)
    fig.tight_layout()
    return fig

def plot_predictions(y_true: np.ndarray, y_preds_dict: dict, dates=None, title: str = "Actual vs Predicted Prices"):
    """Plots true test set values against predicted values from multiple models."""
    fig, ax = plt.subplots(figsize=(14, 6))
    
    if dates is not None and len(dates) == len(y_true):
        ax.plot(dates, y_true, label='Actual Price', color='#2ca02c', linewidth=2.0, marker='o', markersize=4)
        for name, y_pred in y_preds_dict.items():
            ax.plot(dates, y_pred, label=f'{name} Prediction', linestyle='--', linewidth=1.5, marker='x', markersize=4)
    else:
        ax.plot(y_true, label='Actual Price', color='#2ca02c', linewidth=2.0, marker='o', markersize=4)
        for name, y_pred in y_preds_dict.items():
            ax.plot(y_pred, label=f'{name} Prediction', linestyle='--', linewidth=1.5, marker='x', markersize=4)
            
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.set_xlabel('Time', fontsize=12)
    ax.set_ylabel('Price', fontsize=12)
    ax.legend()
    ax.grid(True, linestyle='--', alpha=0.6)
    fig.tight_layout()
    return fig

def plot_future_forecast(historical_dates, historical_prices, future_dates, future_preds_dict: dict):
    """Plots historical context chained with future out-of-sample predictions for multiple models."""
    fig, ax = plt.subplots(figsize=(14, 6))
    
    # Plot recent history (last 100 days to give context)
    hist_context = 100
    ax.plot(historical_dates[-hist_context:], historical_prices[-hist_context:], 
            label='Historical Data', color='black', linewidth=2.0)
            
    # Plot forecasts
    for name, future_preds in future_preds_dict.items():
        conn_dates = [historical_dates[-1], future_dates[0]]
        conn_prices = [historical_prices[-1], future_preds[0]]
        
        p = ax.plot(future_dates, future_preds, label=f'{name} Forecast', linestyle='--', linewidth=1.5)
        color = p[0].get_color()
        ax.plot(conn_dates, conn_prices, color=color, linestyle='--', linewidth=1.5)
    
    ax.set_title("Future Price Forecast", fontsize=14, fontweight='bold')
    ax.set_xlabel('Date', fontsize=12)
    ax.set_ylabel('Price', fontsize=12)
    ax.legend()
    ax.grid(True, linestyle='--', alpha=0.6)
    fig.tight_layout()
    return fig

def plot_feature_importance(feature_names: list, importances: np.ndarray):
    """Plots feature importance (e.g. from Random Forest or attention maps if integrated)."""
    fig, ax = plt.subplots(figsize=(10, 8))
    
    # Sort features
    indices = np.argsort(importances)
    sorted_features = [feature_names[i] for i in indices]
    sorted_importances = importances[indices]
    
    sns.barplot(x=sorted_importances, y=sorted_features, ax=ax, palette='viridis')
    ax.set_title('Feature Importance', fontsize=14, fontweight='bold')
    ax.set_xlabel('Importance Score', fontsize=12)
    fig.tight_layout()
    return fig
