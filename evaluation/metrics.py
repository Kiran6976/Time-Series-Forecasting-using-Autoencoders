import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from utils.logger import get_logger

logger = get_logger(__name__)

def calculate_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """
    Calculates key evaluation metrics for stock forecasting.
    
    1. RMSE (Root Mean Squared Error): Penalizes larger errors more heavily.
       Useful for detecting major deviations in forecasts.
    2. MAE (Mean Absolute Error): Average magnitude of errors.
       Easily interpretable linear scale representing typical error distance.
    3. MAPE (Mean Absolute Percentage Error): Relative error percentage.
       Excellent for comparing forecast accuracy across different price scales.
    4. R² Score: Coefficient of determination.
       Indicates how well the model explains the variance of the underlying asset.
       
    Args:
        y_true (np.ndarray): Ground truth values
        y_pred (np.ndarray): Predicted values
        
    Returns:
        dict: Containing RMSE, MAE, MAPE, R2
    """
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
    
    # Avoid division by zero
    epsilon = 1e-10
    mape = np.mean(np.abs((y_true - y_pred) / (np.abs(y_true) + epsilon))) * 100
    
    r2 = r2_score(y_true, y_pred)
    
    metrics = {
        'RMSE': float(rmse),
        'MAE': float(mae),
        'MAPE': float(mape),
        'R2': float(r2)
    }
    
    logger.info("Evaluation Metrics Calculated:")
    logger.info(f"RMSE: {rmse:.4f}")
    logger.info(f"MAE:  {mae:.4f}")
    logger.info(f"MAPE: {mape:.2f}%")
    logger.info(f"R²:   {r2:.4f}")
    
    return metrics
