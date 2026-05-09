import torch
from torch.utils.data import Dataset
import pandas as pd
import numpy as np

class TimeSeriesDataset(Dataset):
    """
    Creates a sliding window dataset for time series forecasting.
    
    Given a dataset of length N, and a window_size W, it generates sequences
    of continuous time frames [t, t+1, ..., t+W-1] to predict a target
    at [t+W-1+forecast_horizon].
    """
    def __init__(self, data: pd.DataFrame, target_col: str, window_size: int, forecast_horizon: int = 1):
        """
        Args:
            data (pd.DataFrame): Scaled/Cleaned historical data + features.
            target_col (str): The column name to predict (e.g., 'Close').
            window_size (int): The number of past time steps to use as input sequence.
            forecast_horizon (int): Number of steps ahead to forecast (1 = next day).
        """
        self.data_values = data.values
        # Ensure we find the right target index
        if target_col not in data.columns:
            raise ValueError(f"Target column '{target_col}' not found in dataframe.")
            
        self.target_idx = data.columns.get_loc(target_col)
        self.window_size = window_size
        self.forecast_horizon = forecast_horizon
        
        # Valid length of the dataset to prevent out-of-bounds indexing
        self.valid_length = len(data) - window_size - forecast_horizon + 1
        
    def __len__(self):
        return max(0, self.valid_length)
        
    def __getitem__(self, idx: int):
        # Feature matrix (sequence of length `window_size`)
        x = self.data_values[idx : idx + self.window_size]
        
        # Target value to predict
        y_idx = idx + self.window_size + self.forecast_horizon - 1
        y = self.data_values[y_idx, self.target_idx]
        
        return torch.tensor(x, dtype=torch.float32), torch.tensor(y, dtype=torch.float32)
