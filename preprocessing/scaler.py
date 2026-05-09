import pandas as pd
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from utils.logger import get_logger
import pickle
import numpy as np

logger = get_logger(__name__)

class FeatureScaler:
    """
    A wrapper class around sklearn scalers to normalize or standardize financial data.
    Retains the scaler object to invert scaling for future predictions.
    """
    def __init__(self, method: str = 'minmax'):
        """
        Args:
            method (str): Scaling method ('minmax' or 'standard')
        """
        self.method = method
        if method == 'minmax':
            self.scaler = MinMaxScaler()
        elif method == 'standard':
            self.scaler = StandardScaler()
        else:
            raise ValueError("Method must be 'minmax' or 'standard'")
            
        self.feature_names = None
            
    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Fits the scaler to the data and transforms it.
        
        Args:
            df (pd.DataFrame): Dataframe to scale
            
        Returns:
            pd.DataFrame: Scaled dataframe
        """
        logger.info(f"Fitting and transforming data using {self.method} scaler...")
        self.feature_names = df.columns
        scaled_data = self.scaler.fit_transform(df)
        return pd.DataFrame(scaled_data, columns=self.feature_names, index=df.index)
        
    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Transforms data using an already fitted scaler.
        
        Args:
            df (pd.DataFrame): Dataframe to scale
            
        Returns:
            pd.DataFrame: Scaled dataframe
        """
        if self.feature_names is None:
            raise ValueError("Scaler has not been fitted yet!")
            
        # Ensure correct column order
        df = df[self.feature_names]
        scaled_data = self.scaler.transform(df)
        return pd.DataFrame(scaled_data, columns=self.feature_names, index=df.index)
        
    def inverse_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Inverts the scaling. Useful for converting model predictions back to the original price scale.
        
        Args:
            df (pd.DataFrame): Scaled dataframe
            
        Returns:
            pd.DataFrame: Dataframe in original scale
        """
        if self.feature_names is None:
            raise ValueError("Scaler has not been fitted yet!")
            
        unscaled_data = self.scaler.inverse_transform(df)
        return pd.DataFrame(unscaled_data, columns=self.feature_names, index=df.index)
        
    def inverse_transform_target(self, values: iter, target_col_idx: int) -> np.ndarray:
        """
        Inverts scaling for a single column (e.g. 'Close' price targets).
        
        Args:
            values: Iterable of predictions.
            target_col_idx (int): The index of the target column in the original fitted dataframe.
            
        Returns:
            np.ndarray: Unscaled predictions.
        """
        import numpy as np
        
        dummy_array = np.zeros((len(values), len(self.feature_names)))
        for i, val in enumerate(values):
            dummy_array[i, target_col_idx] = val
            
        unscaled_array = self.scaler.inverse_transform(dummy_array)
        return unscaled_array[:, target_col_idx]

    def save(self, filepath: str):
        """Saves the scaler to disk."""
        with open(filepath, 'wb') as f:
            pickle.dump(self.scaler, f)
        logger.info(f"Scaler saved to {filepath}")
        
    def load(self, filepath: str):
        """Loads a fitted scaler from disk."""
        with open(filepath, 'rb') as f:
            self.scaler = pickle.load(f)
        # Cannot easily restore feature names if they weren't saved with it, 
        # so consider saving dict with both model and feature_names if needed.
        logger.info(f"Scaler loaded from {filepath}")
