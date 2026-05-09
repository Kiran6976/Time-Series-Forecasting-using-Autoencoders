import pandas as pd
import numpy as np
from utils.logger import get_logger

logger = get_logger(__name__)

def handle_missing_values(df: pd.DataFrame, method: str = 'interpolate') -> pd.DataFrame:
    """
    Handles missing values in the dataset.
    
    Args:
        df (pd.DataFrame): Input dataframe.
        method (str): Method to handle missing values ('interpolate', 'ffill', 'drop').
        
    Returns:
        pd.DataFrame: Dataframe with missing values handled.
    """
    missing_count = df.isnull().sum().sum()
    if missing_count > 0:
        logger.info(f"Found {missing_count} missing values. Handling using method: {method}")
        
        if method == 'interpolate':
            # Time-based interpolation
            df = df.interpolate(method='time')
            # fallback to ffill/bfill for edges
            df = df.ffill().bfill()
        elif method == 'ffill':
            df = df.ffill().bfill()
        elif method == 'drop':
            df = df.dropna()
        else:
            logger.warning(f"Unknown missing value method {method}, falling back to interpolate.")
            df = df.interpolate(method='time').ffill().bfill()
    else:
        logger.info("No missing values found.")
        
    return df

def handle_outliers(df: pd.DataFrame, columns: list, method: str = 'clip', z_threshold: float = 3.0) -> pd.DataFrame:
    """
    Detects and handles outliers in the specified continuous variables.
    
    Args:
        df (pd.DataFrame): Input dataframe.
        columns (list): List of numerical columns to process.
        method (str): Method to handle outliers ('clip', 'remove').
        z_threshold (float): Z-score threshold for outlier detection.
        
    Returns:
        pd.DataFrame: Dataframe with outliers handled.
    """
    df_clean = df.copy()
    
    logger.info(f"Handling outliers for columns {columns} using method: {method}")
    for col in columns:
        if col not in df_clean.columns:
            continue
            
        mean = df_clean[col].mean()
        std = df_clean[col].std()
        
        # Calculate z-scores
        z_scores = (df_clean[col] - mean) / std
        outliers_mask = np.abs(z_scores) > z_threshold
        
        num_outliers = outliers_mask.sum()
        if num_outliers > 0:
            logger.info(f"Found {num_outliers} outliers in column {col}")
            
            if method == 'clip':
                # Clip values to the threshold boundaries
                lower_bound = mean - (z_threshold * std)
                upper_bound = mean + (z_threshold * std)
                df_clean[col] = df_clean[col].clip(lower=lower_bound, upper=upper_bound)
            elif method == 'remove':
                # Remove rows with outliers (less ideal for time series, but an option)
                df_clean = df_clean[~outliers_mask]
                
    return df_clean

def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Orchestrates the data cleaning process.
    
    Args:
        df (pd.DataFrame): Raw dataframe
        
    Returns:
        pd.DataFrame: Cleaned dataframe
    """
    logger.info("Starting data cleaning pipeline...")
    
    # Ensure there are no 0s or negative values in prices (which doesn't make sense for stocks)
    price_cols = [col for col in ['Open', 'High', 'Low', 'Close'] if col in df.columns]
    for col in price_cols:
        invalid_mask = df[col] <= 0
        if invalid_mask.sum() > 0:
            logger.warning(f"Found {invalid_mask.sum()} invalid (<=0) prices in {col}. Setting to NaN for interpolation.")
            df.loc[invalid_mask, col] = np.nan
            
    df = handle_missing_values(df, method='interpolate')
    
    # We generally don't want to heavily clip stock prices unless they are massive data feed errors, 
    # but volume can have massive spikes.
    features_to_clip = price_cols + ['Volume'] if 'Volume' in df.columns else price_cols
    df = handle_outliers(df, columns=features_to_clip, method='clip', z_threshold=4.0)
    
    logger.info("Data cleaning complete.")
    return df
