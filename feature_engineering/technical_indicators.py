import pandas as pd
import numpy as np
import ta
from utils.logger import get_logger

logger = get_logger(__name__)

def add_technical_indicators(df: pd.DataFrame, target_col: str, feature_col: str) -> pd.DataFrame:
    """
    Generates basic features from the two selected columns to improve time complexity
    and generalize beyond OHLCV data.
    """
    logger.info(f"Adding basic indicators for {target_col} and {feature_col}...")
    # Keep ALL numeric columns from the original dataset to maximize feature information
    df_ti = df.select_dtypes(include=[np.number]).copy()
    
    # Simple Moving Averages
    df_ti[f'{target_col}_SMA_14'] = ta.trend.sma_indicator(df_ti[target_col], window=14)
    df_ti[f'{target_col}_SMA_50'] = ta.trend.sma_indicator(df_ti[target_col], window=50)
    
    # RSI on Target
    df_ti[f'{target_col}_RSI_14'] = ta.momentum.rsi(df_ti[target_col], window=14)
    
    # MACD on Target
    macd = ta.trend.MACD(df_ti[target_col])
    df_ti['MACD'] = macd.macd()
    
    # Bollinger Bands on Target
    bollinger = ta.volatility.BollingerBands(df_ti[target_col], window=20, window_dev=2)
    df_ti['BB_High'] = bollinger.bollinger_hband()
    df_ti['BB_Low'] = bollinger.bollinger_lband()
    
    # Rolling Statistics
    df_ti[f'{target_col}_Return'] = df_ti[target_col].pct_change()
    df_ti[f'{target_col}_Rolling_Std_20'] = df_ti[target_col].rolling(window=20).std()
    
    if target_col != feature_col:
        df_ti[f'{feature_col}_SMA_14'] = ta.trend.sma_indicator(df_ti[feature_col], window=14)
        df_ti[f'{feature_col}_Return'] = df_ti[feature_col].pct_change()
        
    # Lag Features 
    for lag in [1, 2, 3]:
        df_ti[f'{target_col}_Lag_{lag}'] = df_ti[target_col].shift(lag)
        if target_col != feature_col:
            df_ti[f'{feature_col}_Lag_{lag}'] = df_ti[feature_col].shift(lag)
        
    df_ti.replace([np.inf, -np.inf], np.nan, inplace=True)
    initial_len = len(df_ti)
    df_ti.dropna(inplace=True)
    logger.info(f"Dropped {initial_len - len(df_ti)} initial rows due to NaN/Inf values.")
    
    return df_ti
