import pandas as pd
import numpy as np
from pathlib import Path
from utils.logger import get_logger

logger = get_logger(__name__)

def load_stock_data(filepath: str) -> pd.DataFrame:
    """
    Load historical stock data from a CSV file.
    
    Expected Columns: Date, Open, High, Low, Close, Volume
    
    Args:
        filepath (str): Path to the CSV dataset.
        
    Returns:
        pd.DataFrame: Loaded dataset with Date as index.
    """
    path = Path(filepath)
    if not path.exists():
        logger.error(f"File not found at {filepath}")
        raise FileNotFoundError(f"File not found at {filepath}")
        
    logger.info(f"Loading data from {filepath}...")
    
    try:
        # Load the CSV file
        df = pd.read_csv(filepath)
        
        # Check for standard date columns
        date_col = None
        for col in ['Date', 'date', 'Time', 'time', 'Datetime', 'datetime']:
            if col in df.columns:
                date_col = col
                break
                
        if not date_col:
            # Fallback if no specific Date column, just use the first column or assume index
            logger.warning("No standard Date column found. Using index as time step.")
            # If the index is just numbers, we'll keep it as is
        else:
            # Parse Date and set it as index
            df[date_col] = pd.to_datetime(df[date_col])
            df = df.sort_values(date_col)
            df.set_index(date_col, inplace=True)
            
        logger.info(f"Successfully loaded dataset with shape {df.shape}")
        return df
        
    except Exception as e:
        logger.error(f"Error loading dataset: {e}")
        raise
