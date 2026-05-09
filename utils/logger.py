import logging
import sys

def get_logger(name: str, level=logging.INFO) -> logging.Logger:
    """
    Creates and configures a standard logger for the project.
    
    Args:
        name (str): The name of the logger (usually __name__).
        level (int): The logging level (default: logging.INFO).
        
    Returns:
        logging.Logger: Configured logger instance.
    """
    logger = logging.getLogger(name)
    
    if not logger.handlers:
        logger.setLevel(level)
        formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
        
        # Console Handler
        ch = logging.StreamHandler(sys.stdout)
        ch.setFormatter(formatter)
        logger.addHandler(ch)
        
    return logger
