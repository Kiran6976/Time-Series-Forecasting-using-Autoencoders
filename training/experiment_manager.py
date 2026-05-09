import json
from pathlib import Path
from utils.logger import get_logger

logger = get_logger(__name__)

class ExperimentManager:
    """
    Utility for logging experiments and comparing different architecture combinations
    such as AE+LSTM vs VAE+Transformer.
    """
    def __init__(self, log_dir: str = "experiments"):
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(exist_ok=True, parents=True)
        self.results = {}
        
    def log_experiment(self, experiment_name: str, metrics: dict, parameters: dict):
        """
        Saves experimental results and configuration.
        """
        exp_data = {
            'parameters': parameters,
            'metrics': metrics
        }
        self.results[experiment_name] = exp_data
        
        filepath = self.log_dir / f"{experiment_name}_results.json"
        
        try:
            with open(filepath, 'w') as f:
                json.dump(exp_data, f, indent=4)
            logger.info(f"Experiment '{experiment_name}' logged to {filepath}")
        except Exception as e:
            logger.error(f"Failed to save experiment: {e}")
            
    def load_all_experiments(self):
        """
        Loads all JSON files from the log directory to memory.
        """
        for filepath in self.log_dir.glob("*.json"):
            try:
                with open(filepath, 'r') as f:
                    name = filepath.stem.replace("_results", "")
                    self.results[name] = json.load(f)
            except Exception as e:
                logger.warning(f"Failed to load {filepath}: {e}")
                
    def compare_models(self, metric: str = 'R2') -> dict:
        """
        Returns a sorted dictionary of experiments based on the specified metric.
        If metric is R2, higher is better. If RMSE/MAE/MAPE, lower is better.
        """
        self.load_all_experiments()
        
        if metric in ['R2']:
            reverse = True
        else:
            reverse = False
            
        sorted_results = dict(sorted(
            self.results.items(), 
            key=lambda item: item[1]['metrics'].get(metric, -float('inf') if reverse else float('inf')), 
            reverse=reverse
        ))
        
        logger.info(f"Model ranking based on {metric}:")
        for i, (name, data) in enumerate(sorted_results.items()):
            logger.info(f"{i+1}. {name}: {data['metrics'].get(metric, 'N/A'):.4f}")
            
        return sorted_results
