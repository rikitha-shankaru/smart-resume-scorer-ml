"""
MLflow integration for experiment tracking and model versioning.
"""

import mlflow
import mlflow.sklearn
from pathlib import Path
from typing import Dict, Any, List
import yaml


class MLflowTracker:
    """MLflow wrapper for experiment tracking."""
    
    def __init__(self, experiment_name: str = "resume_scorer"):
        """Initialize MLflow tracker."""
        self.experiment_name = experiment_name
        mlflow.set_experiment(experiment_name)
    
    def log_model(self, model: Any, model_name: str, metrics: Dict[str, float] = None, 
                  params: Dict[str, Any] = None, artifact_path: str = "model"):
        """Log model to MLflow."""
        with mlflow.start_run():
            if metrics:
                mlflow.log_metrics(metrics)
            if params:
                mlflow.log_params(params)
            
            mlflow.sklearn.log_model(model, artifact_path)
            
            return mlflow.active_run().info.run_id
    
    def log_metrics(self, metrics: Dict[str, float]):
        """Log metrics to current run."""
        mlflow.log_metrics(metrics)
    
    def log_params(self, params: Dict[str, Any]):
        """Log parameters to current run."""
        mlflow.log_params(params)
    
    def register_model(self, model_path: str, model_name: str):
        """Register model in MLflow Model Registry."""
        mlflow.register_model(model_path, model_name)
    
    def search_runs(self, filter_string: str = "", max_results: int = 10):
        """Search previous runs."""
        return mlflow.search_runs(
            experiment_names=[self.experiment_name],
            filter_string=filter_string,
            max_results=max_results
        )

