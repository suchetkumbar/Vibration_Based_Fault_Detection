"""
Experiment Tracking

Track experiments for reproducibility and comparison.
Supports MLflow integration or local JSON logging.
"""

import json
import hashlib
from dataclasses import dataclass, asdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np


@dataclass
class ExperimentConfig:
    """Configuration for an experiment."""
    
    # Identifiers
    experiment_name: str
    run_name: str
    
    # Data
    data_version: str
    train_files: List[str]
    val_files: List[str]
    test_files: List[str]
    
    # Features
    feature_config: Dict[str, Any]
    
    # Model
    model_name: str
    model_params: Dict[str, Any]
    
    # Training
    random_seed: int = 42


@dataclass 
class ExperimentResult:
    """Results from an experiment run."""
    
    # Metrics
    train_accuracy: float
    val_accuracy: float
    test_accuracy: float
    
    # Detailed metrics
    per_class_metrics: Dict[str, Dict[str, float]]
    confusion_matrix: List[List[int]]
    
    # Timing
    training_time_seconds: float
    inference_time_seconds: float
    
    # Feature importance
    feature_importances: Optional[Dict[str, float]] = None


class ExperimentTracker:
    """
    Track and log experiments.
    
    Supports:
    - Local JSON logging (always available)
    - MLflow integration (if installed)
    
    Example:
        tracker = ExperimentTracker("experiments/")
        
        config = ExperimentConfig(...)
        tracker.start_run(config)
        
        # ... train model ...
        
        tracker.log_metrics({"accuracy": 0.95})
        tracker.log_result(result)
        tracker.end_run()
    """
    
    def __init__(
        self,
        log_dir: str = "experiments/",
        use_mlflow: bool = False,
        mlflow_uri: Optional[str] = None,
    ):
        """
        Initialize experiment tracker.
        
        Args:
            log_dir: Directory for local logs
            use_mlflow: Whether to use MLflow
            mlflow_uri: MLflow tracking URI
        """
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        
        self.use_mlflow = use_mlflow and self._check_mlflow()
        self.mlflow_uri = mlflow_uri
        
        if self.use_mlflow:
            import mlflow
            if mlflow_uri:
                mlflow.set_tracking_uri(mlflow_uri)
        
        self._current_run: Optional[Dict] = None
        self._run_id: Optional[str] = None
    
    def _check_mlflow(self) -> bool:
        """Check if MLflow is available."""
        try:
            import mlflow
            return True
        except ImportError:
            return False
    
    def _generate_run_id(self, config: ExperimentConfig) -> str:
        """Generate unique run ID from config hash + timestamp."""
        config_str = json.dumps(asdict(config), sort_keys=True, default=str)
        config_hash = hashlib.md5(config_str.encode()).hexdigest()[:8]
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        return f"{config.run_name}_{timestamp}_{config_hash}"
    
    def start_run(self, config: ExperimentConfig) -> str:
        """
        Start a new experiment run.
        
        Args:
            config: Experiment configuration
            
        Returns:
            Run ID
        """
        self._run_id = self._generate_run_id(config)
        
        self._current_run = {
            "run_id": self._run_id,
            "config": asdict(config),
            "metrics": {},
            "params": {},
            "artifacts": [],
            "start_time": datetime.now().isoformat(),
            "end_time": None,
            "status": "running",
        }
        
        if self.use_mlflow:
            import mlflow
            mlflow.set_experiment(config.experiment_name)
            mlflow.start_run(run_name=config.run_name)
            mlflow.log_params(config.model_params)
            mlflow.log_param("model_name", config.model_name)
            mlflow.log_param("data_version", config.data_version)
        
        return self._run_id
    
    def log_params(self, params: Dict[str, Any]) -> None:
        """Log hyperparameters."""
        if self._current_run is None:
            raise RuntimeError("No active run. Call start_run() first.")
        
        self._current_run["params"].update(params)
        
        if self.use_mlflow:
            import mlflow
            mlflow.log_params(params)
    
    def log_metrics(self, metrics: Dict[str, float], step: Optional[int] = None) -> None:
        """Log metrics."""
        if self._current_run is None:
            raise RuntimeError("No active run. Call start_run() first.")
        
        for key, value in metrics.items():
            if key not in self._current_run["metrics"]:
                self._current_run["metrics"][key] = []
            self._current_run["metrics"][key].append({
                "value": value,
                "step": step,
                "timestamp": datetime.now().isoformat(),
            })
        
        if self.use_mlflow:
            import mlflow
            mlflow.log_metrics(metrics, step=step)
    
    def log_result(self, result: ExperimentResult) -> None:
        """Log final experiment result."""
        if self._current_run is None:
            raise RuntimeError("No active run. Call start_run() first.")
        
        self._current_run["result"] = asdict(result)
        
        if self.use_mlflow:
            import mlflow
            mlflow.log_metrics({
                "train_accuracy": result.train_accuracy,
                "val_accuracy": result.val_accuracy,
                "test_accuracy": result.test_accuracy,
                "training_time": result.training_time_seconds,
            })
    
    def log_artifact(self, file_path: str, artifact_name: Optional[str] = None) -> None:
        """Log an artifact file."""
        if self._current_run is None:
            raise RuntimeError("No active run. Call start_run() first.")
        
        self._current_run["artifacts"].append({
            "path": file_path,
            "name": artifact_name or Path(file_path).name,
        })
        
        if self.use_mlflow:
            import mlflow
            mlflow.log_artifact(file_path)
    
    def end_run(self, status: str = "completed") -> None:
        """End the current run."""
        if self._current_run is None:
            return
        
        self._current_run["end_time"] = datetime.now().isoformat()
        self._current_run["status"] = status
        
        # Save to JSON
        run_file = self.log_dir / f"{self._run_id}.json"
        with open(run_file, "w") as f:
            json.dump(self._current_run, f, indent=2, default=str)
        
        if self.use_mlflow:
            import mlflow
            mlflow.end_run()
        
        self._current_run = None
        self._run_id = None
    
    def get_run(self, run_id: str) -> Optional[Dict]:
        """Load a previous run by ID."""
        run_file = self.log_dir / f"{run_id}.json"
        
        if run_file.exists():
            with open(run_file, "r") as f:
                return json.load(f)
        
        return None
    
    def list_runs(self, experiment_name: Optional[str] = None) -> List[Dict]:
        """List all runs, optionally filtered by experiment."""
        runs = []
        
        for run_file in self.log_dir.glob("*.json"):
            with open(run_file, "r") as f:
                run = json.load(f)
                
                if experiment_name is None or run["config"]["experiment_name"] == experiment_name:
                    runs.append({
                        "run_id": run["run_id"],
                        "experiment": run["config"]["experiment_name"],
                        "model": run["config"]["model_name"],
                        "status": run["status"],
                        "start_time": run["start_time"],
                    })
        
        return sorted(runs, key=lambda x: x["start_time"], reverse=True)
    
    def compare_runs(self, run_ids: List[str]) -> Dict:
        """Compare metrics across multiple runs."""
        comparison = {}
        
        for run_id in run_ids:
            run = self.get_run(run_id)
            if run and "result" in run:
                comparison[run_id] = {
                    "model": run["config"]["model_name"],
                    "train_accuracy": run["result"]["train_accuracy"],
                    "val_accuracy": run["result"]["val_accuracy"],
                    "test_accuracy": run["result"]["test_accuracy"],
                }
        
        return comparison
