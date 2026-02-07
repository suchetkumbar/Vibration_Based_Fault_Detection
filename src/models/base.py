"""
Base Model Interface

Defines common interface for all fault diagnosis models.
Ensures consistent API across different model types.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple, Type

import numpy as np
import pandas as pd


@dataclass
class PredictionResult:
    """Container for model predictions with uncertainty."""
    
    # Primary prediction
    predicted_class: str
    predicted_class_idx: int
    
    # Probabilities
    class_probabilities: Dict[str, float]
    confidence: float  # Max probability
    
    # Uncertainty (if available)
    uncertainty: Optional[float] = None
    
    # Additional info
    feature_importances: Optional[Dict[str, float]] = None


@dataclass
class TrainingResult:
    """Container for training results and metadata."""
    
    # Performance
    train_accuracy: float
    val_accuracy: float
    
    # Training info
    n_iterations: int
    training_time_seconds: float
    
    # Model-specific
    best_params: Dict[str, Any] = field(default_factory=dict)
    feature_importances: Optional[Dict[str, float]] = None
    convergence_history: Optional[List[float]] = None


class BaseClassifier(ABC):
    """
    Abstract base class for fault diagnosis classifiers.
    
    All models must implement:
    - fit(): Train on features and labels
    - predict(): Return class predictions
    - predict_proba(): Return probability distributions
    - get_feature_importance(): Explain model decisions
    """
    
    def __init__(self, random_state: int = 42):
        """
        Initialize classifier.
        
        Args:
            random_state: Random seed for reproducibility
        """
        self.random_state = random_state
        self.classes_: Optional[np.ndarray] = None
        self.n_classes_: int = 0
        self.feature_names_: Optional[List[str]] = None
        self.is_fitted_: bool = False
        self._model: Any = None
    
    @abstractmethod
    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        feature_names: Optional[List[str]] = None,
        **kwargs
    ) -> TrainingResult:
        """
        Train the model.
        
        Args:
            X: Feature matrix (n_samples, n_features)
            y: Labels (n_samples,)
            feature_names: Optional feature names for interpretability
            **kwargs: Model-specific training arguments
            
        Returns:
            TrainingResult with metrics and metadata
        """
        pass
    
    @abstractmethod
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Predict class labels.
        
        Args:
            X: Feature matrix (n_samples, n_features)
            
        Returns:
            Predicted class labels
        """
        pass
    
    @abstractmethod
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Predict class probabilities.
        
        Args:
            X: Feature matrix (n_samples, n_features)
            
        Returns:
            Probability matrix (n_samples, n_classes)
        """
        pass
    
    def predict_with_uncertainty(
        self, X: np.ndarray
    ) -> List[PredictionResult]:
        """
        Predict with full uncertainty information.
        
        Args:
            X: Feature matrix
            
        Returns:
            List of PredictionResult objects
        """
        if not self.is_fitted_:
            raise RuntimeError("Model must be fitted before prediction")
        
        proba = self.predict_proba(X)
        predictions = self.predict(X)
        
        results = []
        for i in range(len(X)):
            prob_dict = {
                cls: proba[i, j] 
                for j, cls in enumerate(self.classes_)
            }
            
            results.append(PredictionResult(
                predicted_class=predictions[i],
                predicted_class_idx=int(np.argmax(proba[i])),
                class_probabilities=prob_dict,
                confidence=float(np.max(proba[i])),
                uncertainty=self._compute_uncertainty(proba[i]),
            ))
        
        return results
    
    def _compute_uncertainty(self, proba: np.ndarray) -> float:
        """
        Compute prediction uncertainty from probabilities.
        
        Uses entropy as uncertainty measure:
        - Low entropy = high confidence = low uncertainty
        - High entropy = uniform distribution = high uncertainty
        
        Returns normalized entropy in [0, 1].
        """
        # Avoid log(0)
        proba = np.clip(proba, 1e-10, 1.0)
        
        # Shannon entropy
        entropy = -np.sum(proba * np.log2(proba))
        
        # Normalize by max entropy
        max_entropy = np.log2(len(proba))
        
        if max_entropy > 0:
            return entropy / max_entropy
        return 0.0
    
    @abstractmethod
    def get_feature_importance(self) -> Dict[str, float]:
        """
        Get feature importance scores.
        
        Returns:
            Dictionary mapping feature names to importance scores
        """
        pass
    
    def get_params(self) -> Dict[str, Any]:
        """Get model hyperparameters."""
        return {"random_state": self.random_state}
    
    def save(self, path: str) -> None:
        """Save model to disk."""
        import joblib
        joblib.dump(self, path)
    
    @classmethod
    def load(cls, path: str) -> "BaseClassifier":
        """Load model from disk."""
        import joblib
        return joblib.load(path)


class ModelRegistry:
    """
    Registry for available model types.
    
    Allows dynamic model selection by name.
    """
    
    _models: Dict[str, Type[BaseClassifier]] = {}
    
    @classmethod
    def register(cls, name: str, model_class: Type[BaseClassifier]) -> None:
        """Register a model class."""
        cls._models[name] = model_class
    
    @classmethod
    def get(cls, name: str) -> Type[BaseClassifier]:
        """Get a model class by name."""
        if name not in cls._models:
            raise ValueError(
                f"Unknown model: {name}. "
                f"Available: {list(cls._models.keys())}"
            )
        return cls._models[name]
    
    @classmethod
    def list_models(cls) -> List[str]:
        """List all registered models."""
        return list(cls._models.keys())
    
    @classmethod
    def create(cls, name: str, **kwargs) -> BaseClassifier:
        """Create a model instance by name."""
        model_class = cls.get(name)
        return model_class(**kwargs)
