"""
Baseline Models for Fault Diagnosis

Interpretable models that serve as strong baselines.
These should be the first models tried before advancing to more complex ones.

Model Selection Rationale:
- Logistic Regression: Linear baseline, good for linearly separable faults
- Random Forest: Non-linear, provides feature importance, robust to outliers
"""

import time
from typing import Any, Dict, List, Optional

import numpy as np
from sklearn.ensemble import RandomForestClassifier as SklearnRF
from sklearn.linear_model import LogisticRegression as SklearnLR
from sklearn.preprocessing import StandardScaler

from .base import BaseClassifier, ModelRegistry, TrainingResult


class LogisticRegressionClassifier(BaseClassifier):
    """
    Logistic Regression for fault classification.
    
    Strengths:
    - Interpretable coefficients (feature weights)
    - Fast training and inference
    - Well-calibrated probabilities
    - Good baseline for linearly separable problems
    
    Weaknesses:
    - Assumes linear decision boundaries
    - May underperform on complex fault signatures
    
    Use Case:
    - First baseline model
    - When interpretability is critical
    - When fault classes have distinct feature ranges
    """
    
    def __init__(
        self,
        C: float = 1.0,
        max_iter: int = 1000,
        class_weight: Optional[str] = "balanced",
        random_state: int = 42,
    ):
        """
        Initialize Logistic Regression classifier.
        
        Args:
            C: Inverse regularization strength (smaller = more regularization)
            max_iter: Maximum iterations for solver
            class_weight: "balanced" for imbalanced classes, None otherwise
            random_state: Random seed
        """
        super().__init__(random_state)
        
        self.C = C
        self.max_iter = max_iter
        self.class_weight = class_weight
        
        self._scaler = StandardScaler()
        self._model = SklearnLR(
            C=C,
            max_iter=max_iter,
            class_weight=class_weight,
            random_state=random_state,
            solver='lbfgs',
            multi_class='multinomial',
        )
    
    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        feature_names: Optional[List[str]] = None,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
        **kwargs
    ) -> TrainingResult:
        """
        Train logistic regression model.
        
        Features are standardized internally for stable optimization.
        """
        start_time = time.time()
        
        # Store metadata
        self.classes_ = np.unique(y)
        self.n_classes_ = len(self.classes_)
        self.feature_names_ = feature_names or [f"f{i}" for i in range(X.shape[1])]
        
        # Standardize features
        X_scaled = self._scaler.fit_transform(X)
        
        # Train
        self._model.fit(X_scaled, y)
        self.is_fitted_ = True
        
        # Compute metrics
        train_acc = self._model.score(X_scaled, y)
        
        val_acc = 0.0
        if X_val is not None and y_val is not None:
            X_val_scaled = self._scaler.transform(X_val)
            val_acc = self._model.score(X_val_scaled, y_val)
        
        training_time = time.time() - start_time
        
        return TrainingResult(
            train_accuracy=train_acc,
            val_accuracy=val_acc,
            n_iterations=self._model.n_iter_[0] if hasattr(self._model, 'n_iter_') else 0,
            training_time_seconds=training_time,
            best_params=self.get_params(),
            feature_importances=self.get_feature_importance(),
        )
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict class labels."""
        X_scaled = self._scaler.transform(X)
        return self._model.predict(X_scaled)
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Predict class probabilities."""
        X_scaled = self._scaler.transform(X)
        return self._model.predict_proba(X_scaled)
    
    def get_feature_importance(self) -> Dict[str, float]:
        """
        Get feature importance from model coefficients.
        
        For multiclass, uses mean absolute coefficient across classes.
        """
        if not self.is_fitted_:
            return {}
        
        # Coefficients shape: (n_classes, n_features) for multiclass
        coef = np.abs(self._model.coef_)
        
        # Mean across classes
        importance = np.mean(coef, axis=0)
        
        # Normalize
        importance = importance / np.sum(importance)
        
        return dict(zip(self.feature_names_, importance))
    
    def get_params(self) -> Dict[str, Any]:
        """Get model hyperparameters."""
        return {
            "C": self.C,
            "max_iter": self.max_iter,
            "class_weight": self.class_weight,
            "random_state": self.random_state,
        }


class RandomForestClassifier(BaseClassifier):
    """
    Random Forest for fault classification.
    
    Strengths:
    - Non-linear decision boundaries
    - Built-in feature importance (Gini or permutation)
    - Robust to outliers and noise
    - Handles feature interactions
    - No feature scaling required
    
    Weaknesses:
    - Less interpretable than linear models
    - Can overfit with many trees
    - Predictions are not well-calibrated by default
    
    Use Case:
    - When linear models underperform
    - When feature importance is needed
    - When fault signatures involve feature interactions
    """
    
    def __init__(
        self,
        n_estimators: int = 100,
        max_depth: Optional[int] = None,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
        class_weight: Optional[str] = "balanced",
        random_state: int = 42,
    ):
        """
        Initialize Random Forest classifier.
        
        Args:
            n_estimators: Number of trees
            max_depth: Maximum tree depth (None = unlimited)
            min_samples_split: Minimum samples to split a node
            min_samples_leaf: Minimum samples in a leaf
            class_weight: "balanced" for imbalanced classes
            random_state: Random seed
        """
        super().__init__(random_state)
        
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.class_weight = class_weight
        
        self._model = SklearnRF(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            min_samples_leaf=min_samples_leaf,
            class_weight=class_weight,
            random_state=random_state,
            n_jobs=-1,
        )
    
    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        feature_names: Optional[List[str]] = None,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
        **kwargs
    ) -> TrainingResult:
        """Train Random Forest model."""
        start_time = time.time()
        
        # Store metadata
        self.classes_ = np.unique(y)
        self.n_classes_ = len(self.classes_)
        self.feature_names_ = feature_names or [f"f{i}" for i in range(X.shape[1])]
        
        # Train (no scaling needed for RF)
        self._model.fit(X, y)
        self.is_fitted_ = True
        
        # Compute metrics
        train_acc = self._model.score(X, y)
        
        val_acc = 0.0
        if X_val is not None and y_val is not None:
            val_acc = self._model.score(X_val, y_val)
        
        training_time = time.time() - start_time
        
        return TrainingResult(
            train_accuracy=train_acc,
            val_accuracy=val_acc,
            n_iterations=self.n_estimators,
            training_time_seconds=training_time,
            best_params=self.get_params(),
            feature_importances=self.get_feature_importance(),
        )
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict class labels."""
        return self._model.predict(X)
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Predict class probabilities."""
        return self._model.predict_proba(X)
    
    def get_feature_importance(self) -> Dict[str, float]:
        """
        Get feature importance from Random Forest.
        
        Uses Gini importance (mean decrease in impurity).
        
        Note: Gini importance can be biased toward high-cardinality
        features. Consider permutation importance for robustness.
        """
        if not self.is_fitted_:
            return {}
        
        importance = self._model.feature_importances_
        
        return dict(zip(self.feature_names_, importance))
    
    def get_params(self) -> Dict[str, Any]:
        """Get model hyperparameters."""
        return {
            "n_estimators": self.n_estimators,
            "max_depth": self.max_depth,
            "min_samples_split": self.min_samples_split,
            "min_samples_leaf": self.min_samples_leaf,
            "class_weight": self.class_weight,
            "random_state": self.random_state,
        }
    
    def get_oob_score(self) -> Optional[float]:
        """
        Get out-of-bag score if available.
        
        OOB score is a good estimate of generalization performance
        without needing a separate validation set.
        """
        if hasattr(self._model, 'oob_score_'):
            return self._model.oob_score_
        return None


# Register models
ModelRegistry.register("logistic_regression", LogisticRegressionClassifier)
ModelRegistry.register("random_forest", RandomForestClassifier)
