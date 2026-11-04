"""
Advanced Models for Fault Diagnosis

More sophisticated models for improved performance and uncertainty quantification.

Model Selection Rationale:
- Gradient Boosting: State-of-the-art tabular performance, can enforce monotonic constraints
- Gaussian Process: Native uncertainty quantification, good for small datasets
"""

import time
from typing import Any, Dict, List, Optional

import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler

from .base import BaseClassifier, ModelRegistry, TrainingResult


class GradientBoostingClassifier(BaseClassifier):
    """
    Gradient Boosting for fault classification.
    
    Uses XGBoost or LightGBM backend for efficiency.
    
    Strengths:
    - State-of-the-art performance on tabular data
    - Built-in feature importance
    - Supports monotonic constraints (domain knowledge)
    - Handles missing values
    - Regularization prevents overfitting
    
    Weaknesses:
    - Can overfit without proper tuning
    - Less interpretable than linear models
    - Sensitive to hyperparameters
    
    Use Case:
    - When maximum predictive performance is needed
    - When domain knowledge can constrain feature effects
    - When Random Forest is underfitting
    """
    
    def __init__(
        self,
        n_estimators: int = 100,
        max_depth: int = 6,
        learning_rate: float = 0.1,
        subsample: float = 0.8,
        colsample_bytree: float = 0.8,
        monotonic_constraints: Optional[Dict[str, int]] = None,
        class_weight: Optional[str] = "balanced",
        random_state: int = 42,
    ):
        """
        Initialize Gradient Boosting classifier.
        
        Args:
            n_estimators: Number of boosting rounds
            max_depth: Maximum tree depth
            learning_rate: Step size shrinkage
            subsample: Subsample ratio for each tree
            colsample_bytree: Feature sampling ratio
            monotonic_constraints: Dict of feature_name -> direction (1, -1, 0)
                (stored but not applied yet)
            class_weight: "balanced" reweights samples inversely to class
                frequency (Wear has 2x the files of other classes)
            random_state: Random seed
        """
        super().__init__(random_state)
        
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.monotonic_constraints = monotonic_constraints or {}
        self.class_weight = class_weight
        
        self._label_encoder = LabelEncoder()
        self._use_xgboost = self._check_xgboost()
    
    def _check_xgboost(self) -> bool:
        """Check if XGBoost is available."""
        import importlib.util

        return importlib.util.find_spec("xgboost") is not None
    
    def _build_model(self, n_classes: int):
        """Build the gradient boosting model."""
        if self._use_xgboost:
            import xgboost as xgb
            
            objective = "multi:softprob" if n_classes > 2 else "binary:logistic"
            
            self._model = xgb.XGBClassifier(
                n_estimators=self.n_estimators,
                max_depth=self.max_depth,
                learning_rate=self.learning_rate,
                subsample=self.subsample,
                colsample_bytree=self.colsample_bytree,
                objective=objective,
                num_class=n_classes if n_classes > 2 else None,
                random_state=self.random_state,
                eval_metric='mlogloss' if n_classes > 2 else 'logloss',
            )
        else:
            # Fallback: sklearn histogram GB (fast, native class_weight).
            # n_estimators -> max_iter, colsample_bytree -> max_features.
            # Row subsampling has no HGB equivalent and is ignored.
            from sklearn.ensemble import HistGradientBoostingClassifier

            self._model = HistGradientBoostingClassifier(
                max_iter=self.n_estimators,
                max_depth=self.max_depth,
                learning_rate=self.learning_rate,
                max_features=self.colsample_bytree,
                class_weight=self.class_weight,
                early_stopping=False,
                random_state=self.random_state,
            )
    
    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        feature_names: Optional[List[str]] = None,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
        early_stopping_rounds: int = 10,
        **kwargs
    ) -> TrainingResult:
        """
        Train gradient boosting model.
        
        Supports early stopping if validation data provided.
        """
        start_time = time.time()
        
        # Encode labels
        y_encoded = self._label_encoder.fit_transform(y)
        self.classes_ = self._label_encoder.classes_
        self.n_classes_ = len(self.classes_)
        self.feature_names_ = feature_names or [f"f{i}" for i in range(X.shape[1])]
        
        # Build model
        self._build_model(self.n_classes_)
        
        if self._use_xgboost:
            # XGBoost has no class_weight; pass balanced sample weights
            fit_kw = {}
            if self.class_weight == "balanced":
                from sklearn.utils.class_weight import compute_sample_weight
                fit_kw["sample_weight"] = compute_sample_weight("balanced", y_encoded)
            if X_val is not None and y_val is not None:
                fit_kw["eval_set"] = [(X_val, self._label_encoder.transform(y_val))]
                fit_kw["verbose"] = False
            self._model.fit(X, y_encoded, **fit_kw)
        else:
            self._model.fit(X, y_encoded)
        
        self.is_fitted_ = True
        
        # Compute metrics
        train_acc = (self._model.predict(X) == y_encoded).mean()
        
        val_acc = 0.0
        if X_val is not None and y_val is not None:
            y_val_encoded = self._label_encoder.transform(y_val)
            val_acc = (self._model.predict(X_val) == y_val_encoded).mean()
        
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
        y_pred = self._model.predict(X)
        return self._label_encoder.inverse_transform(y_pred.astype(int))
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Predict class probabilities."""
        return self._model.predict_proba(X)
    
    def get_feature_importance(self) -> Dict[str, float]:
        """Get feature importance from gradient boosting."""
        if not self.is_fitted_:
            return {}
        
        if not hasattr(self._model, "feature_importances_"):
            return {}  # HistGradientBoosting has no impurity importance; use permutation importance
        importance = self._model.feature_importances_

        return dict(zip(self.feature_names_, importance))

    def get_params(self) -> Dict[str, Any]:
        """Get model hyperparameters."""
        return {
            "class_weight": self.class_weight,
            "n_estimators": self.n_estimators,
            "max_depth": self.max_depth,
            "learning_rate": self.learning_rate,
            "subsample": self.subsample,
            "colsample_bytree": self.colsample_bytree,
            "random_state": self.random_state,
        }


class GaussianProcessClassifier(BaseClassifier):
    """
    Gaussian Process Classifier for fault diagnosis.

    EXPERIMENTAL: not part of the supported training pipeline
    (scripts/train.py). Not validated under the grouped-CV protocol.
    
    Provides native uncertainty quantification through posterior distributions.
    
    Strengths:
    - Principled uncertainty estimates (not just confidence)
    - Works well with small datasets
    - Kernel choice encodes domain knowledge
    - Naturally handles non-linear relationships
    
    Weaknesses:
    - O(n³) training complexity - doesn't scale to large datasets
    - Kernel selection can be tricky
    - Slower inference than tree-based methods
    
    Use Case:
    - When uncertainty quantification is critical
    - When dataset is small (<1000 samples)
    - When Bayesian decision making is needed
    
    Note: For large datasets, consider sparse GP approximations.
    """
    
    def __init__(
        self,
        kernel: Optional[str] = "rbf",
        n_restarts_optimizer: int = 3,
        max_iter_predict: int = 100,
        random_state: int = 42,
    ):
        """
        Initialize Gaussian Process classifier.
        
        Args:
            kernel: Kernel type ("rbf", "matern", "rational_quadratic")
            n_restarts_optimizer: Restarts for hyperparameter optimization
            max_iter_predict: Max iterations for prediction
            random_state: Random seed
        """
        super().__init__(random_state)
        
        self.kernel_type = kernel
        self.n_restarts_optimizer = n_restarts_optimizer
        self.max_iter_predict = max_iter_predict
        
        self._scaler = StandardScaler()
        self._label_encoder = LabelEncoder()
    
    def _build_kernel(self, n_features: int):
        """Build GP kernel based on configuration."""
        from sklearn.gaussian_process.kernels import RBF, ConstantKernel, Matern, RationalQuadratic
        
        # Scale kernel with ConstantKernel for amplitude
        C = ConstantKernel(1.0, (1e-3, 1e3))
        
        if self.kernel_type == "rbf":
            return C * RBF(length_scale=1.0, length_scale_bounds=(1e-2, 1e2))
        elif self.kernel_type == "matern":
            return C * Matern(length_scale=1.0, nu=1.5)
        elif self.kernel_type == "rational_quadratic":
            return C * RationalQuadratic(length_scale=1.0, alpha=1.0)
        else:
            # Default to RBF
            return C * RBF(length_scale=1.0)
    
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
        Train Gaussian Process classifier.
        
        Warning: Training is O(n³), so limit dataset size.
        """
        from sklearn.gaussian_process import GaussianProcessClassifier as SklearnGPC
        
        start_time = time.time()
        
        # Warn for large datasets
        if len(X) > 1000:
            print(
                f"Warning: GP training with {len(X)} samples may be slow. "
                "Consider subsampling or using a different model."
            )
        
        # Encode labels
        y_encoded = self._label_encoder.fit_transform(y)
        self.classes_ = self._label_encoder.classes_
        self.n_classes_ = len(self.classes_)
        self.feature_names_ = feature_names or [f"f{i}" for i in range(X.shape[1])]
        
        # Scale features (important for GP kernels)
        X_scaled = self._scaler.fit_transform(X)
        
        # Build model
        kernel = self._build_kernel(X.shape[1])
        self._model = SklearnGPC(
            kernel=kernel,
            n_restarts_optimizer=self.n_restarts_optimizer,
            max_iter_predict=self.max_iter_predict,
            random_state=self.random_state,
        )
        
        # Train
        self._model.fit(X_scaled, y_encoded)
        self.is_fitted_ = True
        
        # Compute metrics
        train_acc = (self._model.predict(X_scaled) == y_encoded).mean()
        
        val_acc = 0.0
        if X_val is not None and y_val is not None:
            X_val_scaled = self._scaler.transform(X_val)
            y_val_encoded = self._label_encoder.transform(y_val)
            val_acc = (self._model.predict(X_val_scaled) == y_val_encoded).mean()
        
        training_time = time.time() - start_time
        
        return TrainingResult(
            train_accuracy=train_acc,
            val_accuracy=val_acc,
            n_iterations=self.n_restarts_optimizer,
            training_time_seconds=training_time,
            best_params=self.get_params(),
        )
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict class labels."""
        X_scaled = self._scaler.transform(X)
        y_pred = self._model.predict(X_scaled)
        return self._label_encoder.inverse_transform(y_pred)
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Predict class probabilities.
        
        GP returns posterior probabilities that naturally
        capture model uncertainty.
        """
        X_scaled = self._scaler.transform(X)
        return self._model.predict_proba(X_scaled)
    
    def get_feature_importance(self) -> Dict[str, float]:
        """
        Get feature importance for GP.
        
        Uses kernel length scales as proxy for importance.
        Shorter length scale = more important feature.
        
        Note: This is approximate. For true importance,
        use permutation importance.
        """
        if not self.is_fitted_:
            return {}
        
        # Try to extract length scales from kernel
        try:
            kernel = self._model.kernel_
            # For RBF kernel, length_scale indicates importance
            if hasattr(kernel, 'k2') and hasattr(kernel.k2, 'length_scale'):
                length_scales = kernel.k2.length_scale
                if np.isscalar(length_scales):
                    # Same length scale for all features
                    importance = np.ones(len(self.feature_names_))
                else:
                    # Inverse of length scale = importance
                    importance = 1.0 / length_scales
                
                # Normalize
                importance = importance / np.sum(importance)
                return dict(zip(self.feature_names_, importance))
        except Exception:
            pass
        
        # Fallback: uniform importance
        n = len(self.feature_names_)
        return {f: 1.0 / n for f in self.feature_names_}
    
    def get_params(self) -> Dict[str, Any]:
        """Get model hyperparameters."""
        return {
            "kernel": self.kernel_type,
            "n_restarts_optimizer": self.n_restarts_optimizer,
            "max_iter_predict": self.max_iter_predict,
            "random_state": self.random_state,
        }


# Register models
ModelRegistry.register("gradient_boosting", GradientBoostingClassifier)
ModelRegistry.register("gaussian_process", GaussianProcessClassifier)
