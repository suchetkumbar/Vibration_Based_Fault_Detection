"""
Machine learning models for fault diagnosis.

Implements a layered modeling strategy:
1. Interpretable baselines (Logistic Regression, Random Forest)
2. Advanced models (Gradient Boosting, Gaussian Process)
3. Latent state models (Hidden Markov Model)

The supported training path (scripts/train.py) uses the sklearn-compatible
estimators in ``estimators.py`` and saves a ``ModelBundle``. Gaussian
Process and HMM are experimental.
"""

from .advanced import GaussianProcessClassifier, GradientBoostingClassifier
from .base import BaseClassifier, ModelRegistry
from .baselines import LogisticRegressionClassifier, RandomForestClassifier
from .bundle import ModelBundle
from .estimators import (
    GroupedSearch,
    RegistryEstimator,
    TemperatureCalibrated,
    aggregate_proba,
    build_estimator,
)
from .hmm import HiddenMarkovHealthModel

__all__ = [
    "BaseClassifier",
    "ModelRegistry",
    "LogisticRegressionClassifier",
    "RandomForestClassifier",
    "GradientBoostingClassifier",
    "GaussianProcessClassifier",
    "HiddenMarkovHealthModel",
    "RegistryEstimator",
    "GroupedSearch",
    "TemperatureCalibrated",
    "aggregate_proba",
    "build_estimator",
    "ModelBundle",
]
