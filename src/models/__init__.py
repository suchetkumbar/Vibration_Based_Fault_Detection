"""
Machine learning models for fault diagnosis.

Implements a layered modeling strategy:
1. Interpretable baselines (Logistic Regression, Random Forest)
2. Advanced models (Gradient Boosting, Gaussian Process)
3. Latent state models (Hidden Markov Model)
"""

from .base import BaseClassifier, ModelRegistry
from .baselines import LogisticRegressionClassifier, RandomForestClassifier
from .advanced import GradientBoostingClassifier, GaussianProcessClassifier
from .hmm import HiddenMarkovHealthModel

__all__ = [
    "BaseClassifier",
    "ModelRegistry",
    "LogisticRegressionClassifier",
    "RandomForestClassifier",
    "GradientBoostingClassifier",
    "GaussianProcessClassifier",
    "HiddenMarkovHealthModel",
]
