"""
sklearn-compatible estimators built on the ModelRegistry wrappers.

The ``BaseClassifier`` wrappers are convenient for single fits but are not
cloneable (``clone`` needs ``get_params(deep=...)`` and ``fit`` returning
``self``). The protocol (grouped CV, inner tuning, calibration) clones
estimators many times, so this module provides:

``RegistryEstimator(name, params)``
    Adapter: builds ``ModelRegistry.create(name, **params)`` on every fit.
``GroupedSearch``
    Grid search over ``params`` with an inner StratifiedGroupKFold. It
    needs ``groups`` at fit time.
``TemperatureCalibrated``
    Multi-class temperature scaling fitted on inner grouped out-of-fold
    probabilities. With ``keys`` (e.g. file_id), the temperature is fitted
    on file-level geometric-mean probabilities. Geometric-mean aggregation
    and temperature scaling commute (see ``aggregate_proba``), so the
    calibrated window probabilities give calibrated file probabilities
    once aggregated.
``build_estimator(name, ...)``
    Composes the three from configs/models.yaml.
"""

import inspect
import itertools
import warnings
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedGroupKFold

from .base import ModelRegistry

EPS = 1e-6
SUPPORTED_MODELS = ("logistic_regression", "random_forest", "gradient_boosting")


# ---------------------------------------------------------------------------
# Probability aggregation (window -> file)
# ---------------------------------------------------------------------------

def aggregate_proba(proba: np.ndarray, keys: Sequence, how: str = "geomean"):
    """
    Combine row probabilities that share a key.

    ``geomean``: softmax of the mean log-probability (a tempered product of
    window likelihoods). For temperature T,
    ``geomean(softmax(log p / T)) == softmax(mean(log p) / T)``, so
    calibration commutes with aggregation. ``mean``: arithmetic mean.

    Returns (unique_keys_sorted, aggregated_proba).
    """
    keys = np.asarray(keys)
    uniq = np.unique(keys)
    if how == "mean":
        agg = pd.DataFrame(proba).groupby(keys).mean().reindex(uniq).to_numpy()
    elif how == "geomean":
        logp = pd.DataFrame(np.log(np.clip(proba, EPS, 1.0))).groupby(keys).mean().reindex(uniq).to_numpy()
        agg = _softmax(logp)
    else:
        raise ValueError(f"Unknown aggregation {how!r}")
    return uniq, agg


def _softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


# ---------------------------------------------------------------------------
# Adapter
# ---------------------------------------------------------------------------

def filter_params(name: str, params: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Keep only kwargs the registry class accepts (warn about the rest)."""
    params = dict(params or {})
    sig = inspect.signature(ModelRegistry.get(name).__init__).parameters
    dropped = sorted(k for k in params if k not in sig)
    if dropped:
        warnings.warn(f"{name}: ignoring unsupported params {dropped}", stacklevel=2)
    return {k: v for k, v in params.items() if k in sig}


class RegistryEstimator(BaseEstimator, ClassifierMixin):
    """sklearn adapter around ``ModelRegistry.create(name, **params)``."""

    def __init__(self, name: str = "random_forest", params: Optional[Dict[str, Any]] = None,
                 random_state: int = 0):
        self.name = name
        self.params = params
        self.random_state = random_state

    def fit(self, X, y, **_ignored):
        kw = filter_params(self.name, self.params)
        kw["random_state"] = self.random_state
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.model_ = ModelRegistry.create(self.name, **kw)
            self.model_.fit(np.asarray(X, dtype=float), np.asarray(y))
        self.classes_ = np.asarray(self.model_.classes_)
        return self

    def predict_proba(self, X):
        return self.model_.predict_proba(np.asarray(X, dtype=float))

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]

    def feature_importance(self) -> Dict[str, float]:
        return self.model_.get_feature_importance()


# ---------------------------------------------------------------------------
# Inner grouped tuning
# ---------------------------------------------------------------------------

def expand_grid(base: Dict[str, Any], space: Dict[str, List[Any]]) -> List[Dict[str, Any]]:
    """Cartesian product of ``space`` merged over ``base`` params."""
    if not space:
        return [dict(base)]
    keys = list(space)
    return [{**base, **dict(zip(keys, combo))} for combo in itertools.product(*(space[k] for k in keys))]


class GroupedSearch(BaseEstimator, ClassifierMixin):
    """
    Grid search over ``candidates`` (list of param dicts for ``name``),
    scored by balanced accuracy with an inner StratifiedGroupKFold.
    It needs ``groups`` at fit time, so no group is split inside the inner CV.
    """

    def __init__(self, name: str = "random_forest", candidates: Optional[List[Dict]] = None,
                 n_splits: int = 3, random_state: int = 0):
        self.name = name
        self.candidates = candidates
        self.n_splits = n_splits
        self.random_state = random_state

    def fit(self, X, y, groups=None, **_ignored):
        if groups is None:
            raise ValueError("GroupedSearch.fit requires groups")
        X, y, groups = np.asarray(X, dtype=float), np.asarray(y), np.asarray(groups)
        cv = StratifiedGroupKFold(self.n_splits, shuffle=True, random_state=self.random_state)
        splits = list(cv.split(X, y, groups))
        scores = []
        for params in self.candidates or [{}]:
            s = []
            for tr, te in splits:
                est = RegistryEstimator(self.name, params, self.random_state).fit(X[tr], y[tr])
                with warnings.catch_warnings():
                    # small inner folds may lack a class the model predicts
                    warnings.simplefilter("ignore", UserWarning)
                    s.append(balanced_accuracy_score(y[te], est.predict(X[te])))
            scores.append(float(np.mean(s)))
        self.cv_scores_ = scores
        self.best_params_ = (self.candidates or [{}])[int(np.argmax(scores))]
        self.best_estimator_ = RegistryEstimator(self.name, self.best_params_, self.random_state).fit(X, y)
        self.classes_ = self.best_estimator_.classes_
        return self

    def predict_proba(self, X):
        return self.best_estimator_.predict_proba(X)

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]

    def feature_importance(self) -> Dict[str, float]:
        return self.best_estimator_.feature_importance()


# ---------------------------------------------------------------------------
# Grouped temperature scaling
# ---------------------------------------------------------------------------

def _fit_accepts(est, arg: str) -> bool:
    return arg in inspect.signature(est.fit).parameters


def fit_temperature(proba: np.ndarray, y_idx: np.ndarray) -> float:
    """Temperature T minimising NLL of softmax(log p / T)."""
    logp = np.log(np.clip(proba, EPS, 1.0))

    def nll(log_t):
        q = _softmax(logp / np.exp(log_t))
        return -np.mean(np.log(np.clip(q[np.arange(len(y_idx)), y_idx], EPS, 1.0)))

    res = minimize_scalar(nll, bounds=(np.log(0.05), np.log(20.0)), method="bounded")
    return float(np.exp(res.x))


class TemperatureCalibrated(BaseEstimator, ClassifierMixin):
    """
    Temperature scaling on top of any estimator.

    fit(X, y, groups, keys=None):
      1. inner StratifiedGroupKFold OOF probabilities of ``estimator``
         (groups are forwarded if the estimator's fit accepts them);
      2. if ``keys`` is given, OOF probabilities are geometric-mean
         aggregated per key: the temperature is fitted at that level;
      3. ``estimator`` is refit on all data.
    """

    def __init__(self, estimator=None, n_splits: int = 3, random_state: int = 0):
        self.estimator = estimator
        self.n_splits = n_splits
        self.random_state = random_state

    def fit(self, X, y, groups=None, keys=None, **_ignored):
        if groups is None:
            raise ValueError("TemperatureCalibrated.fit requires groups")
        X, y, groups = np.asarray(X, dtype=float), np.asarray(y), np.asarray(groups)
        classes = np.unique(y)
        oof = np.full((len(y), len(classes)), np.nan)
        cv = StratifiedGroupKFold(self.n_splits, shuffle=True, random_state=self.random_state)
        for tr, te in cv.split(X, y, groups):
            est = clone(self.estimator)
            kw = {"groups": groups[tr]} if _fit_accepts(est, "groups") else {}
            est.fit(X[tr], y[tr], **kw)
            p = est.predict_proba(X[te])
            col = {c: i for i, c in enumerate(est.classes_)}
            for j, c in enumerate(classes):
                oof[te, j] = p[:, col[c]] if c in col else 0.0
        y_idx = np.searchsorted(classes, y)
        if keys is not None:
            keys = np.asarray(keys)
            uniq, oof = aggregate_proba(oof, keys)
            first = pd.Series(y_idx).groupby(keys).first().reindex(uniq).to_numpy()
            y_idx = first
        self.temperature_ = fit_temperature(oof, y_idx)

        self.estimator_ = clone(self.estimator)
        kw = {"groups": groups} if _fit_accepts(self.estimator_, "groups") else {}
        self.estimator_.fit(X, y, **kw)
        self.classes_ = np.asarray(self.estimator_.classes_)
        return self

    def predict_proba(self, X):
        p = self.estimator_.predict_proba(X)
        return _softmax(np.log(np.clip(p, EPS, 1.0)) / self.temperature_)

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]

    def feature_importance(self) -> Dict[str, float]:
        return getattr(self.estimator_, "feature_importance", dict)()


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

def build_estimator(
    name: str,
    model_cfg: Dict[str, Any],
    tune: bool = False,
    calibrate: bool = False,
    inner_splits: int = 3,
    random_state: int = 0,
):
    """
    Estimator for ``name`` with params from configs/models.yaml.

    Returns an estimator whose ``fit`` takes ``groups`` (and ``keys``)
    keyword arguments when tuning or calibration is on.
    """
    if name not in SUPPORTED_MODELS:
        raise ValueError(f"{name!r} is not supported by the training pipeline; choose from {SUPPORTED_MODELS}")
    base = dict(model_cfg.get(name) or {})
    if tune:
        space = ((model_cfg.get("hyperparameter_search") or {}).get("search_spaces") or {}).get(name, {})
        est = GroupedSearch(name, expand_grid(base, space), inner_splits, random_state)
    else:
        est = RegistryEstimator(name, base, random_state)
    if calibrate:
        est = TemperatureCalibrated(est, inner_splits, random_state)
    return est


def fit_kwargs(estimator, groups: np.ndarray, keys: Optional[np.ndarray] = None) -> Dict[str, Any]:
    """The fit kwargs ``estimator`` understands, sliced by caller."""
    kw = {}
    if _fit_accepts(estimator, "groups"):
        kw["groups"] = groups
    if keys is not None and _fit_accepts(estimator, "keys"):
        kw["keys"] = keys
    return kw
