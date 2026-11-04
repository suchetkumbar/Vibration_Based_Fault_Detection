"""
Deployable model bundle.

Everything needed to go from a raw 1-D vibration signal to a calibrated
class distribution, in one joblib file:

    signal --FeatureExtractor(extractor_config)--> window features
           --estimator.predict_proba--> window probabilities
           --aggregate (geomean)--> one distribution per signal

It also stores a ``DriftMonitor`` fitted on the training window features
and the provenance needed to reproduce the bundle (feature cache hash, CV
metrics, holdout ids, library versions).
"""

import hashlib
import platform
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import joblib
import numpy as np

from ..features.extractor import FeatureExtractor
from .estimators import aggregate_proba

BUNDLE_FORMAT = 1


@dataclass
class ModelBundle:
    estimator: Any
    model_name: str
    extractor_config: Dict[str, Any]
    feature_names: List[str]
    classes: List[str]
    axes: List[str]                       # axes the model was trained on
    aggregation: str = "geomean"
    drift_monitor: Any = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    format_version: int = BUNDLE_FORMAT

    # -- inference ----------------------------------------------------------

    def extractor(self) -> FeatureExtractor:
        if not hasattr(self, "_extractor"):
            self._extractor = FeatureExtractor(**self.extractor_config)
        return self._extractor

    def window_features(self, signal: Sequence[float]) -> np.ndarray:
        """Window feature matrix in training column order. ValueError on bad input."""
        feats = self.extractor().extract_from_signal(np.asarray(signal, dtype=float)).features
        missing = [c for c in self.feature_names if c not in feats.columns]
        if missing:
            raise ValueError(f"Extractor did not produce features {missing[:5]}")
        return feats[self.feature_names].to_numpy(dtype=float)

    def check_axis(self, axis: Optional[str]) -> Optional[str]:
        """Upper-cased axis, or ValueError if the model was not trained on it."""
        if axis is None:
            return None
        if axis.upper() not in self.axes:
            raise ValueError(f"Model trained on axes {self.axes}; got axis={axis!r}")
        return axis.upper()

    def window_proba(self, signal: Sequence[float], axis: Optional[str] = None):
        """(window features, window probabilities) for one signal."""
        self.check_axis(axis)
        Xw = self.window_features(signal)
        return Xw, self.estimator.predict_proba(Xw)

    def summarize(self, window_proba: np.ndarray) -> Dict[str, Any]:
        """Aggregate window probabilities into one class distribution."""
        _, p = aggregate_proba(window_proba, np.zeros(len(window_proba)), how=self.aggregation)
        p = p[0]
        k = int(np.argmax(p))
        ent = float(-(p * np.log(np.clip(p, 1e-12, 1))).sum() / np.log(len(p)))
        return {
            "predicted_class": self.classes[k],
            "confidence": float(p[k]),
            "probabilities": {c: float(v) for c, v in zip(self.classes, p)},
            "uncertainty": ent,                       # normalised entropy in [0, 1]
            "n_windows": int(len(window_proba)),
        }

    def predict_signal(self, signal: Sequence[float], axis: Optional[str] = None) -> Dict[str, Any]:
        """
        Class distribution for one signal (one axis of one recording).

        Args:
            axis: if given, must be one of the axes the model was trained on.
        """
        Xw, pw = self.window_proba(signal, axis)
        return {**self.summarize(pw), "window_features": Xw}

    def predict_recording(self, signals: Sequence[Sequence[float]],
                          axes: Optional[Sequence[Optional[str]]] = None) -> Dict[str, Any]:
        """
        One distribution for several axes of the same recording: all their
        windows are pooled before aggregation (the "recording (axes fused)"
        level of docs/EVALUATION.md).
        """
        axes = list(axes) if axes is not None else [None] * len(signals)
        if len(axes) != len(signals):
            raise ValueError("signals and axes must have the same length")
        named = [a.upper() for a in axes if a is not None]
        if len(named) != len(set(named)):
            raise ValueError(f"Duplicate axes in one recording: {named}")
        pws = [self.window_proba(s, a)[1] for s, a in zip(signals, axes)]
        return self.summarize(np.vstack(pws))

    # -- persistence --------------------------------------------------------

    def save(self, path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.__dict__.pop("_extractor", None)
        joblib.dump(self, path, compress=3)
        return path

    @staticmethod
    def load(path) -> "ModelBundle":
        obj = joblib.load(path)
        if not isinstance(obj, ModelBundle):
            raise TypeError(f"{path} is not a ModelBundle (got {type(obj).__name__})")
        if obj.format_version != BUNDLE_FORMAT:
            raise ValueError(f"Bundle format {obj.format_version} != supported {BUNDLE_FORMAT}")
        return obj


def file_sha1(path, length: int = 12) -> str:
    h = hashlib.sha1(Path(path).read_bytes()).hexdigest()
    return h[:length]


def library_versions() -> Dict[str, str]:
    import pandas
    import scipy
    import sklearn

    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pandas.__version__,
        "scipy": scipy.__version__,
        "scikit-learn": sklearn.__version__,
    }
