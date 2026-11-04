"""
Unified feature extractor orchestrating domain-specific computations.

Ensures deterministic, configurable feature extraction. Parameters normally
come from ``configs/features.yaml`` via :meth:`FeatureExtractor.from_config`.

Per-window pipeline:
    raw window --(record raw mean)--> [optional DC removal] --> time /
    frequency / time-frequency features --> keep configured feature names
"""

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from .frequency_domain import FrequencyDomainFeatures
from .time_domain import TimeDomainFeatures
from .time_frequency import TimeFrequencyFeatures

# Config alias that expands to the per-level wavelet energy columns
_WAVELET_ALIAS = "wavelet_energy_ratios"


@dataclass
class FeatureSet:
    """Container for features and metadata."""

    features: pd.DataFrame
    feature_names: List[str]
    config: Dict


class FeatureExtractor:
    """
    Orchestrates time, frequency, and time-frequency feature extraction.

    Design:
    - Deterministic: all parameters fixed via config
    - Reproducible: ``self.config`` fully describes the extractor
    - Physically meaningful: leverage domain-specific modules

    Args:
        fs: Sampling frequency in Hz (None = normalized frequency).
        window_size: Samples per window.
        step_size: Hop between windows.
        min_length: Signals shorter than this are rejected. Signals between
            ``min_length`` and ``window_size`` become a single window.
        remove_dc: Subtract each window's mean before computing features.
            The ``mean`` feature always reports the raw (pre-removal) level.
        time_features / freq_features / tf_features: Names to keep from each
            domain. ``None`` keeps all; an empty list disables the domain.
        stft_window, stft_overlap, wavelet_levels: Time-frequency parameters.
    """

    def __init__(
        self,
        fs: Optional[float] = None,
        window_size: int = 1024,
        step_size: int = 512,
        min_length: int = 256,
        remove_dc: bool = True,
        time_features: Optional[Sequence[str]] = None,
        freq_features: Optional[Sequence[str]] = None,
        tf_features: Optional[Sequence[str]] = None,
        stft_window: int = 256,
        stft_overlap: int = 128,
        wavelet_levels: int = 4,
    ):
        if window_size <= 0 or step_size <= 0:
            raise ValueError("window_size and step_size must be positive")
        if min_length <= 0 or min_length > window_size:
            raise ValueError("min_length must be in (0, window_size]")

        self.fs = fs  # sampling frequency (Hz), if known
        self.window_size = window_size
        self.step_size = step_size
        self.min_length = min_length
        self.remove_dc = remove_dc

        self.time = TimeDomainFeatures()
        self.freq = FrequencyDomainFeatures(fs=fs)
        self.tf = TimeFrequencyFeatures(
            fs=fs,
            stft_window=stft_window,
            stft_overlap=stft_overlap,
            wavelet_levels=wavelet_levels,
        )

        self._time_keep = self._normalize_names(time_features)
        self._freq_keep = self._normalize_names(freq_features)
        self._tf_keep = self._normalize_names(tf_features, wavelet_levels)

        self.config: Dict[str, Any] = {
            "fs": fs,
            "window_size": window_size,
            "step_size": step_size,
            "min_length": min_length,
            "remove_dc": remove_dc,
            "time_features": None if time_features is None else list(time_features),
            "freq_features": None if freq_features is None else list(freq_features),
            "tf_features": None if tf_features is None else list(tf_features),
            "stft_window": stft_window,
            "stft_overlap": stft_overlap,
            "wavelet_levels": wavelet_levels,
        }

    # ------------------------------------------------------------------
    # Construction from YAML
    # ------------------------------------------------------------------

    @classmethod
    def from_config(cls, cfg: Dict[str, Any]) -> "FeatureExtractor":
        """
        Build from the structure of ``configs/features.yaml``.

        Also accepts a flat dict of constructor kwargs (as stored in
        ``self.config`` / model bundles), which makes round-tripping trivial.
        """
        if "general" not in cfg:
            return cls(**cfg)

        g = cfg.get("general", {}) or {}
        td = cfg.get("time_domain", {}) or {}
        fd = cfg.get("frequency_domain", {}) or {}
        tf = cfg.get("time_frequency", {}) or {}

        def names(section):
            if not section.get("enabled", True):
                return []
            return section.get("features")

        return cls(
            fs=g.get("sampling_frequency"),
            window_size=g.get("window_size", 1024),
            step_size=g.get("step_size", 512),
            min_length=g.get("min_length", 256),
            remove_dc=g.get("remove_dc", True),
            time_features=names(td),
            freq_features=names(fd),
            tf_features=names(tf),
            stft_window=tf.get("stft_window", 256),
            stft_overlap=tf.get("stft_overlap", 128),
            wavelet_levels=tf.get("wavelet_levels", 4),
        )

    @staticmethod
    def _normalize_names(
        names: Optional[Sequence[str]], wavelet_levels: int = 4
    ) -> Optional[List[str]]:
        if names is None:
            return None
        out: List[str] = []
        for n in names:
            if n == _WAVELET_ALIAS:
                out.extend(f"wavelet_energy_l{i}" for i in range(wavelet_levels + 1))
            else:
                out.append(n)
        return out

    @staticmethod
    def _select(feats: Dict[str, float], keep: Optional[List[str]], domain: str) -> Dict[str, float]:
        if keep is None:
            return feats
        missing = [k for k in keep if k not in feats]
        if missing:
            raise KeyError(f"Unknown {domain} feature(s) in config: {missing}")
        return {k: feats[k] for k in keep}

    # ------------------------------------------------------------------
    # Extraction
    # ------------------------------------------------------------------

    def _window_signal(self, x: np.ndarray) -> List[np.ndarray]:
        """
        Fixed-size windowing with fixed step.

        Signals shorter than ``window_size`` (but at least ``min_length``
        samples) are returned as a single whole-signal window rather than
        being dropped, so every input yields at least one feature row.
        Zero-padding is deliberately avoided because it distorts amplitude
        statistics (RMS, kurtosis) and the spectrum.

        Raises:
            ValueError: If the signal is shorter than ``min_length``, contains
                non-finite values, or is constant (a stuck/disconnected
                sensor, not a machine condition).
        """
        x = np.asarray(x, dtype=np.float64)
        if x.ndim != 1:
            raise ValueError(f"Expected a 1D signal, got shape {x.shape}")
        if not np.all(np.isfinite(x)):
            raise ValueError("Signal contains NaN or infinite values")

        n = len(x)
        if n < self.min_length:
            raise ValueError(
                f"Signal too short: {n} samples (minimum {self.min_length})"
            )
        if np.ptp(x) == 0:
            raise ValueError("Signal is constant (zero variance): check the sensor")
        if n < self.window_size:
            return [x]

        windows = []
        for start in range(0, n - self.window_size + 1, self.step_size):
            windows.append(x[start:start + self.window_size])
        return windows

    def extract_window(self, w: np.ndarray) -> Dict[str, float]:
        """Compute the configured features for one window."""
        raw_mean = float(np.mean(w))
        if self.remove_dc:
            w = w - raw_mean

        feats: Dict[str, float] = {}
        if self._time_keep is None or self._time_keep:
            t = self.time.compute_all(w)
            t["mean"] = raw_mean  # always the raw DC level
            feats.update(self._select(t, self._time_keep, "time-domain"))
        if self._freq_keep is None or self._freq_keep:
            feats.update(self._select(self.freq.compute_all(w), self._freq_keep, "frequency-domain"))
        if self._tf_keep is None or self._tf_keep:
            feats.update(self._select(self.tf.compute_all(w), self._tf_keep, "time-frequency"))
        # Higher moments are undefined for a flat window (0/0). Define them as
        # 0 so a locally flat stretch cannot inject NaN into the models.
        return {k: (v if np.isfinite(v) else 0.0) for k, v in feats.items()}

    def extract_from_signal(self, x: np.ndarray) -> FeatureSet:
        """
        Extract features from a single 1D signal using fixed windows.

        Returns a DataFrame with rows per window and columns per feature.
        """
        rows = [self.extract_window(w) for w in self._window_signal(x)]
        df = pd.DataFrame(rows).astype(float)
        return FeatureSet(features=df, feature_names=list(df.columns), config=self.config)

    def extract_triaxial(
        self,
        x: np.ndarray,
        y: np.ndarray,
        z: np.ndarray,
        stats: Sequence[str] = ("mean", "std"),
    ) -> FeatureSet:
        """
        File-level fused features from X, Y and Z signals.

        The axes in this dataset are separate recordings (header timestamps
        differ by minutes), so windows are NOT aligned across axes. Instead
        each axis is reduced to per-file statistics over its windows and the
        results are concatenated into a single row with ``x_/y_/z_``
        prefixes, e.g. ``x_rms__mean``. Column naming matches
        :func:`src.features.aggregation.fuse_axes`.
        """
        parts = []
        for prefix, sig in (("x", x), ("y", y), ("z", z)):
            win = self.extract_from_signal(sig).features
            agg = win.agg(list(stats))  # rows = stats, cols = features
            flat = {
                f"{prefix}_{feat}__{stat}": float(agg.loc[stat, feat])
                for feat in win.columns for stat in stats
            }
            parts.append(flat)
        row = {k: v for p in parts for k, v in p.items()}
        df = pd.DataFrame([row]).fillna(0.0)
        return FeatureSet(features=df, feature_names=list(df.columns), config=self.config)
