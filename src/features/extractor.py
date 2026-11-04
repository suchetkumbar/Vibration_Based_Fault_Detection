"""
Unified feature extractor orchestrating domain-specific computations.

Ensures deterministic, vectorized, and configurable feature extraction.
Includes physical justifications in docstrings for interpretability.
"""

from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from .time_domain import TimeDomainFeatures
from .frequency_domain import FrequencyDomainFeatures
from .time_frequency import TimeFrequencyFeatures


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
    - Deterministic: all parameters must be fixed via config
    - Reproducible: store config alongside features
    - Physically meaningful: leverage domain-specific modules
    """

    def __init__(
        self,
        fs: Optional[float] = None,
        window_size: int = 2048,
        step_size: int = 1024,
        time_cfg: Optional[Dict] = None,
        freq_cfg: Optional[Dict] = None,
        tf_cfg: Optional[Dict] = None,
        min_length: int = 256,
    ):
        if window_size <= 0 or step_size <= 0:
            raise ValueError("window_size and step_size must be positive")
        if min_length <= 0 or min_length > window_size:
            raise ValueError("min_length must be in (0, window_size]")

        self.fs = fs  # sampling frequency (Hz), if known
        self.window_size = window_size
        self.step_size = step_size
        self.min_length = min_length
        
        self.time = TimeDomainFeatures()
        self.freq = FrequencyDomainFeatures(fs=fs)
        self.tf = TimeFrequencyFeatures(fs=fs)
        
        self.config = {
            "fs": fs,
            "window_size": window_size,
            "step_size": step_size,
            "min_length": min_length,
            "time_cfg": time_cfg or {},
            "freq_cfg": freq_cfg or {},
            "tf_cfg": tf_cfg or {},
        }

    def _window_signal(self, x: np.ndarray) -> List[np.ndarray]:
        """
        Fixed-size windowing with fixed step.

        Signals shorter than ``window_size`` (but at least ``min_length``
        samples) are returned as a single whole-signal window rather than
        being dropped, so every input yields at least one feature row.
        Zero-padding is deliberately avoided because it distorts amplitude
        statistics (RMS, kurtosis) and the spectrum.

        Raises:
            ValueError: If the signal is shorter than ``min_length`` or
                contains non-finite values.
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
        if n < self.window_size:
            return [x]

        windows = []
        for start in range(0, n - self.window_size + 1, self.step_size):
            windows.append(x[start:start + self.window_size])
        return windows

    def extract_from_signal(self, x: np.ndarray) -> FeatureSet:
        """
        Extract features from a single 1D signal using fixed windows.
        
        Returns a DataFrame with rows per window and columns per feature.
        """
        windows = self._window_signal(x)
        rows = []
        
        for w in windows:
            feats = {}
            feats.update(self.time.compute_all(w))
            feats.update(self.freq.compute_all(w))
            feats.update(self.tf.compute_all(w))
            rows.append(feats)
        
        df = pd.DataFrame(rows)
        return FeatureSet(features=df, feature_names=list(df.columns), config=self.config)

    def extract_triaxial(self, x: np.ndarray, y: np.ndarray, z: np.ndarray) -> FeatureSet:
        """
        Extract features from tri-axial signals and append axis-specific prefixes.
        Includes cross-axis coupling indicators (e.g., RMS vector magnitude).
        """
        fs_x = self.extract_from_signal(x).features.add_prefix("x_")
        fs_y = self.extract_from_signal(y).features.add_prefix("y_")
        fs_z = self.extract_from_signal(z).features.add_prefix("z_")
        
        # Cross-axis magnitude feature (per window alignment)
        n = min(len(fs_x), len(fs_y), len(fs_z))
        fs_x = fs_x.iloc[:n]
        fs_y = fs_y.iloc[:n]
        fs_z = fs_z.iloc[:n]
        
        vm = np.sqrt(
            fs_x["x_rms"]**2 + fs_y["y_rms"]**2 + fs_z["z_rms"]**2
        )
        cross = pd.DataFrame({"vm_rms": vm})
        
        df = pd.concat([fs_x.reset_index(drop=True), fs_y.reset_index(drop=True), fs_z.reset_index(drop=True), cross], axis=1)
        return FeatureSet(features=df, feature_names=list(df.columns), config=self.config)
