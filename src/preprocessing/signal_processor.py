"""
Signal Preprocessing Module

Deterministic signal conditioning for vibration analysis.
All operations are configurable and reproducible.

Design Principles:
- No information leakage (statistics computed per-sample)
- Physically motivated filtering (not blind)
- Preserve fault signatures while reducing noise
"""

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np
from scipy import signal


@dataclass
class ProcessingConfig:
    """Configuration for signal preprocessing."""
    
    # DC removal
    remove_dc: bool = True
    
    # Filtering
    apply_bandpass: bool = False
    lowcut: float = 10.0  # Hz
    highcut: float = 5000.0  # Hz
    filter_order: int = 4
    
    # Normalization
    normalize: bool = False
    normalization_method: str = "zscore"  # "zscore", "minmax", "robust"
    
    # Noise floor
    estimate_noise: bool = True
    noise_percentile: float = 10.0  # Lower percentile for noise estimation
    
    # Resampling
    resample: bool = False
    target_fs: Optional[float] = None


class SignalProcessor:
    """
    Vibration signal preprocessor.
    
    Provides deterministic, configurable signal conditioning.
    All parameters must be fixed before processing (no adaptive algorithms).
    
    Example:
        config = ProcessingConfig(remove_dc=True, apply_bandpass=True)
        processor = SignalProcessor(fs=10000, config=config)
        clean_signal = processor.process(raw_signal)
    """
    
    def __init__(
        self,
        fs: float,
        config: Optional[ProcessingConfig] = None,
    ):
        """
        Initialize signal processor.
        
        Args:
            fs: Sampling frequency in Hz
            config: Processing configuration
        """
        self.fs = fs
        self.config = config or ProcessingConfig()
        
        # Pre-compute filter coefficients for reproducibility
        if self.config.apply_bandpass:
            self._design_bandpass_filter()
        
        self._processing_log: Dict = {}
    
    def _design_bandpass_filter(self) -> None:
        """Design Butterworth bandpass filter."""
        nyquist = self.fs / 2
        low = self.config.lowcut / nyquist
        high = self.config.highcut / nyquist
        
        # Ensure valid frequency range
        low = max(0.001, min(low, 0.99))
        high = max(low + 0.01, min(high, 0.99))
        
        self._sos = signal.butter(
            self.config.filter_order,
            [low, high],
            btype='band',
            output='sos'
        )
    
    def remove_dc_offset(self, x: np.ndarray) -> np.ndarray:
        """
        Remove DC component (mean) from signal.
        
        Physical Justification:
            DC offset is sensor-related, not vibration.
            Removing it centers the signal for fair comparison.
        """
        return x - np.mean(x)
    
    def apply_bandpass_filter(self, x: np.ndarray) -> np.ndarray:
        """
        Apply bandpass filter to remove out-of-band noise.
        
        Physical Justification:
            - Low frequencies (< 10 Hz): often drift/sway, not machine vibration
            - High frequencies: sensor noise, aliasing artifacts
            - Passband should cover expected fault frequencies
        
        Uses zero-phase filtering (filtfilt) to avoid phase distortion.
        """
        if not hasattr(self, '_sos'):
            self._design_bandpass_filter()
        
        # Zero-phase filtering
        return signal.sosfiltfilt(self._sos, x)
    
    def normalize_signal(self, x: np.ndarray) -> np.ndarray:
        """
        Normalize signal amplitude.
        
        Methods:
            - zscore: (x - mean) / std - standard normalization
            - minmax: (x - min) / (max - min) - scale to [0, 1]
            - robust: (x - median) / IQR - outlier-resistant
        
        Caution: Normalization removes amplitude information.
        Use only when comparing waveform shapes, not severities.
        """
        method = self.config.normalization_method
        
        if method == "zscore":
            std = np.std(x)
            if std < 1e-10:
                return x - np.mean(x)
            return (x - np.mean(x)) / std
        
        elif method == "minmax":
            x_min, x_max = np.min(x), np.max(x)
            range_val = x_max - x_min
            if range_val < 1e-10:
                return np.zeros_like(x)
            return (x - x_min) / range_val
        
        elif method == "robust":
            median = np.median(x)
            q75, q25 = np.percentile(x, [75, 25])
            iqr = q75 - q25
            if iqr < 1e-10:
                return x - median
            return (x - median) / iqr
        
        else:
            raise ValueError(f"Unknown normalization method: {method}")
    
    def estimate_noise_floor(self, x: np.ndarray) -> float:
        """
        Estimate noise floor from signal.
        
        Uses lower percentile of absolute values as noise estimate.
        This assumes noise is always present and fault events are
        intermittent (higher amplitude).
        
        Returns:
            Estimated RMS noise level
        """
        abs_signal = np.abs(x)
        noise_level = np.percentile(abs_signal, self.config.noise_percentile)
        return noise_level
    
    def compute_snr(self, x: np.ndarray) -> float:
        """
        Estimate Signal-to-Noise Ratio.
        
        Uses RMS as signal power and estimated noise floor.
        
        Returns:
            SNR in dB
        """
        rms = np.sqrt(np.mean(x ** 2))
        noise = self.estimate_noise_floor(x)
        
        if noise < 1e-10:
            return np.inf
        
        snr_linear = rms / noise
        snr_db = 20 * np.log10(snr_linear)
        
        return snr_db
    
    def resample_signal(
        self, x: np.ndarray, target_fs: float
    ) -> np.ndarray:
        """
        Resample signal to target sampling frequency.
        
        Physical Justification:
            Ensures consistent time resolution across all samples.
            Important when combining data from different sources.
        
        Uses polyphase filtering to avoid aliasing.
        """
        if np.isclose(self.fs, target_fs):
            return x
        
        # Compute resampling ratio
        gcd = np.gcd(int(target_fs), int(self.fs))
        up = int(target_fs) // gcd
        down = int(self.fs) // gcd
        
        return signal.resample_poly(x, up, down)
    
    def process(self, x: np.ndarray) -> np.ndarray:
        """
        Apply full preprocessing pipeline.
        
        Order of operations matters:
        1. DC removal (always first)
        2. Resampling (if needed)
        3. Bandpass filtering
        4. Normalization (optional, last)
        
        Args:
            x: Raw vibration signal
            
        Returns:
            Preprocessed signal
        """
        self._processing_log = {"input_length": len(x)}
        
        # Step 1: Remove DC offset
        if self.config.remove_dc:
            x = self.remove_dc_offset(x)
            self._processing_log["dc_removed"] = True
        
        # Step 2: Resample if needed
        if self.config.resample and self.config.target_fs is not None:
            x = self.resample_signal(x, self.config.target_fs)
            self._processing_log["resampled_to"] = self.config.target_fs
        
        # Step 3: Bandpass filter
        if self.config.apply_bandpass:
            x = self.apply_bandpass_filter(x)
            self._processing_log["bandpass"] = (
                self.config.lowcut, self.config.highcut
            )
        
        # Step 4: Estimate noise (before normalization)
        if self.config.estimate_noise:
            self._processing_log["noise_floor"] = self.estimate_noise_floor(x)
            self._processing_log["snr_db"] = self.compute_snr(x)
        
        # Step 5: Normalize (optional)
        if self.config.normalize:
            x = self.normalize_signal(x)
            self._processing_log["normalized"] = self.config.normalization_method
        
        self._processing_log["output_length"] = len(x)
        
        return x
    
    def get_processing_log(self) -> Dict:
        """Return log of applied processing steps."""
        return self._processing_log.copy()


def add_noise(
    x: np.ndarray,
    snr_db: float,
    seed: Optional[int] = None
) -> np.ndarray:
    """
    Add Gaussian noise to signal at specified SNR.
    
    Useful for robustness testing.
    
    Args:
        x: Clean signal
        snr_db: Target SNR in dB
        seed: Random seed for reproducibility
    
    Returns:
        Noisy signal
    """
    if seed is not None:
        np.random.seed(seed)
    
    # Compute signal power
    signal_power = np.mean(x ** 2)
    
    # Compute required noise power
    snr_linear = 10 ** (snr_db / 10)
    noise_power = signal_power / snr_linear
    
    # Generate noise
    noise = np.sqrt(noise_power) * np.random.randn(len(x))
    
    return x + noise


def segment_signal(
    x: np.ndarray,
    window_size: int,
    overlap: float = 0.5,
    pad_mode: str = "reflect"
) -> np.ndarray:
    """
    Segment signal into overlapping windows.
    
    Args:
        x: Input signal
        window_size: Samples per window
        overlap: Overlap fraction (0 to 1)
        pad_mode: Padding mode for incomplete final segment
        
    Returns:
        2D array of shape (n_windows, window_size)
    """
    step = int(window_size * (1 - overlap))
    step = max(1, step)
    
    n_windows = (len(x) - window_size) // step + 1
    
    if n_windows < 1:
        # Pad signal if shorter than window
        x = np.pad(x, (0, window_size - len(x)), mode=pad_mode)
        return x.reshape(1, -1)
    
    windows = np.zeros((n_windows, window_size))
    
    for i in range(n_windows):
        start = i * step
        windows[i] = x[start:start + window_size]
    
    return windows
