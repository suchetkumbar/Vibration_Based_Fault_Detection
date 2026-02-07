"""
Frequency-Domain Feature Extraction

Spectral features computed from FFT of vibration signals.
Critical for identifying fault-specific frequency signatures.

Physical Justification:
- Rotating machinery faults manifest at characteristic frequencies
- Misalignment: 1X and 2X shaft frequency harmonics
- Bearing faults: BPFO, BPFI, BSF, FTF frequencies
- Gear faults: mesh frequency and sidebands
"""

from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy import signal
from scipy.fft import fft, fftfreq


class FrequencyDomainFeatures:
    """
    Compute frequency-domain features from vibration signals.
    
    All features derived from single-sided amplitude spectrum.
    Designed for:
    - Fault-frequency identification
    - Spectral shape characterization
    - Harmonic content analysis
    """
    
    def __init__(self, fs: Optional[float] = None):
        """
        Initialize with optional sampling frequency.
        
        Args:
            fs: Sampling frequency in Hz. If None, features are
                computed in normalized frequency (0 to 0.5).
        """
        self.fs = fs
    
    def _compute_spectrum(
        self, x: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Compute single-sided amplitude spectrum.
        
        Returns:
            Tuple of (frequencies, amplitudes)
        """
        n = len(x)
        
        # Apply Hanning window to reduce spectral leakage
        window = np.hanning(n)
        x_windowed = x * window
        
        # Compute FFT
        X = fft(x_windowed)
        
        # Single-sided spectrum (positive frequencies only)
        n_half = n // 2
        amplitudes = (2.0 / n) * np.abs(X[:n_half])
        
        if self.fs is not None:
            frequencies = fftfreq(n, 1.0 / self.fs)[:n_half]
        else:
            frequencies = fftfreq(n, 1.0)[:n_half]
        
        return frequencies, amplitudes
    
    def _compute_psd(
        self, x: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Compute Power Spectral Density using Welch's method.
        
        More robust than raw FFT for noisy signals.
        """
        fs = self.fs if self.fs is not None else 1.0
        frequencies, psd = signal.welch(
            x, fs=fs, nperseg=min(256, len(x) // 4),
            noverlap=None, scaling='density'
        )
        return frequencies, psd
    
    def spectral_centroid(self, x: np.ndarray) -> float:
        """
        Spectral Centroid - "center of mass" of spectrum.
        
        Physical Meaning:
            Indicates where most spectral energy is concentrated.
            Higher centroid = higher frequency content.
        
        Fault Sensitivity:
            - Wear: may shift centroid (broadband noise)
            - Speed changes: shifts centroid proportionally
        
        Formula: Σ(f·A(f)) / Σ(A(f))
        """
        freqs, amps = self._compute_spectrum(x)
        
        total_amp = np.sum(amps)
        if total_amp < 1e-10:
            return 0.0
        
        return np.sum(freqs * amps) / total_amp
    
    def spectral_spread(self, x: np.ndarray) -> float:
        """
        Spectral Spread - standard deviation around centroid.
        
        Physical Meaning:
            Bandwidth of vibration energy. Narrow spread indicates
            tonal content; wide spread indicates broadband noise.
        
        Fault Sensitivity:
            - Wear: increases spread (broadband)
            - Misalignment: concentrated harmonics (lower spread)
        
        Formula: sqrt(Σ((f - centroid)²·A(f)) / Σ(A(f)))
        """
        freqs, amps = self._compute_spectrum(x)
        centroid = self.spectral_centroid(x)
        
        total_amp = np.sum(amps)
        if total_amp < 1e-10:
            return 0.0
        
        variance = np.sum(((freqs - centroid) ** 2) * amps) / total_amp
        return np.sqrt(variance)
    
    def spectral_skewness(self, x: np.ndarray) -> float:
        """
        Spectral Skewness - asymmetry of spectral distribution.
        
        Physical Meaning:
            Indicates if energy is skewed toward low or high frequencies.
        """
        freqs, amps = self._compute_spectrum(x)
        centroid = self.spectral_centroid(x)
        spread = self.spectral_spread(x)
        
        if spread < 1e-10:
            return 0.0
        
        total_amp = np.sum(amps)
        if total_amp < 1e-10:
            return 0.0
        
        skew = np.sum(((freqs - centroid) ** 3) * amps) / (total_amp * spread ** 3)
        return skew
    
    def spectral_kurtosis(self, x: np.ndarray) -> float:
        """
        Spectral Kurtosis - "peakedness" of spectral distribution.
        
        Physical Meaning:
            High kurtosis indicates energy concentrated in narrow bands.
            Low kurtosis indicates flat/broadband spectrum.
        
        Note: Different from time-domain kurtosis. This describes
        the shape of the spectrum, not the signal itself.
        """
        freqs, amps = self._compute_spectrum(x)
        centroid = self.spectral_centroid(x)
        spread = self.spectral_spread(x)
        
        if spread < 1e-10:
            return 0.0
        
        total_amp = np.sum(amps)
        if total_amp < 1e-10:
            return 0.0
        
        kurt = np.sum(((freqs - centroid) ** 4) * amps) / (total_amp * spread ** 4)
        return kurt - 3  # Excess kurtosis
    
    def spectral_rolloff(self, x: np.ndarray, threshold: float = 0.85) -> float:
        """
        Spectral Rolloff - frequency below which threshold% of energy lies.
        
        Physical Meaning:
            Indicates the bandwidth containing most energy.
            Used to distinguish tonal vs. noisy content.
        
        Args:
            threshold: Cumulative energy threshold (default 85%)
        """
        freqs, amps = self._compute_spectrum(x)
        
        cumsum = np.cumsum(amps)
        total = cumsum[-1]
        
        if total < 1e-10:
            return 0.0
        
        rolloff_idx = np.searchsorted(cumsum, threshold * total)
        rolloff_idx = min(rolloff_idx, len(freqs) - 1)
        
        return freqs[rolloff_idx]
    
    def spectral_flatness(self, x: np.ndarray) -> float:
        """
        Spectral Flatness (Wiener entropy) - tonality measure.
        
        Physical Meaning:
            Ratio of geometric to arithmetic mean of spectrum.
            - 1.0 = white noise (flat spectrum)
            - 0.0 = pure tone (single frequency)
        
        Fault Sensitivity:
            - Wear: increases flatness (noise-like)
            - Misalignment: decreases flatness (harmonic)
        
        Formula: exp(mean(log(S))) / mean(S)
        """
        _, amps = self._compute_spectrum(x)
        
        # Avoid log(0)
        amps = np.maximum(amps, 1e-10)
        
        geometric_mean = np.exp(np.mean(np.log(amps)))
        arithmetic_mean = np.mean(amps)
        
        if arithmetic_mean < 1e-10:
            return 0.0
        
        return geometric_mean / arithmetic_mean
    
    def spectral_entropy(self, x: np.ndarray) -> float:
        """
        Spectral Entropy - disorder/complexity of spectrum.
        
        Physical Meaning:
            High entropy = uniform spectral distribution
            Low entropy = energy concentrated in few frequencies
        
        Fault Sensitivity:
            - Normal: moderate entropy (some harmonics)
            - Wear: high entropy (broadband)
            - Strong resonance: low entropy
        
        Formula: -Σ(p·log(p)) where p = normalized spectrum
        """
        _, amps = self._compute_spectrum(x)
        
        # Normalize to probability distribution
        total = np.sum(amps)
        if total < 1e-10:
            return 0.0
        
        p = amps / total
        p = np.maximum(p, 1e-10)  # Avoid log(0)
        
        entropy = -np.sum(p * np.log2(p))
        
        # Normalize by maximum possible entropy
        max_entropy = np.log2(len(p))
        if max_entropy > 0:
            entropy /= max_entropy
        
        return entropy
    
    def dominant_frequency(self, x: np.ndarray) -> float:
        """
        Dominant Frequency - frequency with maximum amplitude.
        
        Physical Meaning:
            Primary excitation frequency. Often corresponds to
            shaft rotation speed (1X) or fault frequency.
        
        Fault Sensitivity:
            - Unbalance: dominant at 1X
            - Misalignment: dominant at 1X or 2X
        """
        freqs, amps = self._compute_spectrum(x)
        
        if len(amps) == 0 or np.max(amps) < 1e-10:
            return 0.0
        
        return freqs[np.argmax(amps)]
    
    def dominant_frequency_magnitude(self, x: np.ndarray) -> float:
        """Amplitude at dominant frequency."""
        _, amps = self._compute_spectrum(x)
        return np.max(amps) if len(amps) > 0 else 0.0
    
    def band_energy_ratio(
        self, 
        x: np.ndarray, 
        low: float, 
        high: float
    ) -> float:
        """
        Energy ratio in specified frequency band.
        
        Physical Meaning:
            Fraction of total energy in a frequency range.
            Useful for monitoring fault-specific bands.
        
        Args:
            low: Lower frequency bound
            high: Upper frequency bound
        """
        freqs, amps = self._compute_spectrum(x)
        
        total_energy = np.sum(amps ** 2)
        if total_energy < 1e-10:
            return 0.0
        
        mask = (freqs >= low) & (freqs <= high)
        band_energy = np.sum(amps[mask] ** 2)
        
        return band_energy / total_energy
    
    def harmonic_ratio(self, x: np.ndarray, n_harmonics: int = 5) -> float:
        """
        Harmonic-to-Noise Ratio.
        
        Physical Meaning:
            Ratio of energy in harmonics to total energy.
            High ratio indicates periodic/tonal content.
        
        Fault Sensitivity:
            - Misalignment: high ratio (strong harmonics)
            - Wear: low ratio (noise dominates)
        """
        freqs, amps = self._compute_spectrum(x)
        
        if len(amps) == 0:
            return 0.0
        
        # Find fundamental frequency
        f0_idx = np.argmax(amps)
        f0 = freqs[f0_idx]
        
        if f0 < 1e-10:
            return 0.0
        
        # Sum energy at harmonics
        harmonic_energy = 0.0
        freq_resolution = freqs[1] - freqs[0] if len(freqs) > 1 else 1.0
        tolerance = freq_resolution * 2
        
        for n in range(1, n_harmonics + 1):
            target_freq = n * f0
            idx = np.argmin(np.abs(freqs - target_freq))
            if np.abs(freqs[idx] - target_freq) < tolerance:
                harmonic_energy += amps[idx] ** 2
        
        total_energy = np.sum(amps ** 2)
        if total_energy < 1e-10:
            return 0.0
        
        return harmonic_energy / total_energy
    
    def mean_frequency(self, x: np.ndarray) -> float:
        """
        Mean Frequency from PSD.
        
        More robust version of spectral centroid using Welch PSD.
        """
        freqs, psd = self._compute_psd(x)
        
        total = np.sum(psd)
        if total < 1e-10:
            return 0.0
        
        return np.sum(freqs * psd) / total
    
    def median_frequency(self, x: np.ndarray) -> float:
        """
        Median Frequency - frequency dividing PSD into equal halves.
        
        More robust to outliers than mean frequency.
        """
        freqs, psd = self._compute_psd(x)
        
        cumsum = np.cumsum(psd)
        total = cumsum[-1]
        
        if total < 1e-10:
            return 0.0
        
        median_idx = np.searchsorted(cumsum, total / 2)
        median_idx = min(median_idx, len(freqs) - 1)
        
        return freqs[median_idx]
    
    def peak_frequency_count(
        self, x: np.ndarray, 
        prominence: float = 0.1,
        max_peaks: int = 10
    ) -> int:
        """
        Count of significant spectral peaks.
        
        Physical Meaning:
            Number of distinct frequency components.
            Many peaks may indicate complex fault patterns.
        """
        _, amps = self._compute_spectrum(x)
        
        peaks, properties = signal.find_peaks(
            amps, prominence=prominence * np.max(amps)
        )
        
        return min(len(peaks), max_peaks)
    
    def compute_all(self, x: np.ndarray) -> Dict[str, float]:
        """
        Compute all frequency-domain features.
        
        Args:
            x: 1D acceleration signal
            
        Returns:
            Dictionary of feature_name -> value
        """
        return {
            "spectral_centroid": self.spectral_centroid(x),
            "spectral_spread": self.spectral_spread(x),
            "spectral_skewness": self.spectral_skewness(x),
            "spectral_kurtosis": self.spectral_kurtosis(x),
            "spectral_rolloff": self.spectral_rolloff(x),
            "spectral_flatness": self.spectral_flatness(x),
            "spectral_entropy": self.spectral_entropy(x),
            "dominant_frequency": self.dominant_frequency(x),
            "dominant_freq_magnitude": self.dominant_frequency_magnitude(x),
            "harmonic_ratio": self.harmonic_ratio(x),
            "mean_frequency": self.mean_frequency(x),
            "median_frequency": self.median_frequency(x),
            "peak_count": self.peak_frequency_count(x),
        }
    
    @staticmethod
    def get_feature_descriptions() -> Dict[str, str]:
        """Return human-readable descriptions for each feature."""
        return {
            "spectral_centroid": "Center of mass of spectrum - average frequency",
            "spectral_spread": "Bandwidth of spectral energy distribution",
            "spectral_skewness": "Asymmetry of spectral distribution",
            "spectral_kurtosis": "Peakedness of spectral distribution",
            "spectral_rolloff": "Frequency containing 85% of energy",
            "spectral_flatness": "Tonality measure (1=noise, 0=tone)",
            "spectral_entropy": "Spectral disorder/complexity",
            "dominant_frequency": "Frequency with maximum amplitude",
            "dominant_freq_magnitude": "Amplitude at dominant frequency",
            "harmonic_ratio": "Energy in harmonics vs total",
            "mean_frequency": "Mean frequency from PSD",
            "median_frequency": "Median frequency from PSD",
            "peak_count": "Number of significant spectral peaks",
        }
