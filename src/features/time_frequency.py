"""
Time-Frequency Domain Feature Extraction

Features capturing non-stationary and transient behavior.
Critical for detecting faults that evolve over time within a signal.

Physical Justification:
- STFT: Short-term spectral changes (transient faults)
- Wavelets: Multi-resolution analysis (impulsive events)
- Spectral flux: Non-stationarity indicator
"""

from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy import signal
from scipy.fft import fft


class TimeFrequencyFeatures:
    """
    Compute time-frequency features from vibration signals.
    
    These features capture:
    - Transient events (impacts, rubs)
    - Non-stationary behavior
    - Multi-scale energy distribution
    """
    
    def __init__(
        self,
        fs: Optional[float] = None,
        stft_window: int = 256,
        stft_overlap: int = 128,
        wavelet_levels: int = 4,
    ):
        """
        Initialize time-frequency feature extractor.
        
        Args:
            fs: Sampling frequency (Hz)
            stft_window: STFT window size
            stft_overlap: STFT overlap samples
            wavelet_levels: Number of wavelet decomposition levels
        """
        self.fs = fs if fs is not None else 1.0
        self.stft_window = stft_window
        self.stft_overlap = stft_overlap
        self.wavelet_levels = wavelet_levels
    
    def _compute_stft(
        self, x: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Compute Short-Time Fourier Transform.
        
        Returns:
            Tuple of (frequencies, times, STFT magnitude)
        """
        f, t, Zxx = signal.stft(
            x,
            fs=self.fs,
            window='hann',
            nperseg=min(self.stft_window, len(x) // 2),
            noverlap=min(self.stft_overlap, len(x) // 4),
        )
        return f, t, np.abs(Zxx)
    
    def stft_entropy(self, x: np.ndarray) -> float:
        """
        STFT Entropy - temporal spectral disorder.
        
        Physical Meaning:
            Measures how uniformly energy is distributed across
            time-frequency bins. High entropy indicates complex,
            non-periodic behavior.
        
        Fault Sensitivity:
            - Transient faults: variable entropy over time
            - Steady faults: low entropy (consistent pattern)
        
        Formula: -Σ(p·log(p)) over time-frequency bins
        """
        _, _, Zxx = self._compute_stft(x)
        
        # Flatten and normalize
        energy = Zxx.flatten() ** 2
        total = np.sum(energy)
        
        if total < 1e-10:
            return 0.0
        
        p = energy / total
        p = np.maximum(p, 1e-10)
        
        entropy = -np.sum(p * np.log2(p))
        
        # Normalize
        max_entropy = np.log2(len(p))
        if max_entropy > 0:
            entropy /= max_entropy
        
        return entropy
    
    def spectral_flux(self, x: np.ndarray) -> float:
        """
        Spectral Flux - frame-to-frame spectral change.
        
        Physical Meaning:
            Measures how much the spectrum changes over time.
            High flux indicates non-stationary behavior.
        
        Fault Sensitivity:
            - Transient impacts: high flux spikes
            - Steady operation: low flux
            - Cracking: periodic flux increases
        
        Formula: mean(||S(t) - S(t-1)||²)
        """
        _, _, Zxx = self._compute_stft(x)
        
        if Zxx.shape[1] < 2:
            return 0.0
        
        # Compute frame-to-frame differences
        diff = np.diff(Zxx, axis=1)
        flux = np.mean(np.sum(diff ** 2, axis=0))
        
        return flux
    
    def spectral_flux_std(self, x: np.ndarray) -> float:
        """
        Standard deviation of spectral flux.
        
        Physical Meaning:
            Variability in spectral changes. High std indicates
            irregular transient events.
        """
        _, _, Zxx = self._compute_stft(x)
        
        if Zxx.shape[1] < 2:
            return 0.0
        
        diff = np.diff(Zxx, axis=1)
        frame_flux = np.sum(diff ** 2, axis=0)
        
        return np.std(frame_flux)
    
    def temporal_energy_std(self, x: np.ndarray) -> float:
        """
        Standard deviation of energy across time frames.
        
        Physical Meaning:
            Measures energy fluctuation over time.
            High values indicate amplitude modulation or impacts.
        """
        _, _, Zxx = self._compute_stft(x)
        
        # Sum energy per time frame
        frame_energy = np.sum(Zxx ** 2, axis=0)
        
        return np.std(frame_energy)
    
    def temporal_energy_skewness(self, x: np.ndarray) -> float:
        """
        Skewness of temporal energy distribution.
        
        Physical Meaning:
            Indicates if high-energy events are clustered
            or distributed.
        """
        from scipy.stats import skew
        
        _, _, Zxx = self._compute_stft(x)
        frame_energy = np.sum(Zxx ** 2, axis=0)
        
        if len(frame_energy) < 3:
            return 0.0
        
        return skew(frame_energy)
    
    def _wavelet_packet_decomposition(
        self, x: np.ndarray
    ) -> List[np.ndarray]:
        """
        Simple wavelet packet decomposition using filter banks.
        
        Uses Haar-like filters for computational efficiency.
        Returns coefficients at each level.
        """
        coefficients = []
        current = x.copy()
        
        for level in range(self.wavelet_levels):
            n = len(current)
            if n < 4:
                break
            
            # Simple low-pass (approximation) and high-pass (detail)
            # Using moving average and difference
            n_half = n // 2
            
            # Approximation (low-pass)
            approx = np.zeros(n_half)
            for i in range(n_half):
                approx[i] = (current[2*i] + current[2*i + 1]) / np.sqrt(2)
            
            # Detail (high-pass)
            detail = np.zeros(n_half)
            for i in range(n_half):
                detail[i] = (current[2*i] - current[2*i + 1]) / np.sqrt(2)
            
            coefficients.append(detail)
            current = approx
        
        coefficients.append(current)  # Final approximation
        return coefficients
    
    def wavelet_energy_ratio(self, x: np.ndarray) -> Dict[str, float]:
        """
        Energy distribution across wavelet levels.
        
        Physical Meaning:
            Shows how energy is distributed across frequency bands.
            Each level represents a different frequency range.
        
        Fault Sensitivity:
            - Bearing faults: energy in high-frequency bands
            - Unbalance: energy in low-frequency bands
        """
        coeffs = self._wavelet_packet_decomposition(x)
        
        # Compute energy per level
        energies = [np.sum(c ** 2) for c in coeffs]
        total_energy = sum(energies)
        
        if total_energy < 1e-10:
            return {f"wavelet_energy_l{i}": 0.0 for i in range(len(coeffs))}
        
        ratios = {}
        for i, e in enumerate(energies):
            ratios[f"wavelet_energy_l{i}"] = e / total_energy
        
        return ratios
    
    def wavelet_entropy(self, x: np.ndarray) -> float:
        """
        Wavelet Entropy - disorder in wavelet domain.
        
        Physical Meaning:
            Measures how uniformly energy is distributed across
            wavelet levels. Similar to spectral entropy but in
            multi-resolution domain.
        """
        coeffs = self._wavelet_packet_decomposition(x)
        energies = np.array([np.sum(c ** 2) for c in coeffs])
        
        total = np.sum(energies)
        if total < 1e-10:
            return 0.0
        
        p = energies / total
        p = np.maximum(p, 1e-10)
        
        entropy = -np.sum(p * np.log2(p))
        max_entropy = np.log2(len(p))
        
        if max_entropy > 0:
            entropy /= max_entropy
        
        return entropy
    
    def instantaneous_frequency_mean(self, x: np.ndarray) -> float:
        """
        Mean instantaneous frequency via analytic signal.
        
        Physical Meaning:
            Average frequency content accounting for amplitude
            modulation. More accurate than spectral centroid for
            FM signals.
        """
        # Compute analytic signal
        analytic = signal.hilbert(x)
        
        # Instantaneous phase
        phase = np.unwrap(np.angle(analytic))
        
        # Instantaneous frequency (derivative of phase)
        inst_freq = np.diff(phase) * self.fs / (2 * np.pi)
        
        # Filter out unrealistic values
        inst_freq = inst_freq[np.abs(inst_freq) < self.fs / 2]
        
        if len(inst_freq) == 0:
            return 0.0
        
        return np.mean(np.abs(inst_freq))
    
    def instantaneous_frequency_std(self, x: np.ndarray) -> float:
        """
        Standard deviation of instantaneous frequency.
        
        Physical Meaning:
            Frequency modulation depth. High std indicates
            varying frequency content (speed fluctuation or faults).
        """
        analytic = signal.hilbert(x)
        phase = np.unwrap(np.angle(analytic))
        inst_freq = np.diff(phase) * self.fs / (2 * np.pi)
        inst_freq = inst_freq[np.abs(inst_freq) < self.fs / 2]
        
        if len(inst_freq) == 0:
            return 0.0
        
        return np.std(np.abs(inst_freq))
    
    def envelope_rms(self, x: np.ndarray) -> float:
        """
        RMS of signal envelope (Hilbert amplitude).
        
        Physical Meaning:
            Overall amplitude modulation level.
            High for signals with impacts or beats.
        """
        analytic = signal.hilbert(x)
        envelope = np.abs(analytic)
        return np.sqrt(np.mean(envelope ** 2))
    
    def envelope_kurtosis(self, x: np.ndarray) -> float:
        """
        Kurtosis of signal envelope.
        
        Physical Meaning:
            Impulsiveness in the demodulated signal.
            Better for detecting periodic impacts masked
            by other vibrations.
        
        This is the basis of envelope analysis commonly
        used in bearing fault detection.
        """
        from scipy.stats import kurtosis
        
        analytic = signal.hilbert(x)
        envelope = np.abs(analytic)
        
        return kurtosis(envelope, fisher=True)
    
    def compute_all(self, x: np.ndarray) -> Dict[str, float]:
        """
        Compute all time-frequency features.
        
        Args:
            x: 1D acceleration signal
            
        Returns:
            Dictionary of feature_name -> value
        """
        features = {
            "stft_entropy": self.stft_entropy(x),
            "spectral_flux": self.spectral_flux(x),
            "spectral_flux_std": self.spectral_flux_std(x),
            "temporal_energy_std": self.temporal_energy_std(x),
            "temporal_energy_skewness": self.temporal_energy_skewness(x),
            "wavelet_entropy": self.wavelet_entropy(x),
            "inst_freq_mean": self.instantaneous_frequency_mean(x),
            "inst_freq_std": self.instantaneous_frequency_std(x),
            "envelope_rms": self.envelope_rms(x),
            "envelope_kurtosis": self.envelope_kurtosis(x),
        }
        
        # Add wavelet energy ratios
        wavelet_ratios = self.wavelet_energy_ratio(x)
        features.update(wavelet_ratios)
        
        return features
    
    @staticmethod
    def get_feature_descriptions() -> Dict[str, str]:
        """Return human-readable descriptions for each feature."""
        return {
            "stft_entropy": "Disorder in time-frequency representation",
            "spectral_flux": "Mean frame-to-frame spectral change",
            "spectral_flux_std": "Variability of spectral changes",
            "temporal_energy_std": "Energy fluctuation across time",
            "temporal_energy_skewness": "Asymmetry of energy distribution",
            "wavelet_entropy": "Disorder in wavelet domain",
            "inst_freq_mean": "Average instantaneous frequency",
            "inst_freq_std": "Frequency modulation depth",
            "envelope_rms": "Amplitude modulation level",
            "envelope_kurtosis": "Impulsiveness of envelope (bearing indicator)",
            "wavelet_energy_l0": "Energy ratio in highest frequency band",
            "wavelet_energy_l1": "Energy ratio in high-mid frequency band",
            "wavelet_energy_l2": "Energy ratio in mid-low frequency band",
            "wavelet_energy_l3": "Energy ratio in low frequency band",
            "wavelet_energy_l4": "Energy ratio in lowest frequency band (approx)",
        }
