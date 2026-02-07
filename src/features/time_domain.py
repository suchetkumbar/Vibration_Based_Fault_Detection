"""
Time-Domain Feature Extraction

Statistical features computed directly from the acceleration waveform.
Each feature has a physical interpretation relevant to fault diagnosis.

Physical Justification Reference:
- RMS: Overall vibration energy (ISO 10816 severity metric)
- Kurtosis: Impulsiveness indicator (critical for bearing faults)
- Crest Factor: Peak-to-RMS ratio (impact detection)
- Skewness: Asymmetry (rubbing, misalignment)
"""

from typing import Dict

import numpy as np
from scipy import stats


class TimeDomainFeatures:
    """
    Compute time-domain statistical features from vibration signals.
    
    All features are computed on raw acceleration values (m/s²).
    Features are designed to be:
    - Amplitude-invariant where appropriate (normalized ratios)
    - Sensitive to specific fault signatures
    - Computationally efficient (vectorized numpy)
    """
    
    @staticmethod
    def rms(x: np.ndarray) -> float:
        """
        Root Mean Square - overall vibration energy.
        
        Physical Meaning:
            Proportional to vibration power. Primary severity indicator
            per ISO 10816. Increases with most fault types.
        
        Fault Sensitivity:
            - General: increases with unbalance, misalignment, looseness
            - Less sensitive to early bearing faults (localized impacts)
        
        Formula: sqrt(mean(x²))
        """
        return np.sqrt(np.mean(x ** 2))
    
    @staticmethod
    def peak(x: np.ndarray) -> float:
        """
        Peak amplitude (maximum absolute value).
        
        Physical Meaning:
            Maximum instantaneous acceleration. Sensitive to
            impact events and transient excitations.
        
        Fault Sensitivity:
            - High for bearing defects (localized impacts)
            - High for gear tooth faults
        """
        return np.max(np.abs(x))
    
    @staticmethod
    def peak_to_peak(x: np.ndarray) -> float:
        """
        Peak-to-Peak amplitude.
        
        Physical Meaning:
            Total excursion range. Indicates maximum displacement
            potential (via double integration context).
        
        Fault Sensitivity:
            - Mechanical looseness
            - Large unbalance
        
        Formula: max(x) - min(x)
        """
        return np.max(x) - np.min(x)
    
    @staticmethod
    def crest_factor(x: np.ndarray) -> float:
        """
        Crest Factor - ratio of peak to RMS.
        
        Physical Meaning:
            Measures "spikiness" of waveform. High values indicate
            impulsive events against a lower energy background.
        
        Fault Sensitivity:
            - Early bearing faults: HIGH (isolated impacts)
            - Advanced bearing faults: DECREASES (continuous damage)
            - Normal operation: ~3 for Gaussian noise
        
        Formula: peak / RMS
        
        Note: This is a KEY early fault indicator that decreases
        as damage spreads and becomes continuous.
        """
        rms_val = TimeDomainFeatures.rms(x)
        if rms_val < 1e-10:
            return 0.0
        return TimeDomainFeatures.peak(x) / rms_val
    
    @staticmethod
    def kurtosis(x: np.ndarray) -> float:
        """
        Kurtosis - fourth standardized moment (excess kurtosis).
        
        Physical Meaning:
            Measures tail heaviness of distribution. High kurtosis
            indicates presence of outliers/impacts.
        
        Fault Sensitivity:
            - **CRITICAL for bearing faults**: spalling creates impacts
            - Early bearing defects: kurtosis >> 3
            - Cracking: increases due to periodic impacts
            - Gaussian noise baseline: ~3
        
        Formula: E[(x-μ)⁴]/σ⁴ - 3 (Fisher definition, excess)
        
        This is one of the most important features for bearing
        fault detection in vibration analysis.
        """
        return stats.kurtosis(x, fisher=True)
    
    @staticmethod
    def skewness(x: np.ndarray) -> float:
        """
        Skewness - third standardized moment.
        
        Physical Meaning:
            Measures asymmetry of distribution. Non-zero skewness
            indicates directional bias in vibration.
        
        Fault Sensitivity:
            - Rubbing faults: asymmetric contact
            - Misalignment: can cause directional bias
            - Normal operation: ~0 (symmetric)
        
        Formula: E[(x-μ)³]/σ³
        """
        return stats.skew(x)
    
    @staticmethod
    def shape_factor(x: np.ndarray) -> float:
        """
        Shape Factor - RMS to mean absolute value ratio.
        
        Physical Meaning:
            Characterizes waveform shape independent of amplitude.
            For sinusoid: 1.11, for Gaussian: 1.25.
        
        Fault Sensitivity:
            - Changes indicate waveform distortion
            - Useful for distinguishing fault types
        
        Formula: RMS / mean(|x|)
        """
        mean_abs = np.mean(np.abs(x))
        if mean_abs < 1e-10:
            return 0.0
        return TimeDomainFeatures.rms(x) / mean_abs
    
    @staticmethod
    def impulse_factor(x: np.ndarray) -> float:
        """
        Impulse Factor - peak to mean absolute value ratio.
        
        Physical Meaning:
            Similar to crest factor but normalized by mean absolute.
            More sensitive to impulsive content.
        
        Fault Sensitivity:
            - Bearing faults with periodic impacts
            - Gear tooth damage
        
        Formula: peak / mean(|x|)
        """
        mean_abs = np.mean(np.abs(x))
        if mean_abs < 1e-10:
            return 0.0
        return TimeDomainFeatures.peak(x) / mean_abs
    
    @staticmethod
    def clearance_factor(x: np.ndarray) -> float:
        """
        Clearance Factor - peak to squared mean of square root.
        
        Physical Meaning:
            Sensitive to both peak values and signal sparsity.
            Emphasizes extreme values more than crest factor.
        
        Formula: peak / (mean(sqrt(|x|)))²
        """
        sqrt_mean = np.mean(np.sqrt(np.abs(x)))
        if sqrt_mean < 1e-10:
            return 0.0
        return TimeDomainFeatures.peak(x) / (sqrt_mean ** 2)
    
    @staticmethod
    def variance(x: np.ndarray) -> float:
        """
        Variance - second central moment.
        
        Physical Meaning:
            Spread of vibration amplitude. Related to RMS² for
            zero-mean signals.
        """
        return np.var(x)
    
    @staticmethod
    def std(x: np.ndarray) -> float:
        """Standard deviation."""
        return np.std(x)
    
    @staticmethod
    def mean(x: np.ndarray) -> float:
        """
        Mean value.
        
        Physical Meaning:
            DC offset. Should be ~0 for properly conditioned
            vibration signals. Non-zero may indicate sensor drift.
        """
        return np.mean(x)
    
    @staticmethod
    def zero_crossing_rate(x: np.ndarray) -> float:
        """
        Zero-crossing rate.
        
        Physical Meaning:
            Proxy for dominant frequency. Higher rate indicates
            higher frequency content.
        
        Formula: count(sign changes) / (N - 1)
        """
        signs = np.sign(x)
        sign_changes = np.sum(np.abs(np.diff(signs)) > 0)
        return sign_changes / (len(x) - 1)
    
    @staticmethod
    def margin_factor(x: np.ndarray) -> float:
        """
        Margin Factor - peak to root mean square of square root.
        
        Physical Meaning:
            Another peak-sensitive metric with different weighting.
        
        Formula: peak / (mean(sqrt(|x|)))²
        """
        # Same as clearance factor in standard definition
        return TimeDomainFeatures.clearance_factor(x)
    
    @staticmethod
    def energy(x: np.ndarray) -> float:
        """
        Signal energy.
        
        Physical Meaning:
            Total signal energy in the window. Proportional to
            mechanical energy transmitted.
        
        Formula: sum(x²)
        """
        return np.sum(x ** 2)
    
    @staticmethod
    def abs_mean(x: np.ndarray) -> float:
        """Mean absolute value - average rectified value."""
        return np.mean(np.abs(x))
    
    @staticmethod
    def fifth_moment(x: np.ndarray) -> float:
        """
        Fifth standardized moment.
        
        Higher-order moment for capturing asymmetry in tails.
        """
        x_centered = x - np.mean(x)
        std_val = np.std(x)
        if std_val < 1e-10:
            return 0.0
        return np.mean((x_centered / std_val) ** 5)
    
    @staticmethod
    def sixth_moment(x: np.ndarray) -> float:
        """
        Sixth standardized moment.
        
        Higher-order moment emphasizing extreme values.
        """
        x_centered = x - np.mean(x)
        std_val = np.std(x)
        if std_val < 1e-10:
            return 0.0
        return np.mean((x_centered / std_val) ** 6)
    
    def compute_all(self, x: np.ndarray) -> Dict[str, float]:
        """
        Compute all time-domain features.
        
        Args:
            x: 1D acceleration signal
            
        Returns:
            Dictionary of feature_name -> value
        """
        return {
            "rms": self.rms(x),
            "peak": self.peak(x),
            "peak_to_peak": self.peak_to_peak(x),
            "crest_factor": self.crest_factor(x),
            "kurtosis": self.kurtosis(x),
            "skewness": self.skewness(x),
            "shape_factor": self.shape_factor(x),
            "impulse_factor": self.impulse_factor(x),
            "clearance_factor": self.clearance_factor(x),
            "variance": self.variance(x),
            "std": self.std(x),
            "mean": self.mean(x),
            "zero_crossing_rate": self.zero_crossing_rate(x),
            "energy": self.energy(x),
            "abs_mean": self.abs_mean(x),
        }
    
    @staticmethod
    def get_feature_descriptions() -> Dict[str, str]:
        """Return human-readable descriptions for each feature."""
        return {
            "rms": "Root mean square - overall vibration energy (ISO 10816)",
            "peak": "Maximum absolute amplitude - impact sensitivity",
            "peak_to_peak": "Total amplitude range - maximum excursion",
            "crest_factor": "Peak/RMS ratio - impulsiveness (early fault indicator)",
            "kurtosis": "Fourth moment - tail heaviness (CRITICAL for bearing faults)",
            "skewness": "Third moment - distribution asymmetry",
            "shape_factor": "RMS/mean(|x|) - waveform shape characteristic",
            "impulse_factor": "Peak/mean(|x|) - impact sensitivity",
            "clearance_factor": "Peak/(mean(sqrt(|x|)))² - extreme value sensitivity",
            "variance": "Signal variance - amplitude spread",
            "std": "Standard deviation",
            "mean": "DC offset (should be ~0)",
            "zero_crossing_rate": "Frequency proxy",
            "energy": "Total signal energy",
            "abs_mean": "Average rectified value",
        }
