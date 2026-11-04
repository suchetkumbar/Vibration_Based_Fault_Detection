"""
Signal Stationarity Analysis

Tools for assessing whether vibration signals are stationary.
Non-stationary signals require special handling.

Why This Matters:
- Many features assume stationarity (e.g., FFT)
- Non-stationary signals indicate transient events or changing conditions
- Flagging non-stationary segments prevents misleading feature values
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy import stats


@dataclass
class StationarityResult:
    """Results of stationarity analysis."""
    
    is_stationary: bool
    test_name: str
    test_statistic: float
    p_value: float
    critical_values: Optional[Dict[str, float]] = None
    details: str = ""


class StationarityAnalyzer:
    """
    Analyze signal stationarity using statistical tests.
    
    Implements multiple tests because no single test is definitive:
    - ADF: Augmented Dickey-Fuller (tests for unit root)
    - KPSS: Kwiatkowski-Phillips-Schmidt-Shin (tests for trend stationarity)
    - Variance ratio: Simple check for changing variance
    """
    
    def __init__(self, significance_level: float = 0.05):
        """
        Initialize analyzer.
        
        Args:
            significance_level: p-value threshold for stationarity tests
        """
        self.significance_level = significance_level
    
    def adf_test(self, x: np.ndarray) -> StationarityResult:
        """
        Augmented Dickey-Fuller test.
        
        Null hypothesis: Signal has a unit root (non-stationary)
        If p-value < significance: reject null, signal IS stationary
        
        Note: Uses statsmodels if available, otherwise simplified version.
        """
        try:
            from statsmodels.tsa.stattools import adfuller
            
            result = adfuller(x, autolag='AIC')
            
            return StationarityResult(
                is_stationary=result[1] < self.significance_level,
                test_name="ADF",
                test_statistic=result[0],
                p_value=result[1],
                critical_values={
                    "1%": result[4]["1%"],
                    "5%": result[4]["5%"],
                    "10%": result[4]["10%"],
                },
                details=f"Lags used: {result[2]}, Observations: {result[3]}"
            )
        except ImportError:
            # Simplified version without statsmodels
            return self._simple_trend_test(x, "ADF (simplified)")
    
    def kpss_test(self, x: np.ndarray) -> StationarityResult:
        """
        KPSS test for trend stationarity.
        
        Null hypothesis: Signal IS trend-stationary
        If p-value < significance: reject null, signal is NOT stationary
        
        Note: Opposite interpretation from ADF!
        """
        try:
            from statsmodels.tsa.stattools import kpss
            
            result = kpss(x, regression='c', nlags='auto')
            
            return StationarityResult(
                is_stationary=result[1] >= self.significance_level,
                test_name="KPSS",
                test_statistic=result[0],
                p_value=result[1],
                critical_values=result[3],
                details="Tests level stationarity"
            )
        except ImportError:
            return self._simple_trend_test(x, "KPSS (simplified)")
    
    def _simple_trend_test(
        self, x: np.ndarray, test_name: str
    ) -> StationarityResult:
        """
        Simple trend detection when statsmodels unavailable.
        
        Uses linear regression to detect significant trend.
        """
        n = len(x)
        t = np.arange(n)
        
        # Linear regression
        slope, intercept, r_value, p_value, std_err = stats.linregress(t, x)
        
        # Significant trend indicates non-stationarity
        has_trend = p_value < self.significance_level and abs(r_value) > 0.3
        
        return StationarityResult(
            is_stationary=not has_trend,
            test_name=test_name,
            test_statistic=slope,
            p_value=p_value,
            details=f"R²={r_value**2:.4f}, slope={slope:.6f}"
        )
    
    def variance_ratio_test(
        self, x: np.ndarray, n_segments: int = 5
    ) -> StationarityResult:
        """
        Test for changing variance across signal segments.
        
        Non-stationary signals often have variance that changes over time.
        Uses Levene's test for equality of variances.
        """
        # Split signal into segments
        segment_length = len(x) // n_segments
        segments = [
            x[i * segment_length:(i + 1) * segment_length]
            for i in range(n_segments)
        ]
        
        # Levene's test for equal variances
        statistic, p_value = stats.levene(*segments)
        
        return StationarityResult(
            is_stationary=p_value >= self.significance_level,
            test_name="Variance Ratio (Levene)",
            test_statistic=statistic,
            p_value=p_value,
            details=f"Segments: {n_segments}, segment_length: {segment_length}"
        )
    
    def mean_shift_test(
        self, x: np.ndarray, n_segments: int = 5
    ) -> StationarityResult:
        """
        Test for shifting mean across signal segments.
        
        Uses one-way ANOVA to detect significant mean differences.
        """
        segment_length = len(x) // n_segments
        segments = [
            x[i * segment_length:(i + 1) * segment_length]
            for i in range(n_segments)
        ]
        
        statistic, p_value = stats.f_oneway(*segments)
        
        return StationarityResult(
            is_stationary=p_value >= self.significance_level,
            test_name="Mean Shift (ANOVA)",
            test_statistic=statistic,
            p_value=p_value,
            details=f"Segments: {n_segments}"
        )
    
    def analyze(self, x: np.ndarray) -> Dict[str, StationarityResult]:
        """
        Run comprehensive stationarity analysis.
        
        Returns results from multiple tests for robust assessment.
        """
        results = {}
        
        results["adf"] = self.adf_test(x)
        results["kpss"] = self.kpss_test(x)
        results["variance"] = self.variance_ratio_test(x)
        results["mean"] = self.mean_shift_test(x)
        
        return results
    
    def is_likely_stationary(self, x: np.ndarray) -> Tuple[bool, str]:
        """
        Quick stationarity assessment with explanation.
        
        Combines multiple tests with voting logic.
        
        Returns:
            Tuple of (is_stationary, explanation)
        """
        results = self.analyze(x)
        
        votes = sum(r.is_stationary for r in results.values())
        total = len(results)
        
        is_stationary = votes >= total / 2
        
        explanations = []
        for _name, result in results.items():
            status = "✓" if result.is_stationary else "✗"
            explanations.append(f"{result.test_name}: {status} (p={result.p_value:.4f})")
        
        explanation = f"Stationarity vote: {votes}/{total}\n" + "\n".join(explanations)
        
        return is_stationary, explanation


def detect_change_points(
    x: np.ndarray,
    method: str = "cusum",
    threshold: float = 3.0
) -> List[int]:
    """
    Detect points where signal statistics change abruptly.
    
    Useful for:
    - Identifying transient events
    - Segmenting non-stationary signals
    - Finding fault onset points
    
    Args:
        x: Input signal
        method: Detection method ("cusum" or "variance")
        threshold: Detection sensitivity (number of std devs)
    
    Returns:
        List of change point indices
    """
    if method == "cusum":
        return _cusum_change_points(x, threshold)
    elif method == "variance":
        return _variance_change_points(x, threshold)
    else:
        raise ValueError(f"Unknown method: {method}")


def _cusum_change_points(x: np.ndarray, threshold: float) -> List[int]:
    """CUSUM (cumulative sum) change point detection."""
    # Compute cumulative sum of deviations from mean
    x_centered = x - np.mean(x)
    cusum = np.cumsum(x_centered)
    
    # Detect points where cusum deviates significantly
    std = np.std(cusum)
    if std < 1e-10:
        return []
    
    normalized = np.abs(cusum) / std
    
    # Find local maxima above threshold
    change_points = []
    for i in range(1, len(normalized) - 1):
        if normalized[i] > threshold:
            if normalized[i] > normalized[i-1] and normalized[i] > normalized[i+1]:
                change_points.append(i)
    
    return change_points


def _variance_change_points(x: np.ndarray, threshold: float) -> List[int]:
    """Sliding window variance change detection."""
    window_size = max(50, len(x) // 20)
    step = window_size // 2
    
    variances = []
    positions = []
    
    for i in range(0, len(x) - window_size, step):
        segment = x[i:i + window_size]
        variances.append(np.var(segment))
        positions.append(i + window_size // 2)
    
    if len(variances) < 3:
        return []
    
    variances = np.array(variances)
    
    # Detect variance jumps
    var_diff = np.abs(np.diff(variances))
    mean_diff = np.mean(var_diff)
    std_diff = np.std(var_diff)
    
    if std_diff < 1e-10:
        return []
    
    change_points = []
    for i, diff in enumerate(var_diff):
        if (diff - mean_diff) / std_diff > threshold:
            change_points.append(positions[i + 1])
    
    return change_points
