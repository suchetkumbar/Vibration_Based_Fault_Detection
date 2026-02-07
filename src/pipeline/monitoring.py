"""
Production Monitoring

Detect data drift, feature drift, and prediction quality degradation.

Critical for maintaining model reliability in production.
"""

from dataclasses import dataclass
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy import stats


@dataclass
class DriftAlert:
    """Alert for detected drift."""
    
    alert_type: str  # "feature_drift", "prediction_drift", "confidence_collapse"
    severity: str    # "low", "medium", "high"
    feature_name: Optional[str]
    metric_value: float
    threshold: float
    timestamp: str
    message: str


class DriftMonitor:
    """
    Monitor for data and feature drift.
    
    Compares incoming data to training distribution.
    Triggers alerts when significant drift detected.
    
    Methods:
    - KS test for continuous features
    - PSI (Population Stability Index) for distributions
    - Chi-square for categorical shifts
    
    Example:
        monitor = DriftMonitor(reference_data=X_train)
        alerts = monitor.check_drift(X_production)
    """
    
    def __init__(
        self,
        reference_data: np.ndarray,
        feature_names: Optional[List[str]] = None,
        psi_threshold: float = 0.2,
        ks_threshold: float = 0.05,
    ):
        """
        Initialize drift monitor with reference data.
        
        Args:
            reference_data: Training data as reference
            feature_names: Feature names for reporting
            psi_threshold: PSI threshold for drift alert
            ks_threshold: KS test p-value threshold
        """
        self.reference_data = reference_data
        self.feature_names = feature_names or [f"f{i}" for i in range(reference_data.shape[1])]
        self.psi_threshold = psi_threshold
        self.ks_threshold = ks_threshold
        
        # Compute reference statistics
        self._reference_stats = self._compute_statistics(reference_data)
    
    def _compute_statistics(self, data: np.ndarray) -> Dict:
        """Compute distribution statistics for each feature."""
        stats_dict = {}
        
        for i in range(data.shape[1]):
            col = data[:, i]
            stats_dict[i] = {
                "mean": np.mean(col),
                "std": np.std(col),
                "min": np.min(col),
                "max": np.max(col),
                "percentiles": np.percentile(col, [10, 25, 50, 75, 90]),
            }
        
        return stats_dict
    
    def compute_psi(
        self, 
        reference: np.ndarray, 
        current: np.ndarray,
        n_bins: int = 10,
    ) -> float:
        """
        Compute Population Stability Index.
        
        PSI measures shift in distribution shape.
        - PSI < 0.1: No significant change
        - 0.1 <= PSI < 0.2: Moderate change
        - PSI >= 0.2: Significant change (investigate)
        
        Formula: PSI = Σ (current% - reference%) * ln(current% / reference%)
        """
        # Create bins from reference data
        bins = np.histogram_bin_edges(reference, bins=n_bins)
        
        # Compute proportions
        ref_counts, _ = np.histogram(reference, bins=bins)
        cur_counts, _ = np.histogram(current, bins=bins)
        
        ref_prop = ref_counts / len(reference)
        cur_prop = cur_counts / len(current)
        
        # Avoid division by zero
        ref_prop = np.clip(ref_prop, 0.0001, 1)
        cur_prop = np.clip(cur_prop, 0.0001, 1)
        
        # PSI formula
        psi = np.sum((cur_prop - ref_prop) * np.log(cur_prop / ref_prop))
        
        return psi
    
    def compute_ks_test(
        self, 
        reference: np.ndarray, 
        current: np.ndarray,
    ) -> Tuple[float, float]:
        """
        Compute Kolmogorov-Smirnov test for distribution difference.
        
        Returns:
            Tuple of (statistic, p_value)
        """
        statistic, p_value = stats.ks_2samp(reference, current)
        return statistic, p_value
    
    def check_drift(self, current_data: np.ndarray) -> List[DriftAlert]:
        """
        Check for drift in current data vs reference.
        
        Args:
            current_data: New data to check
            
        Returns:
            List of DriftAlert objects
        """
        alerts = []
        timestamp = datetime.now().isoformat()
        
        for i in range(current_data.shape[1]):
            feature_name = self.feature_names[i]
            ref_col = self.reference_data[:, i]
            cur_col = current_data[:, i]
            
            # PSI check
            psi = self.compute_psi(ref_col, cur_col)
            
            if psi >= self.psi_threshold:
                severity = "high" if psi >= 0.25 else "medium"
                alerts.append(DriftAlert(
                    alert_type="feature_drift",
                    severity=severity,
                    feature_name=feature_name,
                    metric_value=psi,
                    threshold=self.psi_threshold,
                    timestamp=timestamp,
                    message=f"PSI={psi:.3f} for {feature_name} exceeds threshold {self.psi_threshold}",
                ))
            
            # KS test check
            ks_stat, p_value = self.compute_ks_test(ref_col, cur_col)
            
            if p_value < self.ks_threshold:
                alerts.append(DriftAlert(
                    alert_type="feature_drift",
                    severity="medium",
                    feature_name=feature_name,
                    metric_value=p_value,
                    threshold=self.ks_threshold,
                    timestamp=timestamp,
                    message=f"KS test p={p_value:.4f} for {feature_name} indicates drift",
                ))
        
        return alerts
    
    def get_drift_summary(self, current_data: np.ndarray) -> Dict:
        """Get summary statistics comparing current to reference."""
        summary = {}
        
        for i in range(current_data.shape[1]):
            feature_name = self.feature_names[i]
            ref_col = self.reference_data[:, i]
            cur_col = current_data[:, i]
            
            psi = self.compute_psi(ref_col, cur_col)
            ks_stat, ks_pval = self.compute_ks_test(ref_col, cur_col)
            
            summary[feature_name] = {
                "psi": psi,
                "ks_statistic": ks_stat,
                "ks_pvalue": ks_pval,
                "mean_shift": np.mean(cur_col) - np.mean(ref_col),
                "std_ratio": np.std(cur_col) / (np.std(ref_col) + 1e-10),
            }
        
        return summary


class PredictionMonitor:
    """
    Monitor model prediction quality in production.
    
    Tracks:
    - Prediction distribution shifts
    - Confidence score collapse
    - Class imbalance changes
    
    Example:
        monitor = PredictionMonitor(
            expected_class_distribution={"Ideal": 0.7, "Cracking": 0.1, ...}
        )
        alerts = monitor.check_predictions(predictions, confidences)
    """
    
    def __init__(
        self,
        expected_class_distribution: Optional[Dict[str, float]] = None,
        confidence_threshold: float = 0.5,
        confidence_collapse_threshold: float = 0.3,
    ):
        """
        Initialize prediction monitor.
        
        Args:
            expected_class_distribution: Expected class proportions
            confidence_threshold: Minimum acceptable mean confidence
            confidence_collapse_threshold: Threshold to flag confidence issues
        """
        self.expected_distribution = expected_class_distribution or {}
        self.confidence_threshold = confidence_threshold
        self.confidence_collapse_threshold = confidence_collapse_threshold
        
        self._prediction_history: List[Dict] = []
    
    def check_predictions(
        self,
        predictions: np.ndarray,
        confidences: np.ndarray,
    ) -> List[DriftAlert]:
        """
        Check prediction quality.
        
        Args:
            predictions: Predicted class labels
            confidences: Prediction confidence scores
            
        Returns:
            List of DriftAlert objects
        """
        alerts = []
        timestamp = datetime.now().isoformat()
        
        # Check confidence collapse
        mean_confidence = np.mean(confidences)
        low_confidence_rate = np.mean(confidences < self.confidence_collapse_threshold)
        
        if mean_confidence < self.confidence_threshold:
            alerts.append(DriftAlert(
                alert_type="confidence_collapse",
                severity="high",
                feature_name=None,
                metric_value=mean_confidence,
                threshold=self.confidence_threshold,
                timestamp=timestamp,
                message=f"Mean confidence {mean_confidence:.3f} below threshold {self.confidence_threshold}",
            ))
        
        if low_confidence_rate > 0.3:
            alerts.append(DriftAlert(
                alert_type="confidence_collapse",
                severity="medium",
                feature_name=None,
                metric_value=low_confidence_rate,
                threshold=0.3,
                timestamp=timestamp,
                message=f"{low_confidence_rate:.1%} of predictions have low confidence",
            ))
        
        # Check class distribution shift
        if self.expected_distribution:
            unique, counts = np.unique(predictions, return_counts=True)
            actual_dist = dict(zip(unique, counts / len(predictions)))
            
            for cls, expected_prop in self.expected_distribution.items():
                actual_prop = actual_dist.get(cls, 0)
                shift = abs(actual_prop - expected_prop)
                
                if shift > 0.15:  # 15% shift threshold
                    alerts.append(DriftAlert(
                        alert_type="prediction_drift",
                        severity="medium",
                        feature_name=f"class_{cls}",
                        metric_value=actual_prop,
                        threshold=expected_prop,
                        timestamp=timestamp,
                        message=f"Class {cls} proportion shifted from {expected_prop:.2%} to {actual_prop:.2%}",
                    ))
        
        # Log to history
        self._prediction_history.append({
            "timestamp": timestamp,
            "n_predictions": len(predictions),
            "mean_confidence": mean_confidence,
            "low_confidence_rate": low_confidence_rate,
            "n_alerts": len(alerts),
        })
        
        return alerts
    
    def get_history(self, n_recent: int = 100) -> List[Dict]:
        """Get recent prediction monitoring history."""
        return self._prediction_history[-n_recent:]
    
    def should_retrain(self, alert_count_threshold: int = 5) -> Tuple[bool, str]:
        """
        Determine if model should be retrained based on alerts.
        
        Returns:
            Tuple of (should_retrain, reason)
        """
        recent = self.get_history(n_recent=10)
        
        if not recent:
            return False, "No recent data"
        
        total_alerts = sum(r["n_alerts"] for r in recent)
        avg_confidence = np.mean([r["mean_confidence"] for r in recent])
        
        if total_alerts >= alert_count_threshold:
            return True, f"High alert count ({total_alerts}) in recent predictions"
        
        if avg_confidence < self.confidence_threshold:
            return True, f"Average confidence ({avg_confidence:.3f}) below threshold"
        
        return False, "No retraining needed"
