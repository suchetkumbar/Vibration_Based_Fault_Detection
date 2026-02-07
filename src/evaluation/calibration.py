"""
Probability Calibration Analysis

Ensures model confidence scores are reliable for decision making.

Why Calibration Matters:
- Maintenance decisions depend on confidence thresholds
- Overconfident models lead to missed warnings
- Underconfident models cause excessive false alarms
- Well-calibrated P=0.8 means 80% correct when confident
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np


@dataclass
class CalibrationResult:
    """Results from calibration analysis."""
    
    # Reliability diagram data
    bin_confidences: np.ndarray
    bin_accuracies: np.ndarray
    bin_counts: np.ndarray
    
    # Calibration metrics
    expected_calibration_error: float  # ECE
    maximum_calibration_error: float   # MCE
    
    # Per-class calibration
    per_class_ece: Dict[str, float]
    
    # Confidence distribution
    mean_confidence: float
    confidence_std: float
    overconfidence_rate: float  # Fraction where confidence > accuracy


class CalibrationAnalyzer:
    """
    Analyze and assess probability calibration.
    
    Methods:
    - Reliability diagrams (confidence vs accuracy)
    - Expected Calibration Error (ECE)
    - Per-class calibration
    - Overconfidence detection
    
    Example:
        analyzer = CalibrationAnalyzer(n_bins=10)
        result = analyzer.analyze(y_true, y_pred, y_proba)
        analyzer.print_report(result)
    """
    
    def __init__(self, n_bins: int = 10):
        """
        Initialize calibration analyzer.
        
        Args:
            n_bins: Number of bins for reliability diagram
        """
        self.n_bins = n_bins
    
    def analyze(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_proba: np.ndarray,
        class_names: Optional[List[str]] = None,
    ) -> CalibrationResult:
        """
        Perform comprehensive calibration analysis.
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            y_proba: Predicted probabilities (n_samples, n_classes)
            class_names: Optional class names for per-class analysis
            
        Returns:
            CalibrationResult with metrics
        """
        # Get confidence (max probability)
        confidences = np.max(y_proba, axis=1)
        
        # Correctness
        correct = (y_pred == y_true).astype(float)
        
        # Compute reliability diagram bins
        bin_confs, bin_accs, bin_counts = self._compute_reliability_diagram(
            confidences, correct
        )
        
        # Expected Calibration Error
        ece = self._compute_ece(bin_confs, bin_accs, bin_counts)
        
        # Maximum Calibration Error
        mce = self._compute_mce(bin_confs, bin_accs, bin_counts)
        
        # Per-class ECE
        per_class_ece = {}
        if class_names is not None:
            for i, cls in enumerate(class_names):
                cls_mask = y_true == cls
                if cls_mask.sum() > 0:
                    cls_conf = y_proba[cls_mask, i]
                    cls_correct = (y_pred[cls_mask] == cls).astype(float)
                    
                    cls_bin_confs, cls_bin_accs, cls_bin_counts = \
                        self._compute_reliability_diagram(cls_conf, cls_correct)
                    
                    per_class_ece[cls] = self._compute_ece(
                        cls_bin_confs, cls_bin_accs, cls_bin_counts
                    )
        
        # Confidence statistics
        mean_conf = np.mean(confidences)
        conf_std = np.std(confidences)
        
        # Overconfidence rate
        overconf = self._compute_overconfidence_rate(confidences, correct)
        
        return CalibrationResult(
            bin_confidences=bin_confs,
            bin_accuracies=bin_accs,
            bin_counts=bin_counts,
            expected_calibration_error=ece,
            maximum_calibration_error=mce,
            per_class_ece=per_class_ece,
            mean_confidence=mean_conf,
            confidence_std=conf_std,
            overconfidence_rate=overconf,
        )
    
    def _compute_reliability_diagram(
        self,
        confidences: np.ndarray,
        correct: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Compute reliability diagram bins.
        
        Returns:
            Tuple of (bin_confidences, bin_accuracies, bin_counts)
        """
        bin_edges = np.linspace(0, 1, self.n_bins + 1)
        
        bin_confs = np.zeros(self.n_bins)
        bin_accs = np.zeros(self.n_bins)
        bin_counts = np.zeros(self.n_bins, dtype=int)
        
        for i in range(self.n_bins):
            mask = (confidences > bin_edges[i]) & (confidences <= bin_edges[i + 1])
            
            if i == 0:
                mask = (confidences >= bin_edges[i]) & (confidences <= bin_edges[i + 1])
            
            bin_counts[i] = mask.sum()
            
            if bin_counts[i] > 0:
                bin_confs[i] = np.mean(confidences[mask])
                bin_accs[i] = np.mean(correct[mask])
        
        return bin_confs, bin_accs, bin_counts
    
    def _compute_ece(
        self,
        bin_confs: np.ndarray,
        bin_accs: np.ndarray,
        bin_counts: np.ndarray,
    ) -> float:
        """
        Compute Expected Calibration Error.
        
        ECE = Σ (n_bin / n_total) * |accuracy - confidence|
        
        Lower is better. ECE=0 means perfect calibration.
        """
        n_total = bin_counts.sum()
        
        if n_total == 0:
            return 0.0
        
        ece = np.sum(
            (bin_counts / n_total) * np.abs(bin_accs - bin_confs)
        )
        
        return ece
    
    def _compute_mce(
        self,
        bin_confs: np.ndarray,
        bin_accs: np.ndarray,
        bin_counts: np.ndarray,
    ) -> float:
        """
        Compute Maximum Calibration Error.
        
        MCE = max |accuracy - confidence| over non-empty bins
        
        Identifies worst calibration gap.
        """
        non_empty = bin_counts > 0
        
        if not np.any(non_empty):
            return 0.0
        
        return np.max(np.abs(bin_accs[non_empty] - bin_confs[non_empty]))
    
    def _compute_overconfidence_rate(
        self,
        confidences: np.ndarray,
        correct: np.ndarray,
    ) -> float:
        """
        Compute fraction of samples where confidence exceeds accuracy.
        
        Overconfidence is dangerous: model thinks it's sure but is wrong.
        """
        # For each sample, compare confidence to correctness
        # Overconfident if confident but wrong
        overconfident = (confidences > 0.5) & (correct == 0)
        
        return np.mean(overconfident)
    
    def suggest_threshold(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_proba: np.ndarray,
        target_precision: float = 0.95,
    ) -> Tuple[float, float]:
        """
        Suggest confidence threshold for target precision.
        
        For fault diagnosis, we might want:
        - High precision = few false alarms
        - Reject predictions below threshold for human review
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            y_proba: Predicted probabilities
            target_precision: Desired precision when accepting predictions
            
        Returns:
            Tuple of (threshold, achieved_precision)
        """
        confidences = np.max(y_proba, axis=1)
        correct = (y_pred == y_true).astype(float)
        
        # Try different thresholds
        thresholds = np.linspace(0.5, 0.99, 50)
        
        best_threshold = 0.5
        best_precision = 0.0
        
        for thresh in thresholds:
            mask = confidences >= thresh
            
            if mask.sum() == 0:
                continue
            
            precision = np.mean(correct[mask])
            
            if precision >= target_precision:
                best_threshold = thresh
                best_precision = precision
                break
            
            if precision > best_precision:
                best_threshold = thresh
                best_precision = precision
        
        return best_threshold, best_precision
    
    def print_report(
        self,
        result: CalibrationResult,
        class_names: Optional[List[str]] = None,
    ) -> None:
        """Print formatted calibration report."""
        print("=" * 50)
        print("PROBABILITY CALIBRATION REPORT")
        print("=" * 50)
        
        print(f"\nExpected Calibration Error (ECE): {result.expected_calibration_error:.4f}")
        print(f"Maximum Calibration Error (MCE): {result.maximum_calibration_error:.4f}")
        print(f"Mean Confidence: {result.mean_confidence:.4f}")
        print(f"Confidence Std: {result.confidence_std:.4f}")
        print(f"Overconfidence Rate: {result.overconfidence_rate:.4f}")
        
        # Interpretation
        if result.expected_calibration_error < 0.05:
            print("\n✓ Good calibration (ECE < 5%)")
        elif result.expected_calibration_error < 0.10:
            print("\n⚠️  Moderate calibration (ECE 5-10%)")
        else:
            print("\n❌ Poor calibration (ECE > 10%)")
            print("   Consider: temperature scaling or Platt scaling")
        
        if result.overconfidence_rate > 0.2:
            print(f"\n⚠️  High overconfidence rate ({result.overconfidence_rate:.1%})")
            print("   Model is often confident but wrong.")
        
        # Per-class ECE
        if result.per_class_ece:
            print("\n--- Per-Class ECE ---")
            for cls, ece in result.per_class_ece.items():
                status = "✓" if ece < 0.1 else "⚠️"
                print(f"  {cls}: {ece:.4f} {status}")
        
        # Reliability diagram (text-based)
        print("\n--- Reliability Diagram ---")
        print(f"{'Confidence':<12} {'Accuracy':<12} {'Count':<8} {'Gap':<8}")
        print("-" * 40)
        
        for i in range(len(result.bin_confidences)):
            if result.bin_counts[i] > 0:
                conf = result.bin_confidences[i]
                acc = result.bin_accuracies[i]
                count = result.bin_counts[i]
                gap = acc - conf
                
                gap_str = f"{gap:+.3f}"
                if abs(gap) > 0.1:
                    gap_str += " ⚠️"
                
                print(f"{conf:<12.3f} {acc:<12.3f} {count:<8} {gap_str}")
        
        print("=" * 50)
