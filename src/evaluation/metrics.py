"""
Fault Diagnosis Evaluation Metrics

Comprehensive metrics beyond accuracy for assessing fault diagnosis models.
Emphasizes maintenance-relevant metrics like false negative analysis.

Key Principle: 
False negatives (missed faults) are MORE dangerous than false positives.
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    log_loss,
    precision_recall_fscore_support,
)


@dataclass
class EvaluationResult:
    """Comprehensive evaluation results."""
    
    # Basic metrics
    accuracy: float
    balanced_accuracy: float
    
    # Per-class metrics
    per_class_precision: Dict[str, float]
    per_class_recall: Dict[str, float]
    per_class_f1: Dict[str, float]
    
    # Confusion analysis
    confusion_matrix: np.ndarray
    class_names: List[str]
    
    # Critical metrics for maintenance
    false_negative_rate: Dict[str, float]  # Missed faults per class
    false_positive_rate: Dict[str, float]  # False alarms per class
    
    # Probabilistic metrics (if available)
    log_loss: Optional[float] = None
    brier_score: Optional[float] = None
    
    # Maintenance-specific
    fault_detection_rate: Optional[float] = None  # Combined recall for fault classes
    healthy_specificity: Optional[float] = None   # True negative rate for healthy


class FaultDiagnosisMetrics:
    """
    Compute and analyze fault diagnosis metrics.
    
    Goes beyond accuracy to assess:
    1. Per-class performance (especially for fault classes)
    2. False negative rates (missed faults - critical)
    3. Confusion patterns between similar fault types
    4. Probabilistic calibration
    
    Example:
        metrics = FaultDiagnosisMetrics(class_names=["Ideal", "Cracking", "Wear"])
        result = metrics.evaluate(y_true, y_pred, y_proba)
        metrics.print_report(result)
    """
    
    def __init__(
        self,
        class_names: List[str],
        healthy_class: str = "Ideal",
    ):
        """
        Initialize metrics calculator.
        
        Args:
            class_names: List of class names
            healthy_class: Name of the healthy/normal class
        """
        self.class_names = class_names
        self.healthy_class = healthy_class
        self.fault_classes = [c for c in class_names if c != healthy_class]
    
    def evaluate(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_proba: Optional[np.ndarray] = None,
    ) -> EvaluationResult:
        """
        Compute comprehensive evaluation metrics.
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            y_proba: Predicted probabilities (optional)
            
        Returns:
            EvaluationResult with all metrics
        """
        # Basic metrics
        accuracy = accuracy_score(y_true, y_pred)
        balanced_acc = balanced_accuracy_score(y_true, y_pred)
        
        # Per-class metrics
        precision, recall, f1, support = precision_recall_fscore_support(
            y_true, y_pred, labels=self.class_names, zero_division=0
        )
        
        per_class_precision = dict(zip(self.class_names, precision))
        per_class_recall = dict(zip(self.class_names, recall))
        per_class_f1 = dict(zip(self.class_names, f1))
        
        # Confusion matrix
        cm = confusion_matrix(y_true, y_pred, labels=self.class_names)
        
        # False negative and positive rates
        fnr = self._compute_false_negative_rates(cm)
        fpr = self._compute_false_positive_rates(cm)
        
        # Probabilistic metrics
        ll = None
        brier = None
        if y_proba is not None:
            ll = self._compute_log_loss(y_true, y_proba)
            brier = self._compute_brier_score(y_true, y_proba)
        
        # Maintenance-specific metrics
        fault_detection = self._compute_fault_detection_rate(y_true, y_pred)
        healthy_spec = self._compute_healthy_specificity(y_true, y_pred)
        
        return EvaluationResult(
            accuracy=accuracy,
            balanced_accuracy=balanced_acc,
            per_class_precision=per_class_precision,
            per_class_recall=per_class_recall,
            per_class_f1=per_class_f1,
            confusion_matrix=cm,
            class_names=self.class_names,
            false_negative_rate=fnr,
            false_positive_rate=fpr,
            log_loss=ll,
            brier_score=brier,
            fault_detection_rate=fault_detection,
            healthy_specificity=healthy_spec,
        )
    
    def _compute_false_negative_rates(self, cm: np.ndarray) -> Dict[str, float]:
        """
        Compute false negative rate per class.
        
        FNR = FN / (FN + TP) = 1 - Recall
        
        Critical for fault classes: high FNR means missed faults.
        """
        fnr = {}
        for i, cls in enumerate(self.class_names):
            tp = cm[i, i]
            fn = cm[i, :].sum() - tp  # All instances of class minus correct
            
            if tp + fn > 0:
                fnr[cls] = fn / (tp + fn)
            else:
                fnr[cls] = 0.0
        
        return fnr
    
    def _compute_false_positive_rates(self, cm: np.ndarray) -> Dict[str, float]:
        """
        Compute false positive rate per class.
        
        FPR = FP / (FP + TN)
        
        High FPR means false alarms (costly but not dangerous).
        """
        fpr = {}
        for i, cls in enumerate(self.class_names):
            tp = cm[i, i]
            fp = cm[:, i].sum() - tp  # All predictions of class minus correct
            tn = cm.sum() - cm[i, :].sum() - cm[:, i].sum() + tp
            
            if fp + tn > 0:
                fpr[cls] = fp / (fp + tn)
            else:
                fpr[cls] = 0.0
        
        return fpr
    
    def _compute_log_loss(
        self, y_true: np.ndarray, y_proba: np.ndarray
    ) -> float:
        """Compute log loss (cross-entropy)."""
        try:
            return log_loss(y_true, y_proba, labels=self.class_names)
        except ValueError:
            return float('nan')
    
    def _compute_brier_score(
        self, y_true: np.ndarray, y_proba: np.ndarray
    ) -> float:
        """
        Compute multi-class Brier score.
        
        Brier score measures probabilistic calibration.
        Lower is better (0 = perfect calibration).
        """
        # One-hot encode true labels
        n_classes = len(self.class_names)
        y_true_onehot = np.zeros((len(y_true), n_classes))
        
        for i, label in enumerate(y_true):
            if label in self.class_names:
                idx = self.class_names.index(label)
                y_true_onehot[i, idx] = 1
        
        # Multi-class Brier (Brier 1950): per-sample sum over classes, averaged
        # over samples. Range [0, 2]; a uniform guess over k classes scores 1 - 1/k.
        return float(np.mean(np.sum((y_proba - y_true_onehot) ** 2, axis=1)))
    
    def _compute_fault_detection_rate(
        self, y_true: np.ndarray, y_pred: np.ndarray
    ) -> float:
        """
        Compute overall fault detection rate.
        
        What fraction of actual faults were correctly identified as ANY fault?
        
        This is more lenient than per-class recall:
        confusing Cracking with Wear is better than predicting Ideal.
        """
        # True faults
        true_fault_mask = np.isin(y_true, self.fault_classes)
        
        if true_fault_mask.sum() == 0:
            return 1.0  # No faults to detect
        
        # Predicted as any fault
        pred_fault_mask = np.isin(y_pred, self.fault_classes)
        
        # Detection rate: predicted fault when actually faulty
        detected = np.sum(true_fault_mask & pred_fault_mask)
        
        return detected / true_fault_mask.sum()
    
    def _compute_healthy_specificity(
        self, y_true: np.ndarray, y_pred: np.ndarray
    ) -> float:
        """
        Compute specificity for healthy class.
        
        What fraction of healthy machines were correctly identified?
        (Avoids false alarms / unnecessary maintenance)
        """
        healthy_mask = y_true == self.healthy_class
        
        if healthy_mask.sum() == 0:
            return 1.0  # No healthy samples
        
        correct = np.sum((y_true == self.healthy_class) & (y_pred == self.healthy_class))
        
        return correct / healthy_mask.sum()
    
    def analyze_confusion_patterns(
        self, result: EvaluationResult
    ) -> Dict[str, List[Tuple[str, float]]]:
        """
        Analyze which classes are most confused with each other.
        
        Returns:
            Dict mapping each class to list of (confused_class, rate) tuples
        """
        cm = result.confusion_matrix
        patterns = {}
        
        for i, cls in enumerate(self.class_names):
            row_sum = cm[i, :].sum()
            if row_sum == 0:
                patterns[cls] = []
                continue
            
            confusions = []
            for j, other_cls in enumerate(self.class_names):
                if i != j and cm[i, j] > 0:
                    rate = cm[i, j] / row_sum
                    confusions.append((other_cls, rate))
            
            # Sort by confusion rate (descending)
            confusions.sort(key=lambda x: x[1], reverse=True)
            patterns[cls] = confusions
        
        return patterns
    
    def get_critical_errors(
        self, result: EvaluationResult,
        fnr_threshold: float = 0.1,
    ) -> List[str]:
        """
        Identify classes with dangerously high false negative rates.
        
        Args:
            result: Evaluation result
            fnr_threshold: FNR threshold to flag (default 10%)
            
        Returns:
            List of class names with critical FNR
        """
        critical = []
        
        for cls in self.fault_classes:
            if result.false_negative_rate[cls] > fnr_threshold:
                critical.append(cls)
        
        return critical
    
    def print_report(self, result: EvaluationResult) -> None:
        """Print formatted evaluation report."""
        print("=" * 60)
        print("FAULT DIAGNOSIS EVALUATION REPORT")
        print("=" * 60)
        
        print(f"\nOverall Accuracy: {result.accuracy:.4f}")
        print(f"Balanced Accuracy: {result.balanced_accuracy:.4f}")
        
        if result.fault_detection_rate is not None:
            print(f"Fault Detection Rate: {result.fault_detection_rate:.4f}")
        if result.healthy_specificity is not None:
            print(f"Healthy Specificity: {result.healthy_specificity:.4f}")
        
        print("\n--- Per-Class Performance ---")
        print(f"{'Class':<15} {'Precision':<10} {'Recall':<10} {'F1':<10} {'FNR':<10}")
        print("-" * 55)
        
        for cls in self.class_names:
            p = result.per_class_precision[cls]
            r = result.per_class_recall[cls]
            f = result.per_class_f1[cls]
            fnr = result.false_negative_rate[cls]
            
            # Highlight critical FNR
            fnr_str = f"{fnr:.4f}"
            if cls in self.fault_classes and fnr > 0.1:
                fnr_str = f"{fnr:.4f} ⚠️"
            
            print(f"{cls:<15} {p:<10.4f} {r:<10.4f} {f:<10.4f} {fnr_str}")
        
        print("\n--- Confusion Matrix ---")
        print(f"{'':>15}", end="")
        for cls in self.class_names:
            print(f"{cls[:10]:>12}", end="")
        print()
        
        for i, cls in enumerate(self.class_names):
            print(f"{cls:<15}", end="")
            for j in range(len(self.class_names)):
                print(f"{result.confusion_matrix[i, j]:>12}", end="")
            print()
        
        if result.log_loss is not None:
            print(f"\nLog Loss: {result.log_loss:.4f}")
        if result.brier_score is not None:
            print(f"Brier Score: {result.brier_score:.4f}")
        
        # Critical warnings
        critical = self.get_critical_errors(result)
        if critical:
            print("\n⚠️  CRITICAL: High false negative rates for:", critical)
            print("   These faults may be missed, risking unplanned downtime.")
        
        print("=" * 60)
