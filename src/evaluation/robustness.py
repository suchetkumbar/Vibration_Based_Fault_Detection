"""
Robustness Analysis for Fault Diagnosis Models

Tests model behavior under realistic perturbations:
- Noise injection
- Signal degradation
- Borderline cases

Why Robustness Matters:
- Real sensors have noise variations
- Operating conditions change
- Models must be reliable, not just accurate
"""

from dataclasses import dataclass
from typing import Callable, Dict, Optional, Sequence

import numpy as np


@dataclass
class RobustnessResult:
    """Results from robustness analysis."""
    
    # Accuracy vs perturbation level
    accuracy_vs_noise: Dict[float, float]
    
    # Confidence vs perturbation
    confidence_vs_noise: Dict[float, float]
    
    # Stability metrics
    prediction_stability: float  # Fraction unchanged under perturbation
    confidence_stability: float  # Std of confidence under perturbation
    
    # Breakdown point
    breakdown_snr_db: Optional[float] = None  # SNR where accuracy < threshold


class RobustnessAnalyzer:
    """
    Analyze model robustness to perturbations.
    
    Tests:
    1. Noise injection at various SNR levels
    2. Signal scaling variations
    3. Prediction stability under repeated noise
    
    Example:
        analyzer = RobustnessAnalyzer()
        result = analyzer.analyze_noise_robustness(
            model, X_test, y_test, 
            snr_levels=[30, 20, 10, 5, 0]
        )
    """
    
    def __init__(self, random_state: int = 42):
        """Initialize analyzer."""
        self.random_state = random_state
    
    def add_gaussian_noise(
        self, 
        X: np.ndarray,
        snr_db: float,
        seed: Optional[int] = None,
    ) -> np.ndarray:
        """
        Add Gaussian noise to features at specified SNR.
        
        Args:
            X: Feature matrix
            snr_db: Signal-to-noise ratio in dB
            seed: Random seed
            
        Returns:
            Noisy feature matrix
        """
        if seed is not None:
            np.random.seed(seed)
        
        # Signal power (per feature)
        signal_power = np.var(X, axis=0)
        
        # Required noise power
        snr_linear = 10 ** (snr_db / 10)
        noise_power = signal_power / snr_linear
        
        # Generate noise
        noise = np.sqrt(noise_power) * np.random.randn(*X.shape)
        
        return X + noise
    
    def analyze_noise_robustness(
        self,
        predict_fn: Callable,
        X: np.ndarray,
        y_true: np.ndarray,
        snr_levels: Sequence[float] = (40, 30, 20, 10, 5, 0),
        n_trials: int = 5,
        accuracy_threshold: float = 0.7,
    ) -> RobustnessResult:
        """
        Analyze model performance under varying noise levels.
        
        Args:
            predict_fn: Function that returns (predictions, probabilities)
            X: Feature matrix
            y_true: True labels
            snr_levels: SNR levels to test (dB)
            n_trials: Repetitions per SNR level
            accuracy_threshold: Threshold for breakdown detection
            
        Returns:
            RobustnessResult with analysis
        """
        np.random.seed(self.random_state)
        
        accuracy_vs_noise = {}
        confidence_vs_noise = {}
        
        # Baseline (clean data)
        y_pred_clean, proba_clean = predict_fn(X)
        baseline_accuracy = np.mean(y_pred_clean == y_true)
        baseline_confidence = np.mean(np.max(proba_clean, axis=1))
        
        accuracy_vs_noise[float('inf')] = baseline_accuracy
        confidence_vs_noise[float('inf')] = baseline_confidence
        
        breakdown_snr = None
        
        for snr in snr_levels:
            accuracies = []
            confidences = []
            
            for trial in range(n_trials):
                X_noisy = self.add_gaussian_noise(
                    X, snr, seed=self.random_state + trial
                )
                y_pred, proba = predict_fn(X_noisy)
                
                acc = np.mean(y_pred == y_true)
                conf = np.mean(np.max(proba, axis=1))
                
                accuracies.append(acc)
                confidences.append(conf)
            
            mean_acc = np.mean(accuracies)
            mean_conf = np.mean(confidences)
            
            accuracy_vs_noise[snr] = mean_acc
            confidence_vs_noise[snr] = mean_conf
            
            # Check for breakdown
            if mean_acc < accuracy_threshold and breakdown_snr is None:
                breakdown_snr = snr
        
        # Prediction stability (at moderate noise)
        moderate_snr = 20 if 20 in snr_levels else snr_levels[len(snr_levels)//2]
        stability = self._compute_prediction_stability(
            predict_fn, X, moderate_snr, n_trials=10
        )
        
        # Confidence stability
        conf_stability = self._compute_confidence_stability(
            predict_fn, X, moderate_snr, n_trials=10
        )
        
        return RobustnessResult(
            accuracy_vs_noise=accuracy_vs_noise,
            confidence_vs_noise=confidence_vs_noise,
            prediction_stability=stability,
            confidence_stability=conf_stability,
            breakdown_snr_db=breakdown_snr,
        )
    
    def _compute_prediction_stability(
        self,
        predict_fn: Callable,
        X: np.ndarray,
        snr_db: float,
        n_trials: int,
    ) -> float:
        """
        Compute fraction of predictions that remain stable under noise.
        
        High stability = consistent predictions despite noise.
        """
        predictions = []
        
        for trial in range(n_trials):
            X_noisy = self.add_gaussian_noise(
                X, snr_db, seed=self.random_state + trial * 100
            )
            y_pred, _ = predict_fn(X_noisy)
            predictions.append(y_pred)
        
        predictions = np.array(predictions)
        
        # For each sample, check if all predictions agree
        stability_per_sample = np.all(
            predictions == predictions[0:1, :], axis=0
        )
        
        return np.mean(stability_per_sample)
    
    def _compute_confidence_stability(
        self,
        predict_fn: Callable,
        X: np.ndarray,
        snr_db: float,
        n_trials: int,
    ) -> float:
        """
        Compute standard deviation of confidence under noise.
        
        Low std = stable confidence estimates.
        """
        confidences = []
        
        for trial in range(n_trials):
            X_noisy = self.add_gaussian_noise(
                X, snr_db, seed=self.random_state + trial * 100
            )
            _, proba = predict_fn(X_noisy)
            conf = np.max(proba, axis=1)
            confidences.append(conf)
        
        confidences = np.array(confidences)
        
        # Mean std across samples
        return np.mean(np.std(confidences, axis=0))
    
    def analyze_borderline_cases(
        self,
        predict_fn: Callable,
        X: np.ndarray,
        y_true: np.ndarray,
        confidence_threshold: float = 0.6,
    ) -> Dict:
        """
        Analyze performance on low-confidence (borderline) predictions.
        
        Borderline cases are where the model is uncertain.
        These often correspond to ambiguous fault signatures.
        
        Returns:
            Dictionary with borderline analysis
        """
        y_pred, proba = predict_fn(X)
        confidence = np.max(proba, axis=1)
        
        # Identify borderline cases
        borderline_mask = confidence < confidence_threshold
        
        if borderline_mask.sum() == 0:
            return {
                "n_borderline": 0,
                "borderline_fraction": 0.0,
                "borderline_accuracy": None,
                "high_confidence_accuracy": None,
            }
        
        # Accuracy on borderline vs high-confidence
        borderline_accuracy = np.mean(y_pred[borderline_mask] == y_true[borderline_mask])
        high_conf_mask = ~borderline_mask
        high_conf_accuracy = np.mean(y_pred[high_conf_mask] == y_true[high_conf_mask])
        
        # Class distribution of borderline cases
        borderline_true_classes = {}
        for cls in np.unique(y_true):
            count = np.sum((y_true == cls) & borderline_mask)
            borderline_true_classes[cls] = count
        
        return {
            "n_borderline": int(borderline_mask.sum()),
            "borderline_fraction": borderline_mask.mean(),
            "borderline_accuracy": borderline_accuracy,
            "high_confidence_accuracy": high_conf_accuracy,
            "borderline_class_distribution": borderline_true_classes,
            "mean_borderline_confidence": confidence[borderline_mask].mean(),
        }
    
    def print_robustness_report(self, result: RobustnessResult) -> None:
        """Print formatted robustness report."""
        print("=" * 50)
        print("ROBUSTNESS ANALYSIS REPORT")
        print("=" * 50)
        
        print("\n--- Accuracy vs Noise Level ---")
        print(f"{'SNR (dB)':<15} {'Accuracy':<12} {'Confidence':<12}")
        print("-" * 39)
        
        for snr in sorted(result.accuracy_vs_noise.keys(), reverse=True):
            snr_str = "Clean" if snr == float('inf') else f"{snr:.0f}"
            acc = result.accuracy_vs_noise[snr]
            conf = result.confidence_vs_noise[snr]
            print(f"{snr_str:<15} {acc:<12.4f} {conf:<12.4f}")
        
        print(f"\nPrediction Stability: {result.prediction_stability:.4f}")
        print(f"Confidence Stability (std): {result.confidence_stability:.4f}")
        
        if result.breakdown_snr_db is not None:
            print(f"\n⚠️  Breakdown Point: SNR = {result.breakdown_snr_db} dB")
            print("   Model performance degrades significantly below this noise level.")
        else:
            print("\n✓ No breakdown detected in tested range.")
        
        print("=" * 50)
