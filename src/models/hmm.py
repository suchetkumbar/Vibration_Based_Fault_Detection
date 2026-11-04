"""
Hidden Markov Model for Health State Inference

EXPERIMENTAL: this dataset has no degradation sequences (each recording is
a fixed condition and classes come from separate sessions), so latent
health-state transitions cannot be learned or validated here. Kept for
future run-to-failure data; not used by scripts/train.py.

Models machine health as a latent state that evolves over time.
Useful for understanding degradation patterns and predicting transitions.

Why HMM for Fault Diagnosis:
- Health state is not directly observed (latent)
- Health evolves over time with memory
- Transition probabilities model degradation dynamics
- Can infer most likely health trajectory
"""

import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.special import logsumexp


@dataclass
class HMMResult:
    """Results from HMM inference."""
    
    # Most likely state sequence (Viterbi)
    most_likely_states: np.ndarray
    
    # State probabilities at each time step
    state_posteriors: np.ndarray
    
    # Log-likelihood of observations
    log_likelihood: float
    
    # Transition probabilities learned
    transition_matrix: np.ndarray
    
    # Emission parameters
    emission_means: np.ndarray
    emission_covs: np.ndarray


class HiddenMarkovHealthModel:
    """
    Hidden Markov Model for machine health state inference.
    
    Models health as latent discrete states (e.g., Healthy, Degraded, Faulty)
    with Gaussian emission distributions over observed features.
    
    Strengths:
    - Explicitly models temporal dynamics
    - Infers unobserved health states
    - Transition matrix reveals degradation patterns
    - Can predict future state probabilities
    
    Weaknesses:
    - Assumes Markov property (memoryless transitions)
    - Gaussian emissions may not fit all features
    - Number of states must be chosen a priori
    
    Use Case:
    - When temporal degradation patterns are expected
    - When health states are not directly labeled
    - For prognostics and maintenance scheduling
    """
    
    def __init__(
        self,
        n_states: int = 3,
        covariance_type: str = "diag",
        n_iter: int = 100,
        tol: float = 1e-4,
        random_state: int = 42,
    ):
        """
        Initialize HMM.
        
        Args:
            n_states: Number of hidden health states
            covariance_type: "diag" or "full" covariance
            n_iter: Maximum EM iterations
            tol: Convergence tolerance
            random_state: Random seed
        """
        self.n_states = n_states
        self.covariance_type = covariance_type
        self.n_iter = n_iter
        self.tol = tol
        self.random_state = random_state
        
        # Model parameters (initialized during fit)
        self.start_prob_: Optional[np.ndarray] = None
        self.trans_mat_: Optional[np.ndarray] = None
        self.means_: Optional[np.ndarray] = None
        self.covs_: Optional[np.ndarray] = None
        
        self.is_fitted_: bool = False
        self.n_features_: int = 0
        self.state_names_: List[str] = []
    
    def _initialize_parameters(self, X: np.ndarray) -> None:
        """Initialize model parameters."""
        np.random.seed(self.random_state)
        
        n_samples, n_features = X.shape
        self.n_features_ = n_features
        
        # Initial state probabilities (uniform)
        self.start_prob_ = np.ones(self.n_states) / self.n_states
        
        # Transition matrix (slight diagonal preference)
        self.trans_mat_ = np.ones((self.n_states, self.n_states))
        self.trans_mat_ += np.eye(self.n_states) * 2
        self.trans_mat_ /= self.trans_mat_.sum(axis=1, keepdims=True)
        
        # Emission means (k-means initialization)
        from sklearn.cluster import KMeans
        
        kmeans = KMeans(
            n_clusters=self.n_states,
            random_state=self.random_state,
            n_init=10,
        )
        kmeans.fit(X)
        self.means_ = kmeans.cluster_centers_
        
        # Emission covariances
        if self.covariance_type == "diag":
            self.covs_ = np.var(X, axis=0) * np.ones((self.n_states, n_features))
        else:
            self.covs_ = np.array([np.cov(X.T) for _ in range(self.n_states)])
        
        # Default state names
        self.state_names_ = [f"State_{i}" for i in range(self.n_states)]
    
    def _log_emission_probs(self, X: np.ndarray) -> np.ndarray:
        """
        Compute log emission probabilities P(x|state).
        
        Returns: (n_samples, n_states) array
        """
        n_samples = X.shape[0]
        log_probs = np.zeros((n_samples, self.n_states))
        
        for k in range(self.n_states):
            diff = X - self.means_[k]
            
            if self.covariance_type == "diag":
                # Diagonal covariance
                var = self.covs_[k]
                log_det = np.sum(np.log(var))
                mahalanobis = np.sum(diff ** 2 / var, axis=1)
            else:
                # Full covariance
                cov_inv = np.linalg.inv(self.covs_[k])
                log_det = np.log(np.linalg.det(self.covs_[k]))
                mahalanobis = np.sum(diff @ cov_inv * diff, axis=1)
            
            log_probs[:, k] = -0.5 * (
                self.n_features_ * np.log(2 * np.pi) + 
                log_det + 
                mahalanobis
            )
        
        return log_probs
    
    def _forward(self, log_emission: np.ndarray) -> Tuple[np.ndarray, float]:
        """
        Forward algorithm for computing state probabilities.
        
        Returns: (alpha, log_likelihood)
        """
        n_samples, n_states = log_emission.shape
        
        log_alpha = np.zeros((n_samples, n_states))
        
        # Initialization
        log_alpha[0] = np.log(self.start_prob_ + 1e-10) + log_emission[0]
        
        # Recursion
        for t in range(1, n_samples):
            for j in range(n_states):
                log_alpha[t, j] = (
                    logsumexp(log_alpha[t-1] + np.log(self.trans_mat_[:, j] + 1e-10)) +
                    log_emission[t, j]
                )
        
        log_likelihood = logsumexp(log_alpha[-1])
        
        return log_alpha, log_likelihood
    
    def _backward(self, log_emission: np.ndarray) -> np.ndarray:
        """
        Backward algorithm.
        
        Returns: beta array
        """
        n_samples, n_states = log_emission.shape
        
        log_beta = np.zeros((n_samples, n_states))
        
        # Initialization (log(1) = 0)
        log_beta[-1] = 0
        
        # Recursion
        for t in range(n_samples - 2, -1, -1):
            for i in range(n_states):
                log_beta[t, i] = logsumexp(
                    np.log(self.trans_mat_[i] + 1e-10) +
                    log_emission[t+1] +
                    log_beta[t+1]
                )
        
        return log_beta
    
    def _e_step(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float]:
        """
        E-step: compute state posteriors.
        
        Returns: (gamma, xi, log_likelihood)
        """
        log_emission = self._log_emission_probs(X)
        
        log_alpha, log_likelihood = self._forward(log_emission)
        log_beta = self._backward(log_emission)
        
        # Posterior state probabilities: gamma[t, k] = P(state_t = k | X)
        log_gamma = log_alpha + log_beta
        log_gamma -= logsumexp(log_gamma, axis=1, keepdims=True)
        gamma = np.exp(log_gamma)
        
        # Transition posteriors: xi[t, i, j] = P(state_t=i, state_{t+1}=j | X)
        n_samples = X.shape[0]
        xi = np.zeros((n_samples - 1, self.n_states, self.n_states))
        
        for t in range(n_samples - 1):
            for i in range(self.n_states):
                for j in range(self.n_states):
                    xi[t, i, j] = (
                        log_alpha[t, i] +
                        np.log(self.trans_mat_[i, j] + 1e-10) +
                        log_emission[t+1, j] +
                        log_beta[t+1, j]
                    )
            xi[t] = np.exp(xi[t] - logsumexp(xi[t]))
        
        return gamma, xi, log_likelihood
    
    def _m_step(self, X: np.ndarray, gamma: np.ndarray, xi: np.ndarray) -> None:
        """
        M-step: update model parameters.
        """
        
        # Update start probabilities
        self.start_prob_ = gamma[0] / gamma[0].sum()
        
        # Update transition matrix
        xi_sum = xi.sum(axis=0)
        self.trans_mat_ = xi_sum / xi_sum.sum(axis=1, keepdims=True)
        
        # Update emission parameters
        for k in range(self.n_states):
            gamma_k = gamma[:, k:k+1]  # (n_samples, 1)
            gamma_sum = gamma_k.sum()
            
            # Mean
            self.means_[k] = (gamma_k * X).sum(axis=0) / gamma_sum
            
            # Covariance
            diff = X - self.means_[k]
            if self.covariance_type == "diag":
                self.covs_[k] = (gamma_k * diff ** 2).sum(axis=0) / gamma_sum
                self.covs_[k] = np.maximum(self.covs_[k], 1e-6)  # Numerical stability
            else:
                self.covs_[k] = (gamma_k * diff).T @ diff / gamma_sum
                self.covs_[k] += np.eye(self.n_features_) * 1e-6
    
    def fit(self, X: np.ndarray, state_names: Optional[List[str]] = None) -> Dict:
        """
        Fit HMM using Expectation-Maximization.
        
        Args:
            X: Feature matrix (n_samples, n_features)
               Should be temporally ordered for meaningful transitions.
            state_names: Optional names for health states
            
        Returns:
            Training info dictionary
        """
        start_time = time.time()
        
        self._initialize_parameters(X)
        
        if state_names:
            self.state_names_ = state_names
        
        log_likelihoods = []
        
        for iteration in range(self.n_iter):
            # E-step
            gamma, xi, log_likelihood = self._e_step(X)
            log_likelihoods.append(log_likelihood)
            
            # Check convergence
            if iteration > 0:
                improvement = log_likelihood - log_likelihoods[-2]
                if improvement < self.tol:
                    break
            
            # M-step
            self._m_step(X, gamma, xi)
        
        self.is_fitted_ = True
        
        training_time = time.time() - start_time
        
        return {
            "n_iterations": iteration + 1,
            "log_likelihood": log_likelihood,
            "converged": iteration < self.n_iter - 1,
            "training_time_seconds": training_time,
        }
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Predict most likely state sequence (Viterbi algorithm).
        
        Args:
            X: Feature matrix
            
        Returns:
            Array of state indices
        """
        if not self.is_fitted_:
            raise RuntimeError("Model must be fitted first")
        
        log_emission = self._log_emission_probs(X)
        n_samples = X.shape[0]
        
        # Viterbi algorithm
        viterbi = np.zeros((n_samples, self.n_states))
        backpointer = np.zeros((n_samples, self.n_states), dtype=int)
        
        # Initialization
        viterbi[0] = np.log(self.start_prob_ + 1e-10) + log_emission[0]
        
        # Recursion
        for t in range(1, n_samples):
            for j in range(self.n_states):
                scores = viterbi[t-1] + np.log(self.trans_mat_[:, j] + 1e-10)
                backpointer[t, j] = np.argmax(scores)
                viterbi[t, j] = scores[backpointer[t, j]] + log_emission[t, j]
        
        # Backtrack
        states = np.zeros(n_samples, dtype=int)
        states[-1] = np.argmax(viterbi[-1])
        
        for t in range(n_samples - 2, -1, -1):
            states[t] = backpointer[t + 1, states[t + 1]]
        
        return states
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Predict state probabilities at each time step.
        
        Returns:
            (n_samples, n_states) array of posteriors
        """
        if not self.is_fitted_:
            raise RuntimeError("Model must be fitted first")
        
        gamma, _, _ = self._e_step(X)
        return gamma
    
    def decode(self, X: np.ndarray) -> HMMResult:
        """
        Full decoding with all inference results.
        
        Args:
            X: Feature matrix
            
        Returns:
            HMMResult with states, posteriors, and parameters
        """
        states = self.predict(X)
        posteriors = self.predict_proba(X)
        
        log_emission = self._log_emission_probs(X)
        _, log_likelihood = self._forward(log_emission)
        
        return HMMResult(
            most_likely_states=states,
            state_posteriors=posteriors,
            log_likelihood=log_likelihood,
            transition_matrix=self.trans_mat_.copy(),
            emission_means=self.means_.copy(),
            emission_covs=self.covs_.copy(),
        )
    
    def get_state_name(self, state_idx: int) -> str:
        """Get name for a state index."""
        return self.state_names_[state_idx]
    
    def interpret_transitions(self) -> Dict[str, Dict[str, float]]:
        """
        Get interpretable transition probabilities.
        
        Returns:
            Nested dict: from_state -> to_state -> probability
        """
        if not self.is_fitted_:
            return {}
        
        transitions = {}
        for i, from_state in enumerate(self.state_names_):
            transitions[from_state] = {}
            for j, to_state in enumerate(self.state_names_):
                transitions[from_state][to_state] = float(self.trans_mat_[i, j])
        
        return transitions
