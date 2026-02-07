# Vibration-Based Fault Diagnosis System

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

A **production-grade machine learning system** for diagnosing rotating machinery faults from vibration signals. This project emphasizes signal processing fundamentals, interpretable models, and deployment-ready architecture.

> ⚠️ **This is NOT a Kaggle competition solution.** It prioritizes reliability, interpretability, and production readiness over leaderboard optimization.

---

## Table of Contents

1. [Problem Statement](#problem-statement)
2. [Architecture Overview](#architecture-overview)
3. [Dataset](#dataset)
4. [Feature Engineering](#feature-engineering)
5. [Modeling Strategy](#modeling-strategy)
6. [Evaluation Framework](#evaluation-framework)
7. [MLOps & Deployment](#mlops--deployment)
8. [Installation](#installation)
9. [Usage](#usage)
10. [Assumptions & Limitations](#assumptions--limitations)
11. [Future Extensions](#future-extensions)

---

## Problem Statement

### Objective

Detect and classify machine faults from triaxial accelerometer vibration signals:

| Condition | Physical Interpretation | Expected Signature |
|-----------|------------------------|-------------------|
| **Ideal** | Healthy baseline | Low amplitude, stable spectrum |
| **Cracking** | Structural crack propagation | Impulsive events, high kurtosis |
| **Offset_Pulley** | Misalignment fault | 1X/2X harmonics, phase shift |
| **Wear** | Surface degradation | Broadband noise, spectral smearing |

### Why This Matters

In industrial settings, **false negatives (missed faults) are catastrophic**:
- Undetected bearing cracks → catastrophic failure
- Undetected misalignment → accelerated wear
- Unplanned downtime costs $10,000–$100,000+ per hour

This system prioritizes **recall for fault classes** over overall accuracy.

---

## Architecture Overview

```
┌─────────────────────────────────────────────────────────────────────────┐
│                        VIBRATION FAULT DIAGNOSIS SYSTEM                  │
└─────────────────────────────────────────────────────────────────────────┘

┌─────────────┐    ┌──────────────┐    ┌─────────────┐    ┌─────────────┐
│  Raw Signal │───▶│ Preprocessing │───▶│  Feature    │───▶│   Model     │
│  (CSV/API)  │    │  - DC removal │    │  Extraction │    │  Inference  │
│             │    │  - Filtering  │    │  - Time     │    │  - Classify │
│             │    │  - Windowing  │    │  - Freq     │    │  - Calibrate│
└─────────────┘    └──────────────┘    │  - TF       │    └──────┬──────┘
                                       └─────────────┘           │
                                                                 ▼
┌─────────────┐    ┌──────────────┐    ┌─────────────┐    ┌─────────────┐
│  Monitoring │◀───│   Evaluation │◀───│  Prediction │◀───│   Output    │
│  - Drift    │    │  - Accuracy  │    │  - Class    │    │ {class,     │
│  - Alerts   │    │  - FNR/FPR   │    │  - Prob     │    │  confidence,│
│  - Retrain  │    │  - Calibrate │    │  - Uncert   │    │  features}  │
└─────────────┘    └──────────────┘    └─────────────┘    └─────────────┘
```

### Project Structure

```
vibration-fault-diagnosis/
├── src/
│   ├── data/           # Data loading and splitting
│   │   ├── loader.py   # CSV parser with metadata
│   │   └── splitter.py # Temporal train/val/test splits
│   ├── features/       # Feature extraction
│   │   ├── time_domain.py      # RMS, kurtosis, crest factor
│   │   ├── frequency_domain.py # Spectral features
│   │   └── time_frequency.py   # STFT, wavelets
│   ├── preprocessing/  # Signal conditioning
│   ├── models/         # ML models
│   │   ├── baselines.py  # Logistic Regression, Random Forest
│   │   ├── advanced.py   # Gradient Boosting, Gaussian Process
│   │   └── hmm.py        # Hidden Markov Model
│   ├── evaluation/     # Metrics and robustness
│   ├── pipeline/       # MLOps infrastructure
│   └── api/            # FastAPI deployment
├── configs/            # YAML configurations
├── notebooks/          # Exploratory analysis
├── tests/              # Unit tests
└── models/             # Saved model artifacts
```

---

## Dataset

**Source:** Kaggle - "Vibration Based Fault Diagnosis of Machines"

| Property | Value |
|----------|-------|
| Sensor | Triaxial Accelerometer |
| Unit | m/s² (acceleration) |
| Axes | X, Y, Z |
| Conditions | 4 (Ideal, Cracking, Offset_Pulley, Wear) |
| Total Files | 150 CSV |

### Data Splitting Strategy

**Critical:** No random train/test splits (prevents temporal leakage)

```python
# Each file = independent measurement session
# Split at FILE level, not sample level

splitter = TemporalSplitter(train_ratio=0.7, val_ratio=0.15, test_ratio=0.15)
split = splitter.split(samples, seed=42)
```

---

## Feature Engineering

Features are chosen based on **physical meaning**, not blind statistical extraction.

### Time-Domain Features

| Feature | Formula | Fault Sensitivity |
|---------|---------|-------------------|
| RMS | √(mean(x²)) | Overall severity (ISO 10816) |
| Kurtosis | E[(x-μ)⁴]/σ⁴ | **CRITICAL** for bearing faults |
| Crest Factor | peak/RMS | Early fault detection |
| Skewness | E[(x-μ)³]/σ³ | Rubbing, misalignment |

### Frequency-Domain Features

| Feature | Physical Meaning |
|---------|------------------|
| Spectral Centroid | Average frequency content |
| Spectral Flatness | Tonality (1=noise, 0=tone) |
| Harmonic Ratio | Periodic vs. broadband energy |

### Time-Frequency Features

| Feature | Use Case |
|---------|----------|
| STFT Entropy | Transient detection |
| Wavelet Energy | Multi-resolution analysis |
| Envelope Kurtosis | Bearing fault detection |

---

## Modeling Strategy

### Layered Approach

```
Level 1: Interpretable Baselines
├── Logistic Regression  → Linear baseline
└── Random Forest        → Feature importance

Level 2: Advanced Models
├── Gradient Boosting    → Best tabular performance
└── Gaussian Process     → Uncertainty quantification

Level 3: Latent State Models
└── Hidden Markov Model  → Health state transitions
```

### Model Selection Criteria

| Criterion | Weight | Rationale |
|-----------|--------|-----------|
| Interpretability | **High** | Engineers need explanations |
| Uncertainty | **High** | Maintenance decisions need confidence |
| Performance | Medium | Must exceed baseline |
| Speed | Low | Not real-time critical |

---

## Evaluation Framework

### Beyond Accuracy

```python
metrics = FaultDiagnosisMetrics(
    class_names=["Ideal", "Cracking", "Offset_Pulley", "Wear"],
    healthy_class="Ideal"
)
result = metrics.evaluate(y_true, y_pred, y_proba)

# Key metrics:
# - Fault Detection Rate (any fault correctly flagged)
# - Per-class False Negative Rate (missed faults)
# - Probability Calibration (ECE, Brier score)
```

### Robustness Testing

```python
analyzer = RobustnessAnalyzer()
result = analyzer.analyze_noise_robustness(
    model.predict_proba, X_test, y_test,
    snr_levels=[30, 20, 10, 5, 0]  # dB
)
```

---

## MLOps & Deployment

### Experiment Tracking

```python
tracker = ExperimentTracker("experiments/")
config = ExperimentConfig(
    experiment_name="fault_diagnosis_v1",
    model_name="random_forest",
    ...
)
tracker.start_run(config)
# ... training ...
tracker.end_run()
```

### Production Monitoring

```python
# Detect data drift
drift_monitor = DriftMonitor(reference_data=X_train)
alerts = drift_monitor.check_drift(X_production)

# Monitor prediction quality
pred_monitor = PredictionMonitor(
    expected_class_distribution={"Ideal": 0.7, ...}
)
should_retrain, reason = pred_monitor.should_retrain()
```

### API Deployment

```bash
# Start inference server
python -m src.api.endpoints --model models/rf_model.pkl --port 8000
```

```python
# POST /predict
{
    "signal": [1.2, -0.5, 0.8, ...],
    "axis": "X"
}

# Response
{
    "predicted_class": "Cracking",
    "confidence": 0.87,
    "class_probabilities": {...},
    "processing_time_ms": 12.5
}
```

---

## Installation

```bash
# Clone repository
git clone https://github.com/username/vibration-fault-diagnosis.git
cd vibration-fault-diagnosis

# Create virtual environment
python -m venv venv
venv\Scripts\activate  # Windows
# source venv/bin/activate  # Linux/Mac

# Install dependencies
pip install -r requirements.txt

# Or install as package
pip install -e ".[all]"
```

---

## Usage

### Quick Start

```python
from src.data import VibrationDataLoader, TemporalSplitter
from src.features import FeatureExtractor
from src.models import RandomForestClassifier

# Load data
loader = VibrationDataLoader("Data/")
samples = loader.load_all()

# Split (respecting temporal structure)
splitter = TemporalSplitter()
split = splitter.split(samples)

# Extract features
extractor = FeatureExtractor(window_size=2048)
X_train = [extractor.extract_from_signal(s.signal) for s in split.train]

# Train model
model = RandomForestClassifier(n_estimators=100)
model.fit(X_train, y_train)
```

### Running Experiments

```bash
# Run full pipeline
python scripts/train.py --config configs/models.yaml

# Evaluate model
python scripts/evaluate.py --model models/rf_model.pkl --test-data Data/
```

---

## Assumptions & Limitations

### Assumptions

1. **Steady-state operation:** Each file represents stable conditions
2. **Single fault mode:** No compound faults
3. **Consistent sensor placement:** Same position across all measurements
4. **No degradation progression:** Dataset lacks run-to-failure data

### Limitations

1. **4 fault types only:** Real systems have more failure modes
2. **No operational metadata:** Unknown load, speed, temperature
3. **Single machine type:** May not transfer to different equipment
4. **Controlled environment:** May not capture real-world variability

### What Breaks First in Production

1. **Novel fault types** not in training data
2. **Sensor drift** changing calibration over time
3. **Operational variability** (speed/load changes)
4. **Class overlap** between similar fault signatures

---

## Future Extensions

| Extension | Description | Complexity |
|-----------|-------------|------------|
| Multi-sensor fusion | Combine temp, acoustic emission | Medium |
| Transfer learning | Adapt to new machine types | High |
| Online learning | Incremental model updates | Medium |
| Streaming inference | Real-time monitoring | Medium |
| Explainability dashboard | SHAP values visualization | Low |
| Compound fault detection | Multi-label classification | High |

---

## References

1. Randall, R.B. (2011). *Vibration-based Condition Monitoring*
2. Lei, Y. (2016). *Intelligent Fault Diagnosis and Remaining Useful Life Prediction*
3. ISO 10816 - Mechanical vibration evaluation
4. ISO 13373 - Condition monitoring and diagnostics

---

## License

MIT License - See [LICENSE](LICENSE) for details.

---

*Built with emphasis on reliability engineering principles, not Kaggle tricks.*
