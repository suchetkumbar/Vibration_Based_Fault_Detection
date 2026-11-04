# Vibration-Based Fault Diagnosis

[![Python 3.12+](https://img.shields.io/badge/python-3.12+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Classifies machine condition (Ideal, Cracking, Offset_Pulley or Wear) from triaxial accelerometer signals. It is a reproducible pipeline: data audit → physically motivated features → recording-grouped evaluation with a frozen holdout → a self-contained model bundle → REST API.

The pipeline works. The headline finding is about the data: **in this dataset, fault class is confounded with recording time.** A model that looks good in cross-validation mostly learns within-day drift, and it fails on the latest recordings of each class. The results below show both numbers.

---

## Contents

1. [Results](#results)
2. [Dataset](#dataset)
3. [Quick start](#quick-start)
4. [How it works](#how-it-works)
5. [API](#api)
6. [Project structure](#project-structure)
7. [Limitations](#limitations)
8. [Background: fault signatures and features](#background-fault-signatures-and-features)

---

## Results

The selected model is a RandomForest (300 trees, `min_samples_leaf=2`, balanced class weights). It is trained on pooled X/Y/Z windows, and window probabilities are combined by geometric mean. The metric is balanced accuracy; chance is 0.25.

| | dev CV (5×5-fold, grouped by recording) | frozen holdout (latest 20% per class) |
|---|---|---|
| single signal (one axis) | 0.666 ± 0.057 | **0.354** |
| recording (X+Y+Z fused) | 0.838 ± 0.026 | **0.438** |

**Why the holdout drops.** Each class was recorded in its own session on one day: Ideal, then Offset_Pulley, then Wear, then Cracking. The holdout holds the last recordings of each class. **17 of the 21 misclassified holdout files are predicted as the class that was recorded *next*.** 33 of 42 features drift (PSI ≥ 0.2) between dev and holdout.

The pipeline is not the cause. Features extracted at deployment match the training cache exactly, and the model fits its training data perfectly.

The models learn slow drift of the machine and sensor over time as much as fault physics. The dev-CV numbers are valid only for interpolation *within* a recording session.

Details:
- [docs/experiments/model_selection.md](docs/experiments/model_selection.md): model family, calibration, tuning, per-axis vs. pooled, and the holdout analysis.
- [docs/experiments/holdout_random_forest_XYZ_fdb9996227.md](docs/experiments/holdout_random_forest_XYZ_fdb9996227.md): full holdout report (confusions, drift, noise robustness, latency).
- [docs/EVALUATION.md](docs/EVALUATION.md): the protocol.

Other measured facts:
- LogisticRegression and HistGradientBoosting score within noise of RF.
- Inner tuning and temperature scaling did not help RF.
- The raw DC level alone reaches 0.40 at file level ([ablation](docs/experiments/ablation_dc.md)), so it is excluded as a session shortcut.
- Inference takes about 80 ms per signal.

---

## Dataset

Source: Kaggle, "Vibration Based Fault Diagnosis of Machines". The data is not included in this repository: place it in `Data/`.

| Property | Value |
|---|---|
| Layout | `Data/<Condition>/<Condition>_<Axis>/M(k).csv` |
| Files | 150 on disk, **149 used** (`Wear_Y_M(11)` duplicates another file, see `configs/data_quality.yaml`) |
| Per class and axis | Ideal, Cracking, Offset_Pulley: 10 / 10 / 10. Wear: 20 / 19 / 20 |
| Recordings (`M(k)`, all axes) | 50 groups: 40 dev + 10 holdout |
| Signal length | 1,366–3,999 samples (median ≈ 4,000) |
| Units | m/s² |
| Sampling rate | **679 Hz, unverified.** It comes from the author's MATLAB workspaces, not the CSV headers |
| Recording timeline | one contiguous session per class, 2017-04-24 01:07–04:56 |

The axes of one recording were captured minutes apart, not simultaneously. They are fused at the prediction level, never sample by sample.

The full audit is in [docs/eda/REPORT.md](docs/eda/REPORT.md), with the timeline in [fig_timeline.png](docs/eda/fig_timeline.png) and the notebook `notebooks/01_eda.ipynb`.

---

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -e ".[dev,api]"                          # or: pip install -r requirements.txt

python scripts/data_audit.py          # optional: regenerates docs/eda/ (report, figures, tables)
python scripts/build_features.py      # window/file/fused feature tables -> outputs/features/<config-hash>/
python scripts/make_holdout.py        # holdout is already frozen in configs/holdout.yaml; this refuses to overwrite
python scripts/train.py --model random_forest
                                      # dev-set CV + final fit -> models/artifacts/random_forest_XYZ_<hash>.joblib
python scripts/evaluate.py --bundle models/artifacts/random_forest_XYZ_fdb9996227.joblib
                                      # scores the holdout ONCE; every look is logged to outputs/holdout_log.jsonl

pytest                                # 62 tests on a synthetic dataset (no Data/ needed)
ruff check src scripts tests
```

Useful variants:
- `train.py --model all --calibrate --report docs/experiments/model_comparison.md` compares model families.
- `train.py --tune` runs an inner grouped grid search.
- `train.py --axes Z` trains a single-axis model.
- `train.py --no-save` runs CV only.
- `python scripts/cv_baseline.py` and `python scripts/ablation_dc.py` reproduce the baseline and DC-ablation tables.
- `notebooks/02_modeling.ipynb` holds the error analysis.

---

## How it works

1. **Load** (`src/data/loader.py`): parses the sensor CSV header (time, channel, node) and the signal, and applies the exclusions.
2. **Features** (`src/features/`, configured in `configs/features.yaml`):
   - 1024-sample windows with 50% overlap, about 6 per file; each window's mean is removed.
   - 42 features per window: 14 time-domain, 13 frequency-domain and 15 time-frequency (STFT, Haar wavelet, envelope, instantaneous frequency).
   - Results are cached by a hash of the config.
3. **Evaluation** (`src/evaluation/protocol.py`, `holdout.py`; see [docs/EVALUATION.md](docs/EVALUATION.md)):
   - Repeated `StratifiedGroupKFold` grouped by `group_id` (all axes of one recording), so no recording ever appears on both sides of a split.
   - Out-of-fold probabilities are computed at window level, then combined per file and per recording by geometric mean. This commutes with temperature scaling, so calibration fitted at one level holds at the other.
   - Metrics: balanced accuracy, fault detection rate, healthy specificity, log loss, Brier score and ECE.
4. **Models** (`src/models/`):
   - sklearn-compatible adapters over the registry, so they can be cloned and used in CV;
   - optional inner grouped tuning and temperature scaling.
5. **Bundle** (`src/models/bundle.py`): one joblib file holding the estimator, feature config, feature order, classes, axes, a drift monitor and provenance (cache hash, CV metrics, holdout ids, library versions).
6. **Serving** (`src/api/endpoints.py`): FastAPI over the bundle, using exactly the same feature → probability → geometric-mean path.

---

## API

```bash
python -m src.api.endpoints --model models/artifacts/random_forest_XYZ_fdb9996227.joblib --port 8000

# or with Docker (the bundle is mounted, not baked into the image)
docker build -t fault-diagnosis .
docker run --rm -p 8000:8000 -v "$(pwd)/models/artifacts:/models:ro" \
    -e FAULT_MODEL_PATH=/models/random_forest_XYZ_fdb9996227.joblib fault-diagnosis
```

| Endpoint | Purpose |
|---|---|
| `GET /health` | liveness and whether a model is loaded (with the load error, if any) |
| `GET /info` | model name, classes, axes, features, extractor config, dev-CV accuracy |
| `POST /predict` | one signal: `{"signal": [...], "axis": "Z"}` (axis optional) |
| `POST /predict/batch` | up to 32 independent signals: `{"signals": [{...}, ...]}` |
| `POST /predict/recording` | the X/Y/Z signals of **one** recording, fused into one prediction (more accurate) |
| `GET /drift` | PSI/KS of recently served windows vs. training windows (needs ≥ 100 windows) |
| `POST /drift/reset` | clear the drift buffer |

```json
POST /predict  {"signal": [-25.33, 10.31, 14.66, ...], "axis": "Z"}     (Ideal_Z_M(1), a dev recording)

{"predicted_class": "Ideal", "confidence": 0.88,
 "probabilities": {"Cracking": 0.01, "Ideal": 0.88, "Offset_Pulley": 0.01, "Wear": 0.10},
 "uncertainty": 0.32, "n_windows": 6, "axis": "Z", "processing_time_ms": 108.5}
```

- `uncertainty` is the normalized entropy of the distribution (0 = certain, 1 = uniform).
- **Status codes:**
  - **422** for a malformed request: NaN/inf, more than 100k samples, or an axis that isn't X/Y/Z;
  - **400** for a signal the model can't use: shorter than 256 samples, constant, or an axis it wasn't trained on;
  - **503** when no model is loaded.
- Signals must use the sensor's native sampling rate.

---

## Project structure

```
├── configs/
│   ├── features.yaml        # feature extraction (single source of truth)
│   ├── models.yaml          # model params, CV settings, search spaces
│   ├── data_quality.yaml    # excluded files
│   └── holdout.yaml         # frozen holdout recordings (do not regenerate)
├── scripts/                 # data_audit, build_features, make_holdout, train, evaluate,
│                            # cv_baseline, ablation_dc
├── src/
│   ├── data/                # loader, audit, splitter
│   ├── features/            # time / frequency / time-frequency features, extractor, aggregation
│   ├── preprocessing/       # filtering, stationarity tests
│   ├── models/              # baselines, gradient boosting, sklearn adapters, calibration, bundle
│   │                        # (GaussianProcess and HMM: experimental, not used by the pipeline)
│   ├── evaluation/          # protocol, holdout, metrics, calibration, robustness
│   ├── pipeline/            # experiment tracking (JSON, MLflow optional), drift monitoring
│   └── api/                 # FastAPI app
├── tests/                   # pytest; synthetic dataset in the real file format
├── notebooks/               # 01_eda, 02_modeling
├── docs/                    # EVALUATION.md, eda/ (audit report), experiments/ (all result tables)
├── Dockerfile, .github/workflows/ci.yml
└── Data/, outputs/, models/artifacts/   # git-ignored: raw data, caches/logs, bundles
```

---

## Limitations

1. **Class/session confound (the main one).** Every class comes from one contiguous session, so a classifier cannot tell "fault" from "time of day". The holdout shows the effect. No accuracy number here is evidence of performance on a new day, machine or mounting.
2. **Unverified sampling rate.** Frequency features in Hz assume 679 Hz. If the rate is wrong, those values are scaled by a constant factor. The tree model's predictions would not change, but the Hz values in reports would be wrong.
3. **Small sample.** There are 40 dev recordings (10 per class, 20 for Wear) and 10 holdout recordings. One holdout recording moves recording-level accuracy by 0.05–0.12.
4. **No operating metadata** (speed, load, temperature), **one machine**, **one fault per recording**, and no run-to-failure sequences. The HMM health-state model therefore cannot be validated.
5. **Bundles are pickles.** Load only bundles you produced yourself, with matching library versions (recorded in the bundle).

**What would fix (1):** record every condition several times, interleaved across sessions or days, and use the session as the CV group. Without new data, features invariant to level and gain, or per-recording normalization, may reduce the effect. Re-score against the same frozen holdout to check.

---

## Background: fault signatures and features

| Condition | Physical interpretation | Expected signature |
|---|---|---|
| Ideal | healthy baseline | low amplitude, stable spectrum |
| Cracking | structural crack | impulsive events, high kurtosis |
| Offset_Pulley | misalignment | 1X/2X harmonics |
| Wear | surface degradation | broadband noise, spectral smearing |

| Group | Features | Notes |
|---|---|---|
| Time | rms, peak, peak_to_peak, crest/shape/impulse/clearance factor, kurtosis, skewness, variance, std, zero-crossing rate, energy, abs_mean | severity and impulsiveness |
| Frequency | spectral centroid/spread/skewness/kurtosis/rolloff/flatness/entropy, dominant frequency and magnitude, harmonic ratio, mean/median frequency, peak count | Hz values depend on the assumed fs |
| Time-frequency | STFT entropy, spectral flux (mean/std), temporal energy std/skewness, wavelet entropy and energy L0–L4, envelope rms/kurtosis, instantaneous frequency mean/std | transients, modulation |

The fault-detection rate stays high (0.96 on the holdout) while healthy specificity collapses (0.17). In this data, "something is different" is easy to detect, but "which fault" is not separable from "when".

**References**

1. Randall, R.B. (2011). *Vibration-based Condition Monitoring*.
2. Lei, Y. (2016). *Intelligent Fault Diagnosis and Remaining Useful Life Prediction of Rotating Machinery*.
3. ISO 10816 / ISO 20816: mechanical vibration evaluation. ISO 13373: condition monitoring and diagnostics.

## License

MIT. See [LICENSE](LICENSE).
