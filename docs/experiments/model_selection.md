# Model selection (Phase 4)

Every decision below was made on **development CV only**, before the holdout was scored (docs/EVALUATION.md). Feature cache `fdb9996227`. 5× repeated 5-fold StratifiedGroupKFold on group_id. Window→file and recording levels use geometric-mean aggregation of window probabilities. Balanced accuracy, chance = 0.25. Raw tables: `model_comparison_{uncal,cal,tuned}.md`.

## 1. Model family (pooled X/Y/Z windows, default params)

| model | window | window->file | recording (axes fused) | file log loss | file ECE | CV time |
|---|---|---|---|---|---|---|
| logistic_regression | 0.586 ± 0.024 | 0.619 ± 0.041 | 0.809 ± 0.040 | 0.926 | 0.109 | 1 s |
| **random_forest** | **0.639 ± 0.042** | **0.666 ± 0.057** | **0.838 ± 0.026** | **0.837** | 0.117 | 11 s |
| gradient_boosting (HGB) | 0.620 ± 0.034 | 0.658 ± 0.032 | 0.825 ± 0.051 | 1.204 | 0.205 | 88 s |

RF is best or tied at every level, has the lowest log loss, and is the fastest of the non-linear models. GB is within noise on accuracy but is badly calibrated before scaling.

## 2. Temperature scaling (fitted at file level, inner grouped CV)

| model | file log loss (uncal → cal) | file ECE (uncal → cal) |
|---|---|---|
| logistic_regression | 0.926 → 0.936 | 0.109 → 0.084 |
| random_forest | 0.837 → 0.849 | 0.117 → 0.119 |
| gradient_boosting | 1.204 → 0.905 | 0.205 → 0.111 |

Accuracy is unchanged (temperature scaling preserves the argmax). It helps GB a lot and RF not at all. **Decision: RF without calibration.** `--calibrate` stays available for GB or LR.

## 3. Inner tuning (`--tune`, grids in configs/models.yaml)

| model | window->file | recording |
|---|---|---|
| random_forest (default) | 0.666 ± 0.057 | 0.838 ± 0.026 |
| random_forest_tuned | 0.663 ± 0.039 | 0.819 ± 0.036 |
| logistic_regression (default) | 0.619 ± 0.041 | 0.809 ± 0.040 |
| logistic_regression_tuned | 0.645 ± 0.044 | 0.800 ± 0.066 |

Tuning gains nothing beyond the noise and costs 25× the time. With 40 groups, inner 3-fold CV selects noisily. **Decision: default params.**

## 4. Pooled vs. per-axis models (RF)

| setup | file level | recording level |
|---|---|---|
| per-axis model X | 0.703 ± 0.033 | – |
| per-axis model Y | 0.581 ± 0.037 | – |
| per-axis model Z | 0.766 ± 0.031 | – |
| pooled model, scored on Z files only | 0.812 ± 0.062 | – |
| pooled model | 0.666 ± 0.057 | 0.838 ± 0.026 |
| per-axis models, fused XYZ | – | 0.859 ± 0.022 |
| per-axis models, fused XZ | – | 0.750 ± 0.016 |

- The pooled model beats each dedicated per-axis model on that axis's files (Z: 0.812 vs 0.766). Pooling triples the training rows.
- Per-axis fusion gains 0.02 over the pooled model, within one std, and needs three models plus all three axes at inference.
- Y is the weakest axis but still adds information: dropping it from the fusion costs 0.11.
- **Decision: one pooled model.** It accepts a signal from any axis, and a recording-level prediction comes from fusing whatever axes are available.

## Selected configuration

`python scripts/train.py --model random_forest` → `models/artifacts/random_forest_XYZ_fdb9996227.joblib`

- **Model:** RandomForest(300 trees, min_samples_leaf=2, class_weight=balanced), trained on pooled X/Y/Z windows.
- **Output:** window probabilities, combined per signal (or per recording) by geometric mean.
- **Expected performance:**
  - single signal: about 0.67 balanced accuracy (Z ≈ 0.81, Y lowest);
  - recording with all three axes: about 0.84.
- **Caveats:** these numbers are upper bounds because class is confounded with session (docs/eda/REPORT.md). The sampling rate of 679 Hz is unverified.

## Holdout result (scored once, after the decisions above)

`python scripts/evaluate.py --bundle models/artifacts/random_forest_XYZ_fdb9996227.joblib` → `holdout_random_forest_XYZ_fdb9996227.md`

| | dev CV | holdout |
|---|---|---|
| single signal (window->file) | 0.666 ± 0.057 | **0.354** |
| recording (axes fused) | 0.838 ± 0.026 | **0.438** |

The pipeline is not at fault. Features extracted through the bundle match the training cache exactly, and the model reproduces its training labels perfectly. The drop is in the data.

**Errors follow recording order.** The day ran Ideal (01:07–02:00) → Offset_Pulley (02:08–02:31) → Wear (03:00–04:22) → Cracking (04:31–04:56), and the holdout is the latest 20% of each class. Of the 21 misclassified holdout files, **17 are predicted as the class recorded next**:

| true → predicted | files |
|---|---|
| Wear → Cracking | 10 |
| Ideal → Offset_Pulley | 4 |
| Offset_Pulley → Wear | 3 |
| other | 4 |

- **Cracking** was recorded last, so no class follows it, and it is the only class that holds up (recall 4/6 files, 2/2 recordings).
- **Feature drift:** 33 of 42 features drift (PSI ≥ 0.2) between dev and holdout windows. The top features by PSI are median_frequency, dominant_frequency, harmonic_ratio and the level features rms/envelope_rms. Pooled, mean rms changes by only −5%, but per class it shifts strongly and in both directions: Ideal 21.2 → 17.7 (−17%), Offset_Pulley 17.7 → 22.6 (+28%), Wear 20.1 → 17.8, Cracking 17.0 → 15.0.
- **Dev CV is consistent with this but not conclusive** (notebooks/02_modeling.ipynb §4). Its most confident errors were Wear recordings predicted as Cracking. Files from the first and last third of a class session are classified worse (0.67 and 0.65) than the middle third (0.77). However, its errors go to the next-recorded class (14 of 36) about as often as to the previous one (10 of 36), roughly what random errors would give. The holdout direction is far stronger: 17 of 21 errors go to the *next* class, where chance is about 1 in 3. That fits extrapolating forward in time.
- **Noise robustness is uninformative here:** with clean accuracy already near chance, added noise up to 10 dB SNR barely changes it.

**Conclusion:** a large part of what the classifiers learn is the slow drift of the machine and sensor over the day (temperature, belt tension, mounting), not the fault. Class and time are perfectly confounded, so this dataset cannot separate the two. The dev-CV numbers above hold only for interpolation *within* a session. They are not evidence that the model would diagnose a fault on a new day or another machine.

What would change that:
- **Data (the only real fix):** record every condition in interleaved order, across several sessions or days, so that session can be used as the CV group.
- **Modelling, partial:**
  - features that are invariant to level and gain (spectral shape ratios, normalized envelope spectra);
  - per-recording standardization;
  - re-scoring with the same frozen holdout to see whether the "next class" pattern weakens.
